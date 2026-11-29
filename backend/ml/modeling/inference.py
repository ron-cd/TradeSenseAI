"""Read-only inference for the approved TradeSense AI model. No data loading or fitting.
The loader authenticates the two-file bundle against pinned identities; full research
provenance and the installed environment are checked by inference_readiness instead.
Callers must supply correctly engineered, completed-candle features. Schema checks
cannot establish feature causality or exchange compatibility.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from ml.modeling import final_model as bundle
from ml.modeling import xgboost_initial as initial
from ml.modeling.baseline_metrics import probabilities_to_predictions

MODEL_ID = 'a2ee1a0e36ee9ac23d9fe6dc47555250f428c6a00e5c664ad41ac6271d7539e1'
INFERENCE_CONTRACT_ID = '6007512734f8c95b3b36533f66072b345ea78a079b4db5ea3eaf0e9c18bea236'
MODEL_FP = {'bytes':505690,'sha256':'89080a9daee3ec44756107f8752c16395cd3f641474eafbbe8ba9fcd2be55546'}
FEATURE_CONTRACT_ID = '81cb161638e086b99645a244421a9a63229749bfe7fc602e2d682850e2c86b8c'
CLASS_NAMES = ('DOWN','NEUTRAL','UP')
PROBABILITY_COLUMNS = ('p_down','p_neutral','p_up')
NUMERIC_COLUMNS = (*PROBABILITY_COLUMNS,'p_movement','p_up_given_movement','confidence')
OUTPUT_COLUMNS = (*PROBABILITY_COLUMNS,'p_movement','p_up_given_movement','predicted_class_id','predicted_class','confidence')
require = bundle.require


def validate_manifest(manifest):
    body = dict(manifest)
    require(body.pop('model_id',None) == MODEL_ID == bundle.identity(body), 'Unapproved model manifest.')
    contract = manifest['inference_contract']
    require(manifest['inference_contract_id'] == INFERENCE_CONTRACT_ID == bundle.identity(contract), 'Unapproved inference contract.')
    feature = contract['feature_contract']
    columns = feature['feature_columns']
    require(contract['feature_contract_id'] == FEATURE_CONTRACT_ID == bundle.identity(feature)
            and feature['feature_count'] == len(columns) == len(set(columns)) == 28
            and all(type(x) is str for x in columns) and feature['feature_dtype']=='float64'
            and feature['class_ids']==[0,1,2] and feature['class_names']==list(CLASS_NAMES)
            and feature['selected_subset']=='all_features' and feature['configuration_name']=='fast'
            and feature['sample_weight'] is None, 'Feature contract changed.')
    params = feature['model_parameters']
    require(manifest['status']=='PASSED' and manifest['version']=='final-model-v1'
            and manifest['model_filename']=='model.ubj'
            and manifest['model_fingerprint']==contract['model_fingerprint']==MODEL_FP
            and contract['model_format']=='ubj' and params['objective']=='multi:softprob'
            and params['num_class']==3 and params['n_estimators']==100
            and contract['probability_variant']=='raw' and contract['temperature_scaling_enabled'] is False
            and contract['effective_temperature'] is None and contract['weight_correction_enabled'] is False
            and contract['trading_thresholds'] is None, 'Unsupported inference configuration.')
    require(contract['probability_normalization']=={'implementation':'ml.modeling.xgboost_initial.prepare_probabilities',
            'raw_row_sum_atol':1e-6,'normalized_row_sum_atol':1e-12,'output_dtype':'float64'}
            and contract['prediction']=={'implementation':'predict_proba','validate_features':True,
            'iteration_range':[0,100],'tie_break_class_ids':[1,0,2]}, 'Probability contract changed.')
    require(manifest['policy']['test_partition_used'] is False and manifest['policy']['trading_approved'] is False,
            'Model approval policy changed.')
    return contract


def validate_features(X, columns):
    require(isinstance(X,pd.DataFrame) and len(X)>0, 'Expected a nonempty pandas DataFrame.')
    require(list(X.columns)==list(columns), 'Features must match the exact ordered schema.')
    require(X.index.is_unique, 'Observation index must be unique.')
    require(all(d==np.dtype('float64') for d in X.dtypes), 'Every feature must be float64; no implicit conversion.')
    require(np.isfinite(X.to_numpy()).all(), 'Nonfinite feature value.')


def validate_structure(model, columns, params):
    booster=model.get_booster()
    learner=json.loads(booster.save_config())['learner']
    rounds=params['n_estimators']
    require(learner['objective']['name']=='multi:softprob' and int(learner['learner_model_param']['num_class'])==3
            and np.array_equal(model.classes_,[0,1,2]) and list(booster.feature_names or ())==list(columns)
            and booster.num_features()==len(columns) and booster.num_boosted_rounds()==rounds
            and len(booster.get_dump())==rounds*3, 'Unexpected native model structure.')
    return {'objective':'multi:softprob','class_ids':[0,1,2],'feature_columns':list(columns),
            'boosting_rounds':rounds,'tree_count':rounds*3}


def probability_output(p,index):
    """Derive scores from already-normalized probabilities, preserving the index."""
    ids=probabilities_to_predictions(p)
    movement=p[:,0]+p[:,2]
    sign=np.divide(p[:,2],movement,out=np.full(len(p),.5,dtype=np.float64),where=movement>0)
    return pd.DataFrame({'p_down':p[:,0],'p_neutral':p[:,1],'p_up':p[:,2],
            'p_movement':movement,'p_up_given_movement':sign,'predicted_class_id':ids,
            'predicted_class':np.asarray(CLASS_NAMES)[ids],'confidence':p.max(axis=1)},index=index)


class InferenceEngine:
    """Load once, predict many times. Use load(); do not mutate private model state."""
    def __init__(self, model, columns, structure):
        self._model=model
        self._columns=tuple(columns)
        self._structure=dict(structure)

    @property
    def feature_columns(self):
        return self._columns

    @classmethod
    def load(cls, directory=None):
        path=bundle.bundle_path(bundle.BACKEND) if directory is None else Path(directory).absolute()
        require(path.is_dir() and path.resolve()==path and not path.is_symlink(), 'Invalid model bundle directory.')
        require({p.name for p in path.iterdir()}=={'model.ubj','model_manifest.json'}, 'Unexpected bundle contents.')
        mp,jp=path/'model.ubj',path/'model_manifest.json'
        require(all(p.is_file() and p.resolve()==p and not p.is_symlink() for p in (mp,jp)), 'Invalid bundle files.')
        raw_manifest=jp.read_bytes()
        manifest=bundle.parse(raw_manifest)
        contract=validate_manifest(manifest)
        data=mp.read_bytes()
        require(bundle.fingerprint(data)==MODEL_FP, 'Model bytes changed.')
        feature=contract['feature_contract']
        columns,params=feature['feature_columns'],feature['model_parameters']
        # Deserialize the exact bytes that were checked, not a second path lookup.
        model=XGBClassifier(**params)
        model.load_model(bytearray(data))
        structure=validate_structure(model,columns,params)
        require(structure==manifest['model_structure'], 'Manifest/native model structure mismatch.')
        require(mp.read_bytes()==data and jp.read_bytes()==raw_manifest, 'Bundle changed during load.')
        return cls(model,columns,structure)

    def predict_batch(self,X):
        validate_features(X,self._columns)
        raw=self._model.predict_proba(X,validate_features=True,iteration_range=(0,100))
        p,_=initial.prepare_probabilities(raw,len(X))
        return probability_output(p,X.index.copy())

    def predict_one(self,row):
        """Accept a named float64 Series; return a JSON-compatible scalar dict."""
        require(isinstance(row,pd.Series) and row.dtype==np.dtype('float64')
                and list(row.index)==list(self._columns), 'Expected an ordered float64 feature Series.')
        X=pd.DataFrame(row.to_numpy(copy=True).reshape(1,-1),columns=self._columns)
        record=self.predict_batch(X).iloc[0]
        return {k:int(record[k]) if k=='predicted_class_id' else str(record[k]) if k=='predicted_class'
                else float(record[k]) for k in OUTPUT_COLUMNS}

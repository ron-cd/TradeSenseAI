"""Replay existing development validation, never fit or open the final test.
Normal inference is independent of this historical-data verification runner.
"""
import math
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, Booster

from ml.modeling import inference as inf
from ml.modeling import final_model as bundle
from ml.modeling import candidate_calibration as calibration
from ml.modeling import candidate_comparison as comparison
from ml.modeling import feature_subset_decision as decision
from ml.modeling import probability_calibration as cal
from ml.modeling import xgboost_initial as initial
from ml.modeling.explore_calibration import guarded

BACKEND=bundle.BACKEND
VERSION='inference-readiness-v1'
REPORT_PATH=f'reports/modeling-v1/{VERSION}/inference_readiness.json'
IMPLEMENTATIONS=('ml/modeling/inference.py','ml/modeling/inference_readiness.py','ml/modeling/explore_inference_readiness.py')
CHUNK_SIZE=4096
PROB_ATOL=1e-7
DERIVED_ATOL=1e-6
METRIC_ATOL=1e-12
POLICY={'model_fits':0,'calibrator_fits':0,'temperature_scaling_applied':False,
        'weight_correction_applied':False,'development_validation_replayed':True,
        'development_period_previously_examined':True,'test_partition_used':False,
        'threshold_selected':False,'trading_approved':False,'model_bytes_preserved':True}
require=bundle.require


def snapshot():
    manifest,status=bundle.run_final_model(verify_only=True,backend=BACKEND)
    require(status=='VERIFIED','Final bundle not verified.')
    inf.validate_manifest(manifest)
    # Existing approved provenance verification checks environment, registry,
    # training and validation artifact bytes, without scoring or fitting.
    parent,live=calibration.source_context()
    inherited=manifest['source_context']
    approved_calibration,_=bundle.read_parent(BACKEND,bundle.CALIBRATION_PATH,'calibration_id',bundle.CALIBRATION_ID)
    require(live==approved_calibration['source_context'], 'Approved calibration provenance changed.')
    train=parent['source_context']['training_source_context']
    require(live['candidate_id']==inherited['parent_ids']['candidate']
            and live['validation_manifest_id']==inherited['inherited_validation_manifest_id']
            and train['environment']==inherited['inherited_modeling_environment']
            and train['registry_fingerprint']==inherited['inherited_registry_fingerprint']
            and train['training_manifest_id']==inherited['inherited_training_manifest_id'], 'Live provenance changed.')
    path=f'{bundle.DIRECTORY}/{bundle.MANIFEST_FILENAME}'
    context={'model_id':manifest['model_id'],'inference_contract_id':manifest['inference_contract_id'],
             'model_fingerprint':manifest['model_fingerprint'],'manifest_fingerprint':bundle.fingerprint(bundle.safe_path(BACKEND,path).read_bytes()),
             'model_source_context':inherited,'live_candidate_calibration_context':live,
             'implementation_fingerprints':{n:bundle.fingerprint(bundle.safe_path(BACKEND,n).read_bytes()) for n in IMPLEMENTATIONS}}
    return manifest,context


def score_section(y,out,expected):
    p=out.loc[:,list(inf.PROBABILITY_COLUMNS)].to_numpy(dtype=np.float64)
    ids=out.predicted_class_id.to_numpy(dtype=np.int8)
    result=comparison.summarize(y,p)
    require(result['probabilities_sha256']==expected['raw_probabilities_sha256']==initial.array_sha256(p), 'Probability fingerprint mismatch.')
    require(result['predictions_sha256']==expected['predictions_sha256']==initial.array_sha256(ids), 'Prediction fingerprint mismatch.')
    metrics=bundle.metrics(result)
    require(set(metrics)==set(expected['raw']) and all(math.isclose(v,expected['raw'][k],rel_tol=0,abs_tol=METRIC_ATOL) for k,v in metrics.items()), 'Replayed metric mismatch.')
    require(result['directional_outcomes']==expected['directional_outcomes'], 'Directional outcomes changed.')
    return {'observations':len(y),'probabilities_sha256':result['probabilities_sha256'],
            'predictions_sha256':result['predictions_sha256'],'metrics':metrics,
            'confusion_matrix':result['metrics']['confusion_matrix'],'directional_outcomes':result['directional_outcomes']}


def check_outputs(out,index):
    require(list(out.columns)==list(inf.OUTPUT_COLUMNS) and out.index.equals(index), 'Output schema or index mismatch.')
    require(all(out[c].dtype==np.dtype('float64') for c in inf.NUMERIC_COLUMNS)
            and out.predicted_class_id.dtype==np.dtype('int8'), 'Output dtype mismatch.')
    p=out.loc[:,list(inf.PROBABILITY_COLUMNS)].to_numpy()
    v=out.loc[:,list(inf.NUMERIC_COLUMNS)].to_numpy()
    require(np.isfinite(v).all() and (v>=0).all() and (v<=1+1e-12).all(), 'Invalid output values.')
    err=float(np.max(np.abs(p.sum(axis=1)-1)))
    require(err<=1e-12,'Normalized row sums changed.')
    movement=p[:,0]+p[:,2]
    conditional=np.full(len(p),.5,dtype=np.float64)
    nonzero=movement>0
    conditional[nonzero]=p[nonzero,2]/movement[nonzero]
    order=np.array([1,0,2],dtype=np.int8)
    ids=order[np.argmax(p[:,order],axis=1)]
    require(np.array_equal(out.p_movement.to_numpy(),movement)
            and np.array_equal(out.p_up_given_movement.to_numpy(),conditional)
            and np.array_equal(out.confidence.to_numpy(),p.max(axis=1))
            and np.array_equal(out.predicted_class_id.to_numpy(),ids)
            and np.array_equal(out.predicted_class.to_numpy(),np.asarray(inf.CLASS_NAMES)[ids]),
            'Derived inference outputs changed.')
    return err


def differences(reference,actual):
    require(reference.index.equals(actual.index) and reference.predicted_class_id.equals(actual.predicted_class_id)
            and reference.predicted_class.equals(actual.predicted_class),'Single/chunked class or index mismatch.')
    p=float(np.max(np.abs(reference.loc[:,list(inf.PROBABILITY_COLUMNS)].to_numpy()-actual.loc[:,list(inf.PROBABILITY_COLUMNS)].to_numpy())))
    derived=['p_movement','p_up_given_movement','confidence']
    d=float(np.max(np.abs(reference[derived].to_numpy()-actual[derived].to_numpy())))
    require(p<=PROB_ATOL and d<=DERIVED_ATOL,'Single/chunked numerical inconsistency.')
    return {'maximum_probability_difference':p,'maximum_derived_difference':d,'class_ids_equal':True}


def replay(engine,X,y,t,manifest):
    evidence=manifest['development_evidence']['validation']
    meta,months=calibration.partition_contract(X,y,t,'validation',engine.feature_columns)
    require(meta==evidence['partition'],'Approved validation feature/label/timestamp contract changed.')
    full=engine.predict_batch(X)
    row_error=check_outputs(full,X.index)
    sections={'overall':score_section(y,full,evidence['comparisons']['overall'])}
    for month in meta['month_counts']:
        mask=np.asarray(months==month)
        sections[month]=score_section(y.iloc[mask],full.iloc[mask],evidence['comparisons'][month])
    require(np.array_equal(np.sum([sections[m]['confusion_matrix'] for m in meta['month_counts']],axis=0),sections['overall']['confusion_matrix']), 'Monthly confusion matrices disagree.')
    repeat=engine.predict_batch(X)
    require(full.equals(repeat),'Repeated full-batch output changed.')
    del repeat
    chunks=[engine.predict_batch(X.iloc[i:i+CHUNK_SIZE]) for i in range(0,len(X),CHUNK_SIZE)]
    chunked=pd.concat(chunks)
    check_outputs(chunked,X.index)
    chunk_check=differences(full,chunked)
    positions=sorted({0,len(X)//2,len(X)-1,*np.flatnonzero(np.asarray(months.iloc[1:])!=np.asarray(months.iloc[:-1]))+1})
    # Also exercise the rows immediately preceding month boundaries.
    positions=sorted({int(i) for i in positions}|{int(i-1) for i in positions if i>0})
    records=[engine.predict_one(X.iloc[i]) for i in positions]
    single=pd.DataFrame(records,index=X.index[positions],columns=inf.OUTPUT_COLUMNS).astype({'predicted_class_id':'int8'})
    check_outputs(single,X.index[positions])
    single_check=differences(full.iloc[positions],single)
    return {'partition':meta,'sections':sections,'maximum_normalized_row_sum_error':row_error,
            'repeat_full_batch_exact':True,'chunked':{'chunk_size':CHUNK_SIZE,'batches':len(chunks),**chunk_check},
            'single':{'positions':positions,**single_check},'tolerances':{'probability_atol':PROB_ATOL,
            'derived_atol':DERIVED_ATOL,'metric_atol':METRIC_ATOL,'normalized_row_sum_atol':1e-12}}


def run_readiness(*,verify_only=False):
    path=bundle.safe_path(BACKEND,REPORT_PATH)
    if verify_only and not path.is_file():
        raise FileNotFoundError(path)
    import pyarrow.parquet as pq
    # Targeted guard for known sealed paths; CLI also installs an open audit hook.
    with ExitStack() as stack:
        for module,name in ((pd,'read_parquet'),(pq,'ParquetFile'),(pq,'read_table')):
            stack.enter_context(patch.object(module,name,guarded(getattr(module,name))))
        for module,name in ((XGBClassifier,'fit'),(Booster,'update'),(Booster,'boost'),(cal,'fit_temperature')):
            stack.enter_context(patch.object(module,name,side_effect=AssertionError('Model/calibrator fitting forbidden.')))
        manifest,context=snapshot()
        engine=inf.InferenceEngine.load(bundle.bundle_path(BACKEND))
        X,y,t=calibration.load_validation()
        result=replay(engine,X,y,t,manifest)
        report={'version':VERSION,'status':'PASSED','source_context':context,
                'model_structure':manifest['model_structure'],'output_columns':list(inf.OUTPUT_COLUMNS),
                'replay':result,'policy':dict(POLICY)}
        report['readiness_id']=bundle.identity(report)
        require(snapshot()==(manifest,context),'Source changed during readiness verification.')
        return report,decision.publish(path,report,verify_only=verify_only)

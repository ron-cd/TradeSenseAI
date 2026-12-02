"""Phase 4.4A: immutable development-only alignment bundle; no trading evaluation."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import json
import os
import shutil
import tempfile

from ml.backtesting import historical_alignment as a
from ml.backtesting import synthetic_readiness as p, cost_readiness as cost

BACKEND = p.BACKEND
VERSION = 'historical-alignment-v1'
DIRECTORY = 'reports/backtesting-v1/' + VERSION
REPORT = 'alignment_readiness.json'
STREAM = 'aligned_market.csv'
IMPLEMENTATIONS = tuple('ml/backtesting/'+n for n in ('historical_alignment.py','alignment_readiness.py','explore_alignment_readiness.py'))
COST_ID = 'b52f18f09b09fa6e94023b1e2acab40121dca582caf884babb32aadbc9436c4e'
EXECUTION_ID = '8a96c3746593891a78f2d6b0f60ba91c9eef6c9d8cfef4d8768414b1c58f15f8'
COST_FP = {'bytes':802603,'sha256':'7115ce881ed5cff6d3aad012ee8f8702fd4151838e58dedeb66b1e7fdeaf9f72'}
VALIDATION_MANIFEST_ID = '747cba536fd6b405411a1193c46f2f77f19fa2aa5fb797f2aa476499285d82fc'
CANDLE_ROOT = 'data/processed/BTCUSDT/1m/BTCUSDT-1m-2024-11_to_2026-10-v1/candles-v1'
VALIDATION_ROOT = 'data/processed/supervised/supervised-v1/validation'
CONTRACT = {'market':'Binance BTCUSDT spot','interval_minutes':1,'partition':'validation',
    'start':a.START.isoformat(),'partition_end_exclusive':a.END.isoformat(),
    'rows':a.ROWS,'last_open':a.LAST_OPEN.isoformat(),'prediction_time':'open_plus_one_minute',
    'strategy_stream_columns':list(a.COLUMNS),'price_conversion':'shortest_roundtrip_float_decimal_no_rounding_eight_places',
    'probability_encoding':'python_float_repr_roundtrip','prediction_hash_encoding':'little_endian_float64_row_major_int8_class_ids',
    'tail_candles_excluded':15,'execution_window':'same_131025_candles_only',
    'last_decision':'expire_if_no_following_open','tail_execution_allowed':False,
    'feature_rebuild':'continuous_history_through_last_eligible_open_exact_float64_hash',
    'no_target_or_label_in_strategy_stream':True}
POLICY = {'historical_development_alignment_only':True,'development_period_previously_examined':True,
          'historical_strategy_evaluated':False,'threshold_selected':False,'strategy_selected':False,
          'model_fits':0,'calibrator_fits':0,'test_partition_used':False,'trading_approved':False,
          'labels_used_only_for_approved_partition_verification':True,'model_bytes_preserved':True}
require = p.require


def checked_path(root, name):
    path=root/name
    require(path.resolve()==path,'Redirected alignment path: '+name)
    return path


def expected_sections(readiness):
    return {k:{n:v[n] for n in ('observations','probabilities_sha256','predictions_sha256')}
            for k,v in readiness['replay']['sections'].items()}


def parent_snapshot(root):
    raw=cost.safe(root,cost.REPORT).read_bytes()
    report=p.verified(raw,'cost_readiness_id',COST_ID)
    require(p.fingerprint(raw)==COST_FP and report['execution_contract_id']==EXECUTION_ID==p.identity(report['execution_contract']),
            'Approved cost report changed.')
    context=cost.snapshot(root)
    require(report['source_context']==context,'Cost parent provenance changed.')
    # Its pinned identity and exact bytes authenticate the original cost scenarios.
    readiness=p.verified(p.safe(root,p.READINESS).read_bytes(),'readiness_id',p.READINESS_ID)
    manifest=p.verified(p.safe(root,p.MANIFEST).read_bytes(),'model_id',p.MODEL_ID)
    return report,readiness,manifest,{'cost_readiness_id':COST_ID,'execution_contract_id':EXECUTION_ID,
        'cost_report_fingerprint':COST_FP,'parent_source_context':context,
        'implementation_fingerprints':{n:p.fingerprint(checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}}


def raw_inputs(root, validation_manifest):
    """Pin exact approved continuous-history files, never enumerate test files."""
    from ml.preprocessing import explore_heldout as heldout
    from ml.preprocessing.partition_config import VALIDATION
    require(p.identity(validation_manifest)==VALIDATION_MANIFEST_ID,'Validation manifest identity changed.')
    expected=validation_manifest['input_fingerprints']['candle_provenance']
    names=tuple(f'candles_{y}-{m:02}.parquet' for y,m in
        [(2024,11),(2024,12)]+[(2025,m) for m in range(1,13)]+[(2026,m) for m in range(1,7)])
    for name in ('processed_manifest.json',*names):
        require(checked_path(root,CANDLE_ROOT+'/'+name).is_file(),'Missing raw input: '+name)
    paths, provenance=heldout.verified_month_paths(checked_path(root,CANDLE_ROOT),VALIDATION)
    require(tuple(path.name for path in paths)==names and set(provenance['source_files'])==set(names) and
            provenance==expected,'Approved raw candle provenance changed.')
    for path in paths:
        require(path==checked_path(root,CANDLE_ROOT+'/'+path.name),'Unexpected candle path.')
    return paths,provenance


def check_rebuilt(rebuilt, X, timestamps):
    import numpy as np
    import pandas as pd
    require(tuple(rebuilt.columns)==('open_time',*X.columns),'Rebuilt feature schema changed.')
    require(len(rebuilt)==len(X) and rebuilt.open_time.reset_index(drop=True).equals(
        timestamps.open_time.reset_index(drop=True)), 'Rebuilt feature times changed.')
    values=rebuilt.loc[:,list(X.columns)].to_numpy()
    original=X.to_numpy()
    require(values.dtype==original.dtype==np.dtype('float64') and np.isfinite(values).all() and
            np.array_equal(values,original) and np.ascontiguousarray(values).tobytes()==np.ascontiguousarray(original).tobytes(),
            'Exact causal-prefix feature rebuild failed.')
    return p.fingerprint(np.ascontiguousarray(values).tobytes())['sha256']


def load_and_align(root, readiness, manifest):
    from ml.preprocessing import dataset_registry as registry, explore_heldout as heldout
    from ml.preprocessing.partition_config import VALIDATION, DATA_START
    from app.features.feature_pipeline import build_features
    from ml.modeling import inference_readiness as ir, inference as inf, candidate_calibration as cal
    # Live provenance and environment as in Phase 3.8D, without its inference replay.
    live_manifest,live=ir.snapshot()
    require(live_manifest==manifest and live==readiness['source_context'],'Live inference provenance changed.')
    vm=registry.verify_partition_files(VALIDATION)
    paths,raw=raw_inputs(root,vm)
    X,y,t=cal.load_validation()
    columns=manifest['inference_contract']['feature_contract']['feature_columns']
    meta,_=cal.partition_contract(X,y,t,'validation',columns)
    require(meta==readiness['replay']['partition'],'Approved feature/label/time contract changed.')
    timing=t.loc[:,['open_time','prediction_time']].copy()
    # Future targets/labels are not passed into the inference or alignment layer.
    del y,t
    candles=heldout.read_context(paths,VALIDATION)
    # Rebuild from the original global starting point, but stop at the last
    # eligible prediction candle. The final 15 June candles cannot influence it.
    prefix=candles.loc[candles.open_time<=a.LAST_OPEN].reset_index(drop=True)
    del candles
    expected_rows=int((a.LAST_OPEN-DATA_START).total_seconds()//60)+1
    require(len(prefix)==expected_rows and prefix.open_time.iloc[0]==DATA_START and
            prefix.open_time.iloc[-1]==a.LAST_OPEN,'Continuous prefix coverage changed.')
    bars=prefix.loc[prefix.open_time>=a.START,list(a.CANDLE_COLUMNS)].reset_index(drop=True)
    rebuilt=build_features(prefix)
    del prefix
    rebuilt=rebuilt.loc[rebuilt.open_time>=a.START].reset_index(drop=True)
    feature_hash=check_rebuilt(rebuilt,X,timing)
    require(feature_hash==meta['features_sha256'],'Approved rebuilt feature fingerprint changed.')
    del rebuilt
    engine=inf.InferenceEngine.load(root/'reports/modeling-v1/final-model-v1')
    require(tuple(engine.feature_columns)==tuple(columns),'Inference feature contract changed.')
    output=engine.predict_batch(X)
    err=ir.check_outputs(output,X.index)
    market=a.align_frames(bars,X,timing,output,columns)
    expected=expected_sections(readiness)
    limits=a.validate_development(market,expected)
    # Keep only the label-free artifact; verification retains feature hash, not values.
    evidence={'validation_manifest_id':VALIDATION_MANIFEST_ID,'candle_provenance':raw,
        'feature_columns':columns,'features_sha256':feature_hash,'feature_rows':len(X),
        'historical_context_rows':expected_rows,'prefix_last_open':a.LAST_OPEN.isoformat(),
        'exact_feature_rebuild':True,'maximum_normalized_row_sum_error':err,
        'sections':expected,'boundaries':limits}
    return market,evidence


def verify_live_sources(root, readiness, manifest, evidence):
    from ml.preprocessing import dataset_registry as registry, explore_heldout as heldout
    from ml.preprocessing.partition_config import VALIDATION
    from ml.modeling import inference_readiness as ir
    require(ir.snapshot()==(manifest,readiness['source_context']),'Live inference source changed.')
    vm=registry.verify_partition_files(VALIDATION)
    _,raw=raw_inputs(root,vm)
    require(raw==evidence['candle_provenance'],'Raw inputs changed.')
    _,current=heldout.capture_inputs(VALIDATION)
    require(current==vm['input_fingerprints'],'Preprocessing source or artifact bytes changed.')


def make_report(context,evidence,data):
    report={'version':VERSION,'status':'PASSED','source_context':deepcopy(context),
        'alignment_contract':deepcopy(CONTRACT),'alignment_contract_id':p.identity(CONTRACT),
        'evidence':deepcopy(evidence),'stream_filename':STREAM,'stream_fingerprint':p.fingerprint(data),
        'policy':dict(POLICY)}
    report['alignment_readiness_id']=p.identity(report)
    return report


def verify_bundle(directory,report,data):
    require(directory.is_dir() and {v.name for v in directory.iterdir()}=={REPORT,STREAM},'Unexpected alignment bundle contents.')
    for n in (REPORT,STREAM):
        require((directory/n).is_file() and (directory/n).resolve()==directory/n,'Missing or redirected bundle file.')
    require(p.canonical(p.parse((directory/REPORT).read_bytes()))==p.canonical(report) and
            (directory/STREAM).read_bytes()==data,'Existing alignment bundle differs; no overwrite.')


def publish(root,report,data,*,verify_only=False,recheck=lambda:None):
    directory=checked_path(root,DIRECTORY)
    if directory.exists():
        verify_bundle(directory,report,data); recheck()
        return 'VERIFIED' if verify_only else 'REUSED'
    require(not verify_only,'Missing alignment bundle.')
    directory.parent.mkdir(parents=True,exist_ok=True)
    lock=checked_path(root,DIRECTORY+'.lock')
    lock.mkdir()  # cooperating writers only, fail closed on a stale lock
    stage=None
    try:
        if directory.exists():
            verify_bundle(directory,report,data); recheck(); return 'REUSED'
        stage=Path(tempfile.mkdtemp(prefix='.alignment-stage-',dir=directory.parent))
        for name,raw in ((STREAM,data),(REPORT,json.dumps(report,indent=4,allow_nan=False).encode()+b'\n')):
            with (stage/name).open('xb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
        verify_bundle(stage,report,data)
        recheck()
        require(not directory.exists(),'Concurrent alignment bundle appeared.')
        stage.rename(directory)
        return 'CREATED'
    finally:
        if stage is not None and stage.exists(): shutil.rmtree(stage)
        lock.rmdir()


def run_readiness(*,verify_only=False):
    import pandas as pd
    import pyarrow.parquet as pq
    from xgboost import XGBClassifier, Booster
    from ml.modeling import probability_calibration as cal
    from ml.modeling.explore_calibration import guarded
    root=BACKEND.resolve()
    if verify_only: require(checked_path(root,DIRECTORY).is_dir(),'Missing alignment bundle.')
    with ExitStack() as stack:
        for module,name in ((pd,'read_parquet'),(pq,'ParquetFile'),(pq,'read_table')):
            stack.enter_context(patch.object(module,name,guarded(getattr(module,name))))
        for module,name in ((XGBClassifier,'fit'),(Booster,'update'),(Booster,'boost'),(cal,'fit_temperature')):
            stack.enter_context(patch.object(module,name,side_effect=AssertionError('Fitting forbidden.')))
        parent,ready,manifest,context=parent_snapshot(root)
        market,evidence=load_and_align(root,ready,manifest)
        data=a.encode(market)
        # CSV round-trip must preserve the approved probabilities and class IDs.
        restored=a.decode(data)
        require(restored==market,'Aligned CSV round-trip changed.')
        report=make_report(context,evidence,data)
        def recheck():
            require(parent_snapshot(root)==(parent,ready,manifest,context),'Approved source changed.')
            verify_live_sources(root,ready,manifest,evidence)
        return publish(root,report,data,verify_only=verify_only,recheck=recheck),report


def load_aligned(*,approved_id):
    """Future consumers must supply the reviewed Phase 4.4A readiness identity.
    This does not reopen historical data. Verify the full bundle before use.
    """
    directory=checked_path(BACKEND.resolve(),DIRECTORY)
    require(directory.is_dir() and {v.name for v in directory.iterdir()}=={REPORT,STREAM},'Unexpected bundle contents.')
    require(all((directory/n).is_file() and (directory/n).resolve()==directory/n for n in (REPORT,STREAM)),
            'Redirected bundle file.')
    report=p.verified((directory/REPORT).read_bytes(),'alignment_readiness_id',approved_id)
    require(report['alignment_contract']==CONTRACT and report['alignment_contract_id']==p.identity(CONTRACT) and report['policy']==POLICY,
            'Alignment contract changed.')
    data=(directory/STREAM).read_bytes()
    require(report['stream_fingerprint']==p.fingerprint(data),'Aligned CSV changed.')
    verify_bundle(directory,report,data)
    market=a.decode(data)
    require(a.validate_development(market,report['evidence']['sections'])==report['evidence']['boundaries'],
            'Aligned window changed.')
    return market

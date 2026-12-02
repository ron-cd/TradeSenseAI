"""Synthetic tests only: no real market partitions or production model accessed."""
from datetime import datetime,timedelta,timezone
from decimal import Decimal
import hashlib
import struct
import numpy as np
import pandas as pd
import pytest

from ml.backtesting import historical_alignment as a, alignment_readiness as r
from ml.backtesting import simulator as sim, strategy as st, synthetic_readiness as p

COLS=tuple(f'f{i}' for i in range(28))


def fixture(n=5,start=a.START):
    times=pd.date_range(start,periods=n,freq='min').as_unit('us')
    bars=pd.DataFrame({'open_time':times,'open':100.,'high':101.,'low':99.,'close':100.25})
    X=pd.DataFrame(np.arange(n*28,dtype=np.float64).reshape(n,28),columns=COLS)
    timing=pd.DataFrame({'open_time':times,'prediction_time':times+pd.Timedelta(minutes=1)})
    q=np.array([(.1,.5,.4),(.4,.2,.4),(0.,1.,0.),(.5,.5,0.),(.2,.2,.6)]* ((n+4)//5))[:n]
    movement=q[:,0]+q[:,2];cond=np.divide(q[:,2],movement,out=np.full(n,.5),where=movement>0)
    order=np.array([1,0,2]);ids=order[np.argmax(q[:,order],axis=1)].astype('int8')
    output=pd.DataFrame({'p_down':q[:,0],'p_neutral':q[:,1],'p_up':q[:,2],'p_movement':movement,
        'p_up_given_movement':cond,'predicted_class_id':ids,'predicted_class':np.array(st.CLASS_NAMES)[ids],
        'confidence':q.max(axis=1)})
    return bars,X,timing,output


def market(n=5,start=a.START):return a.align_frames(*fixture(n,start),COLS)


def test_alignment():
    m=market();assert len(m.candles)==len(m.observations)==5
    assert m.candles[0].close==Decimal('100.25')
    assert [x.predicted_class_id for x in m.observations]==[1,0,1,1,2]
    assert m.observations[2].p_up_given_movement==.5
    assert all(c.close_time==o.prediction_time for c,o in zip(m.candles,m.observations))
    assert a.decode(a.encode(m))==m
    assert a.encode(m).splitlines()[0].decode()==','.join(a.COLUMNS)
    assert not {'label_id','target_time','future_return'}&set(a.COLUMNS)


@pytest.mark.parametrize('value',[0.,-1.,float('nan'),float('inf'),1.000000001,1e13,1, '1'])
def test_invalid_prices(value):
    with pytest.raises(ValueError):a.price(value)


@pytest.mark.parametrize('value',[.00000001,100.25,100000.01,1.23456789,1e12])
def test_valid_prices(value):assert float(a.price(value))==value


@pytest.mark.parametrize('kind',['missing','extra','order','duplicate','float32','nan','infinite','duplicate_index','shift_index'])
def test_features_rejected(kind):
    b,x,t,o=fixture()
    if kind=='missing':x=x.iloc[:,:-1]
    if kind=='extra':x['label_id']=0.
    if kind=='order':x=x.iloc[:,::-1]
    if kind=='duplicate':x.columns=[*COLS[:-1],COLS[0]]
    if kind=='float32':x=x.astype('float32')
    if kind=='nan':x.iloc[0,0]=np.nan
    if kind=='infinite':x.iloc[0,0]=np.inf
    if kind=='duplicate_index':x.index=[0,0,2,3,4]
    if kind=='shift_index':x.index=range(1,6)
    with pytest.raises(ValueError):a.align_frames(b,x,t,o,COLS)


@pytest.mark.parametrize('kind',['label','target','stale','future','naive','nonutc','seconds','nanosecond','gap','duplicate','reversed','raw_shift','missing','index'])
def test_timestamp_rejection(kind):
    b,x,t,o=fixture()
    if kind=='label':t['label_id']=1
    if kind=='target':t['target_time']=t.prediction_time+pd.Timedelta(minutes=15)
    if kind=='stale':t['prediction_time']-=pd.Timedelta(minutes=1)
    if kind=='future':t['prediction_time']+=pd.Timedelta(minutes=1)
    if kind=='naive':t['open_time']=t.open_time.dt.tz_localize(None)
    if kind=='nonutc':t['open_time']=t.open_time.dt.tz_convert('Asia/Manila')
    if kind=='seconds':
        for frame in (b,t):
            for k in frame.columns:
                if k.endswith('_time'):frame[k]+=pd.Timedelta(seconds=1)
    if kind=='nanosecond':
        for frame in (b,t):
            for k in frame.columns:
                if k.endswith('_time'):frame[k]=frame[k].astype('datetime64[ns, UTC]')+pd.Timedelta(nanoseconds=1)
    if kind in ('gap','duplicate','reversed'):
        times=t.open_time.copy()
        if kind=='gap':times.iloc[2:]+=pd.Timedelta(minutes=1)
        if kind=='duplicate':times.iloc[2]=times.iloc[1]
        if kind=='reversed':times=times.iloc[::-1].reset_index(drop=True)
        t['open_time']=b['open_time']=times;t['prediction_time']=times+pd.Timedelta(minutes=1)
    if kind=='raw_shift':b['open_time']+=pd.Timedelta(minutes=1)
    if kind=='missing':t.loc[0,'open_time']=pd.NaT
    if kind=='index':t.index=range(1,6)
    with pytest.raises(ValueError):a.align_frames(b,x,t,o,COLS)


@pytest.mark.parametrize('kind',['extra','order','nan','range','sum','movement','conditional','confidence','class_id','class_name','float32','id_dtype','index','short'])
def test_prediction_rejection(kind):
    b,x,t,o=fixture()
    if kind=='extra':o['target_time']=t.prediction_time
    if kind=='order':o=o.iloc[:,::-1]
    if kind=='nan':o.loc[0,'p_up']=np.nan
    if kind=='range':o.loc[0,'p_up']=1.1
    if kind=='sum':o.loc[0,'p_up']=.3
    if kind=='movement':o.loc[0,'p_movement']=.6
    if kind=='conditional':o.loc[0,'p_up_given_movement']=.7
    if kind=='confidence':o.loc[0,'confidence']=.7
    if kind=='class_id':o.loc[0,'predicted_class_id']=2
    if kind=='class_name':o.loc[0,'predicted_class']='UP'
    if kind=='float32':o['p_up']=o.p_up.astype('float32')
    if kind=='id_dtype':o['predicted_class_id']=o.predicted_class_id.astype('int64')
    if kind=='index':o.index=range(1,6)
    if kind=='short':o=o.iloc[:-1]
    with pytest.raises(ValueError):a.align_frames(b,x,t,o,COLS)


@pytest.mark.parametrize('kind',['high','low','dtype','extra','missing','negative','nonfinite'])
def test_invalid_candles(kind):
    b,x,t,o=fixture()
    if kind=='high':b.loc[0,'high']=90.
    if kind=='low':b.loc[0,'low']=102.
    if kind=='dtype':b['open']=b.open.astype('int64')
    if kind=='extra':b['volume']=100.
    if kind=='missing':b=b.drop(columns='close')
    if kind=='negative':b.loc[0,'open']=-100.
    if kind=='nonfinite':b.loc[0,'close']=np.inf
    with pytest.raises(ValueError):a.align_frames(b,x,t,o,COLS)


def test_hashes_and_boundaries():
    m=market(start=datetime(2026,4,30,23,58,tzinfo=timezone.utc));s=a.sections(m)
    assert s['2026-04']['observations']==2 and s['2026-05']['observations']==3
    assert s['overall']['probabilities_sha256']==hashlib.sha256(b''.join(struct.pack('<ddd',*v.probabilities) for v in m.observations)).hexdigest()
    assert s['overall']['predictions_sha256']==hashlib.sha256(bytes(v.predicted_class_id for v in m.observations)).hexdigest()
    b=a.boundaries(m);assert b['last_possible_fill']==m.candles[-1].open_time.isoformat() and b['last_decision']==m.candles[-1].close_time.isoformat()
    assert a.boundaries(market(1))['last_possible_fill'] is None


@pytest.mark.parametrize('kind',['extra_header','extra_row_field','class','noncanonical','stale','empty','duplicate','gap','invalid_probability'])
def test_csv_rejection(kind):
    data=a.encode(market());lines=data.decode().splitlines()
    if kind=='extra_header':lines[0]+=',label_id'
    if kind=='extra_row_field':lines[1]+=',1'
    if kind=='class':lines[1]=lines[1][:-1]+'2'
    if kind=='noncanonical':lines[1]=lines[1].replace(',0.1,',',0.10,')
    if kind=='stale':lines[1]=lines[1].replace('00:01:00','00:00:00')
    if kind=='empty':lines=lines[:1]
    if kind=='duplicate':lines[2]=lines[1]
    if kind=='gap':del lines[2]
    if kind=='invalid_probability':lines[1]=lines[1].replace(',0.4,',',NaN,')
    with pytest.raises(ValueError):a.decode(('\n'.join(lines)+'\n').encode())


def test_full_window(monkeypatch):
    m=market();monkeypatch.setattr(a,'ROWS',5);monkeypatch.setattr(a,'LAST_OPEN',m.candles[-1].open_time)
    assert a.validate_development(m,a.sections(m))==a.boundaries(m)
    with pytest.raises(ValueError):a.validate_development(m,{})
    with pytest.raises(ValueError):a.validate_development(market(4),a.sections(m))


@pytest.mark.parametrize('kind',['none','value','time','schema','dtype','negative_zero'])
def test_feature_rebuild(kind):
    b,x,t,o=fixture();rebuilt=pd.concat([t[['open_time']],x],axis=1)
    if kind=='value':rebuilt.loc[0,COLS[0]]=1.
    if kind=='time':rebuilt.loc[0,'open_time']+=pd.Timedelta(minutes=1)
    if kind=='schema':rebuilt=rebuilt.iloc[:,::-1]
    if kind=='dtype':rebuilt[COLS[0]]=rebuilt[COLS[0]].astype('float32');rebuilt=rebuilt.astype({k:'float32' for k in COLS})
    if kind=='negative_zero':rebuilt.loc[0,COLS[0]]=-0.
    if kind=='none':assert r.check_rebuilt(rebuilt,x,t)==hashlib.sha256(np.ascontiguousarray(x.to_numpy()).tobytes()).hexdigest()
    else:
        with pytest.raises(ValueError):r.check_rebuilt(rebuilt,x,t)


def test_real_feature_pipeline_prefix():
    from app.features.feature_pipeline import build_features,FEATURE_COLUMNS
    n=1250;idx=np.arange(n,dtype='float64');c=100+idx*.01+np.sin(idx/10)*.3
    bars=pd.DataFrame({'open_time':pd.date_range(a.START,periods=n,freq='min').as_unit('us'),
        'open':c,'high':c+.1,'low':c-.1,'close':c,'volume':10.+idx%3,'taker_buy_base_asset_volume':5.})
    full=build_features(bars);prefix=build_features(bars.iloc[:-15]);ref=full.iloc[:-15].reset_index(drop=True)
    X=ref.loc[:,list(FEATURE_COLUMNS)]
    assert r.check_rebuilt(prefix,X,ref[['open_time']])==hashlib.sha256(np.ascontiguousarray(X.to_numpy()).tobytes()).hexdigest()


def report_fixture():
    data=a.encode(market());return r.make_report({'dummy':True},{'sections':a.sections(market())},data),data


def test_publication_lifecycle(tmp_path):
    report,data=report_fixture()
    assert r.publish(tmp_path,report,data)=='CREATED'
    assert r.publish(tmp_path,report,data)=='REUSED'
    assert r.publish(tmp_path,report,data,verify_only=True)=='VERIFIED'
    assert not (tmp_path/(r.DIRECTORY+'.lock')).exists()


def test_missing_verify(tmp_path):
    with pytest.raises(ValueError):r.publish(tmp_path,*report_fixture(),verify_only=True)


@pytest.mark.parametrize('kind',['csv','report','extra','missing','rehash'])
def test_existing_tamper(tmp_path,kind):
    report,data=report_fixture();r.publish(tmp_path,report,data);d=tmp_path/r.DIRECTORY
    if kind=='csv':(d/r.STREAM).write_bytes(data+b'\n')
    if kind=='report':(d/r.REPORT).write_text('{}')
    if kind=='extra':(d/'extra.txt').write_text('x')
    if kind=='missing':(d/r.STREAM).unlink()
    if kind=='rehash':
        changed=dict(report);changed['policy']={};changed.pop('alignment_readiness_id');changed['alignment_readiness_id']=p.identity(changed)
        (d/r.REPORT).write_bytes(p.canonical(changed))
    with pytest.raises(ValueError):r.publish(tmp_path,report,data)


def test_failed_publication(tmp_path):
    def fail():raise ValueError('changed')
    with pytest.raises(ValueError):r.publish(tmp_path,*report_fixture(),recheck=fail)
    assert not (tmp_path/r.DIRECTORY).exists() and not list((tmp_path/r.DIRECTORY).parent.iterdir())


def test_lock(tmp_path):
    (tmp_path/(r.DIRECTORY+'.lock')).mkdir(parents=True)
    with pytest.raises(FileExistsError):r.publish(tmp_path,*report_fixture())
    assert not (tmp_path/r.DIRECTORY).exists()


def test_report_identity_and_copy():
    report,data=report_fixture();body=dict(report);cid=body.pop('alignment_readiness_id')
    assert cid==p.identity(body);assert report['stream_fingerprint']==p.fingerprint(data)
    report['alignment_contract']['rows']=0;report['policy']['model_fits']=99
    assert r.CONTRACT['rows']==131025 and r.POLICY['model_fits']==0


def test_approved_constants():
    assert a.LAST_OPEN==datetime(2026,6,30,23,44,tzinfo=timezone.utc)
    assert (a.LAST_OPEN-a.START)//timedelta(minutes=1)+1==a.ROWS
    assert (a.END-(a.LAST_OPEN+timedelta(minutes=1)))//timedelta(minutes=1)==15
    assert r.COST_ID=='b52f18f09b09fa6e94023b1e2acab40121dca582caf884babb32aadbc9436c4e'


def test_strategy_interface():
    from ml.backtesting.cost_execution import simulate_cost_strategy,ZERO
    m=market();cfg=st.StrategyConfig(st.Family.CLASS,Decimal('1'),1)
    result,decisions=simulate_cost_strategy(iter(m.candles),cfg,initial_cash=Decimal('1000'),execution=ZERO,observations=iter(m.observations))
    assert len(decisions)==len(m.candles)==len(result.simulation.steps)

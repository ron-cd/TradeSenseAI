"""Immutable consolidation of approved evidence; workspace-authenticated policy gate."""
from pathlib import Path
import json
from copy import deepcopy
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar
from ml.backtesting import development_readiness as dr, risk_readiness as prior
from ml.backtesting import readiness_assessment as sr

BACKEND=p.BACKEND
VERSION='consolidated-readiness-v1'
REPORT='reports/backtesting-v1/'+VERSION+'/strategy_readiness.json'
IMPLEMENTATIONS=tuple('ml/backtesting/'+n+'.py' for n in ('readiness_assessment','consolidated_readiness','explore_consolidated_readiness'))
require=p.require
# (path, identity prefix, readiness, contract, context, bytes, SHA-256)
PARENTS=(
 ('reports/backtesting-v1/development-comparison-v1/development_comparison.json','comparison','112ef8a55d7994355b985607902acf1bcfce8b20614b8e2129095e6b0a96e8c9','50fe58205df7999a2835b9f9304e1fd0a5dd6684baa937cea67262e0e6c30156','8f6a5cee078679175f4a315552ffd1e7f2adb9fb73299b911362d4717dbc99ac',691184,'96882dc4f14e96a64e93be72e186282f31202825b0aa9706341f6e76ad821806'),
 ('reports/backtesting-v1/performance-diagnostics-v1/performance_diagnostics.json','diagnostic','e74f4b5590a94a7a70c113950a37f0e6919d5678eb75e869a1260ac456cf21a1','9519a917d78d0e8d4c5cbfae66c7a647fa9d257374d8ed96a4267e5df629880f','1d1f88ff8311722e658bcf0324b6965f8f6b0b71f8423714d16ec81ac56947b3',269140,'3d7dfc7d98fef51ed872b0224475cce625ed6970bdfc5caa1e1c5daba204ca17'),
 ('reports/backtesting-v1/exposure-diagnostics-v1/exposure_diagnostics.json','exposure','65db929e1b150392604d55d843b1628f47552d5e57bd1a5837ecf3d0480b1837','f66e1e89671ac07a7737bc60ef1d473b55cd7c4b300c2cf58263d5de42b6cfd5','975954b5dc700620ab473eeca22027d4f6fc21405c0a8232378e4d9f30d87e03',591822,'9ede18bebbbd393a81ad9b95efe9b07c8696c1a92bf15ccbf4c6fb0bb77aa96a'),
 ('reports/backtesting-v1/risk-controls-v1/risk_readiness.json','risk','fb4262f1cf0ef5f35f01860256b50c0c6569f574a05abe64a7e3ca6fa6bae73f','c0e329516a83909cbec21ac4709d7fd9e50ce3fc4d267106ac3294043a7e2d49','08e6eea5cf9ac769de61faf9ba95fb1049ee3629a9b338e2c005b27a3a43f595',209581,'a219293278534b3147613cc3379813d759122046dad770036266d1016d3f9818'),
)


def parent_pins():
    return {name:{'path':path,'readiness_id':rid,'contract_id':cid,'source_context_id':sid,'fingerprint':{'bytes':size,'sha256':sha}} for path,name,rid,cid,sid,size,sha in PARENTS}


def authenticate_bundle(raws):
    require(len(raws)==len(PARENTS),'Parent inventory')
    out=[]
    for raw,(path,name,rid,cid,sid,size,sha) in zip(raws,PARENTS,strict=True):
        require(p.fingerprint(raw)=={'bytes':size,'sha256':sha},'Approved parent bytes changed: '+path)
        report=p.verified(raw,name+'_readiness_id',rid)
        require(report[name+'_contract_id']==p.identity(report[name+'_contract'])==cid and report['source_context_id']==p.identity(report['source_context'])==sid,'Parent identity mismatch: '+name)
        if out:
            require(report['source_context']['parent_source_context']==out[-1]['source_context'],'Nested parent context mismatch: '+name)
        out.append(report)
    return tuple(out)


def context_for(parents,fps):
    require(set(fps)==set(IMPLEMENTATIONS),'Implementation inventory')
    return {'approved_parents':parent_pins(),'parent_source_context':deepcopy(parents[-1]['source_context']),
            'implementation_fingerprints':deepcopy(fps)}


def contract():
    return {'version':VERSION,'reference_git_commit':'c71c36d47ff5bf02cc0abd33ad42ca164cd273d2',
            'parent_risk_id':PARENTS[-1][2],'disposition':'NO_TRADE','permissions':sr.permissions(),
            'unknown_capability':'DENY','default_without_verified_evidence':'DENY',
            'allowed_scope':'Development only: non-executing monitoring and probability delivery, isolated fictional testing, approved report analysis. No model-driven order simulation or real orders.',
            'authorization':'authorize requires the complete local immutable assessment and its authenticated source chain; exceptions deny; exact capability strings only; not a runtime sandbox or authenticated operator control.',
            'phase_4_6':'DEFERRED_NO_ELIGIBLE_STRATEGY','final_test_sealed':True,'production_authorization':False,
            'engineering_is_not_economic_readiness':True}


def policy():
    return dict(prior.policy())|{'consolidated_assessment_only':True,'operational_permissions_development_only':True,'final_test_unsealed':False,'paper_trading_authorized':False,'phase_4_6_deferred':True}


def snapshot(root):
    parents=authenticate_bundle(tuple(ar.checked_path(root,x[0]).read_bytes() for x in PARENTS))
    inputs=prior.snapshot(root)
    require(p.canonical(prior.build_report(*inputs))==p.canonical(parents[-1]),'Risk reconstruction mismatch')
    fps={n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}
    return context_for(parents,fps),parents


def build_report(ctx,parents):
    require(ctx==context_for(parents,ctx['implementation_fingerprints']),'Context mismatch')
    c=contract()
    out={'version':VERSION,'status':'PASSED','source_context':deepcopy(ctx),'source_context_id':p.identity(ctx),
         'readiness_contract':c,'readiness_contract_id':p.identity(c),'assessment':sr.assess(*parents),'policy':policy()}
    out['consolidated_readiness_id']=p.identity(out)
    return out


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve();target=ar.checked_path(root,REPORT)
    inputs=snapshot(root);expected=build_report(*inputs)
    require(snapshot(root)==inputs,'Sources changed during assessment')
    if target.exists():
        require(target.read_bytes()==json.dumps(expected,indent=2,ensure_ascii=True,allow_nan=False).encode()+b'\n','Existing assessment differs; refusing overwrite')
        return ('VERIFIED' if verify_only else 'REUSED'),expected
    require(not verify_only,'Assessment missing')
    dr.atomic_publish(target,expected)
    return 'CREATED',expected


def authorize(capability,*,backend=BACKEND):
    """Only grant listed development capabilities after complete local verification.

    Denied/unknown capabilities never read files. This does not submit orders.
    Caller must enforce the returned decision; this is not an OS security boundary.
    """
    decision=sr._policy_decision(capability)
    if not decision['allowed']:
        return decision
    try:
        status,report=run_readiness(verify_only=True,backend=backend)
        require(status=='VERIFIED' and report['readiness_contract']==contract() and report['assessment']['disposition']=='NO_TRADE','Unverified assessment')
        require(report['assessment']['production_authorization'] is False and report['assessment']['final_test_access'] is False,'Protected authorization changed')
    except Exception:
        return {'allowed':False,'reason':'EVIDENCE_UNVERIFIED'}
    return decision

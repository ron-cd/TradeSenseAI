"""Immutable diagnostics on the approved Phase 4.4D report."""
from pathlib import Path
from copy import deepcopy
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar
from ml.backtesting import comparison_readiness as cr, development_readiness as dr
from ml.backtesting import performance_diagnostics as d

BACKEND=p.BACKEND
VERSION='performance-diagnostics-v1'
REPORT='reports/backtesting-v1/'+VERSION+'/performance_diagnostics.json'
CMP_ID='112ef8a55d7994355b985607902acf1bcfce8b20614b8e2129095e6b0a96e8c9'
CMP_CONTRACT='50fe58205df7999a2835b9f9304e1fd0a5dd6684baa937cea67262e0e6c30156'
CMP_CONTEXT='8f6a5cee078679175f4a315552ffd1e7f2adb9fb73299b911362d4717dbc99ac'
CMP_FP={'bytes':691184,'sha256':'96882dc4f14e96a64e93be72e186282f31202825b0aa9706341f6e76ad821806'}
MILESTONE='c71c36d47ff5bf02cc0abd33ad42ca164cd273d2'
IMPLEMENTATIONS=tuple('ml/backtesting/'+n for n in ('performance_diagnostics.py','diagnostic_readiness.py','explore_performance_diagnostics.py'))
require=p.require


def contract():
    return {'version':VERSION,'parent_comparison_id':CMP_ID,'reference_git_commit':MILESTONE,
            'profiles':list(d.PROFILES),'candidate_count':41,'active_count':39,'cell_count':164,
            'classification':'NET_POSITIVE if liquidation pnl > 0; COST_ERODED if gross > 0 and liquidation pnl <= 0; FLAT_NO_COST if gross and cost are zero; otherwise GROSS_NONPOSITIVE',
            'costs':'paid fees + execution drag + estimated terminal exit fee and drag; exact within-run gross minus cost equals liquidation pnl',
            'per_closed_trade':'gross and total cost per closed trade only for flat terminal portfolio with positive closed trade count',
            'ratios':'exact rational strings; null for undefined quantities; median across configurations, omit null',
            'transitions':'strict positive vs nonpositive matched profile comparisons; not causal attribution',
            'eligibility':'preserve frozen gates, no reranking or selection',
            'limitations':['One previously examined development period; no independent statistical inference.',
                           'Overlapping configurations and hypothetical execution assumptions.',
                           'Aggregate summaries cannot identify individual signal timing, trade distribution tails or causal model attribution.',
                           'NO_TRADE preserved; no trading authorization.']}


def policy():
    return {'development_only':True,'historical_simulations_executed':0,'historical_csv_decoded':False,
            'new_configurations':0,'threshold_changes':False,'eligibility_changes':False,'candidate_ranked':False,
            'final_strategy_selected':False,'trading_approved':False,'test_partition_used':False,'model_fits':0,'calibrator_fits':0}


def authenticate(raw):
    require(p.fingerprint(raw)==CMP_FP,'Comparison bytes changed')
    report=p.verified(raw,'comparison_readiness_id',CMP_ID)
    require(report['comparison_contract_id']==p.identity(report['comparison_contract'])==CMP_CONTRACT and
            report['source_context_id']==p.identity(report['source_context'])==CMP_CONTEXT,'Comparison identity mismatch')
    require(report['policy']==cr.policy() and report['comparison_contract']==cr.contract(),'Comparison policy/contract changed')
    return report


def context_for(report, fps):
    require(set(fps)==set(IMPLEMENTATIONS),'Implementation inventory changed')
    return {'comparison_readiness_id':CMP_ID,'comparison_contract_id':CMP_CONTRACT,'comparison_source_context_id':CMP_CONTEXT,
            'comparison_report_fingerprint':dict(CMP_FP),'parent_source_context':deepcopy(report['source_context']),
            'implementation_fingerprints':deepcopy(fps)}


def snapshot(root):
    report=authenticate(ar.checked_path(root,cr.REPORT).read_bytes())
    context,parent=cr.snapshot(root)
    require(p.canonical(cr.build_report(context,parent))==p.canonical(report),'Parent reconstruction mismatch')
    return context_for(report,{n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}),report


def build_report(context,parent):
    require(context==context_for(parent,context['implementation_fingerprints']),'Context mismatch')
    c=contract()
    result={'version':VERSION,'status':'PASSED','source_context':deepcopy(context),'source_context_id':p.identity(context),
            'diagnostic_contract':c,'diagnostic_contract_id':p.identity(c),'analysis':d.analyze(parent),'policy':policy()}
    result['diagnostic_readiness_id']=p.identity(result)
    return result


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve(); target=ar.checked_path(root,REPORT)
    context,parent=snapshot(root); expected=build_report(context,parent)
    require(snapshot(root)==(context,parent),'Sources changed during diagnostics')
    if target.exists():
        require(p.canonical(p.parse(target.read_bytes()))==p.canonical(expected),'Existing diagnostic report differs; refusing overwrite')
        return ('VERIFIED' if verify_only else 'REUSED'),expected
    require(not verify_only,'Diagnostic report missing')
    dr.atomic_publish(target,expected)
    return 'CREATED',expected

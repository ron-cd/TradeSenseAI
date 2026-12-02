"""Immutable Phase 4.4D comparison, authenticated summaries only."""
from copy import deepcopy
from pathlib import Path
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar
from ml.backtesting import development_readiness as dr, development_comparison as dc

BACKEND=p.BACKEND
VERSION='development-comparison-v1'
DIRECTORY='reports/backtesting-v1/'+VERSION
REPORT=DIRECTORY+'/development_comparison.json'
DEV_ID='ddcdadbb8e0f6aa7a8b6ddcfe4c8f062be414b7d2942f3339a21d71ebdbaa2f8'
RUN_ID='b783cb63c84aa96b68c607d5b12657885a71083e33a4de672017a02c7416f3c0'
CONTEXT_ID='df7433ba092487e404fbf1208e15ae7bc236fb21ecac4d989b7ab90fe2e55d3c'
DEV_FP={'bytes':723740,'sha256':'f082f532b7784644f7d568b950d1caefdf9d372823fb80538376226d38463bb0'}
IMPLEMENTATIONS=tuple('ml/backtesting/'+n for n in ('development_comparison.py','comparison_readiness.py','explore_development_comparison.py'))
require=p.require


def contract():
    return {'version':VERSION,'parent_development_id':DEV_ID,'parent_run_contract_id':RUN_ID,
            'parent_source_context_id':CONTEXT_ID,'parent_protocol_id':dr.PROTOCOL_ID,
            'parent_evaluation_contract_id':dr.CONTRACT_ID,'run_count':164,'active_candidates':39,
            'primary_profile':'base','comparison':'approved evaluation_protocol.compare unchanged; rank eligible only',
            'benchmark':'same-profile cash/passive excess net return; passive entry validity recorded',
            'sensitivity':'matched candidate: base minus zero, stress minus base, delay minus base; signed differences, not causal attribution',
            'units':'source monetary strings unchanged; derived monetary differences exact rational USDT; return/drawdown/exposure/turnover differences exact ratios, multiply by 100 for percentage points where applicable',
            'cost_decomposition':'gross reference P&L minus paid fees, execution drag and estimated exit fee/drag equals terminal liquidation P&L',
            'monthly':'copy continuous source monthly records; positive month count strictly > 0; null return is not positive',
            'distributions':'counts by profile and active family; no pooled inference or independent-trial claims',
            'limitations':['Development period previously used for model selection; not independent final-test evidence.',
                'All 164 runs share one market stream; overlapping trades and multiple comparisons preclude IID significance claims.',
                'Costs and latency are hypothetical; no measured liquidity or exchange filters.',
                'Profile differences can reflect changed quantities, fills and decisions; not a pure causal fee estimate.',
                'Drawdown uses close liquidation snapshots, not intrabar extremes.',
                'NO_TRADE and REVIEW_SHORTLIST are research dispositions; neither is final strategy selection or trading approval.']}


def policy():
    return {'historical_results_compared':True,'historical_simulations_executed':0,
            'development_partition_only':True,'development_period_previously_examined':True,
            'historical_csv_decoded':False,'threshold_changes':False,'historical_threshold_optimization':False,
            'new_configurations':0,'eligibility_evaluated':True,'ranking_eligible_only':True,
            'final_strategy_selected':False,'trading_approved':False,'test_partition_used':False,
            'model_deserialized':False,'model_fits':0,'calibrator_fits':0,'remote_git_push_performed':False}


def authenticate_report(raw):
    require(p.fingerprint(raw)==DEV_FP,'Approved development report bytes changed.')
    report=p.verified(raw,'development_readiness_id',DEV_ID)
    require(report['source_context_id']==p.identity(report['source_context'])==CONTEXT_ID and
            report['run_contract_id']==p.identity(report['run_contract'])==RUN_ID,'Parent identity mismatch.')
    require(report['run_contract']==dr.run_contract() and report['policy']==dr.policy(),'Parent contract/policy changed.')
    require(p.canonical(dr.build_report(report['source_context'],report['run_contract'],report['cells']))==p.canonical(report),
            'Parent compact accounting/identity mismatch.')
    return report


def context_for(report, fingerprints):
    require(set(fingerprints)==set(IMPLEMENTATIONS),'Unexpected implementation inventory.')
    return {'development_readiness_id':DEV_ID,'run_contract_id':RUN_ID,'development_source_context_id':CONTEXT_ID,
            'development_report_fingerprint':dict(DEV_FP),'parent_source_context':deepcopy(report['source_context']),
            'implementation_fingerprints':deepcopy(fingerprints)}


def snapshot(root):
    """Verify parent bytes and all checkpoint records without market decoding."""
    raw=ar.checked_path(root,dr.REPORT).read_bytes()
    report=authenticate_report(raw)
    require(dr.snapshot(root)==report['source_context'],'Live parent context changed.')
    require(dr.load_prefix(root,report['run_contract'],CONTEXT_ID)==report['cells'],'Local checkpoints differ from approved report.')
    fps={n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}
    return context_for(report,fps),report


def build_report(context,parent):
    require(context==context_for(parent,context['implementation_fingerprints']),'Comparison context mismatch.')
    metrics={(c['candidate_id'],c['profile_id']):c['payload']['metrics'] for c in parent['cells']}
    require(len(metrics)==len(parent['cells'])==164,'Incomplete or duplicate experiment cells.')
    c=contract()
    result={'version':VERSION,'status':'PASSED','source_context':deepcopy(context),'source_context_id':p.identity(context),
            'comparison_contract':c,'comparison_contract_id':p.identity(c),
            'parent_inventory':deepcopy(parent['inventory']),'analysis':dc.analyze(metrics),'policy':policy()}
    result['comparison_readiness_id']=p.identity(result)
    return result


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve(); target=ar.checked_path(root,REPORT)
    context,parent=snapshot(root); expected=build_report(context,parent)
    require(snapshot(root)==(context,parent),'Sources changed during comparison.')
    if target.exists():
        require(p.canonical(p.parse(target.read_bytes()))==p.canonical(expected),'Existing comparison report differs; refusing overwrite.')
        return ('VERIFIED' if verify_only else 'REUSED'),expected
    require(not verify_only,'Comparison report required for verification.')
    # Atomic exclusive hardlink; a concurrent creator cannot overwrite a report.
    dr.atomic_publish(target,expected)
    return 'CREATED',expected

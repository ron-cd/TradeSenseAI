"""Immutable Phase 4.5B report; authenticate existing summaries, never rerun a strategy."""
from copy import deepcopy
from pathlib import Path
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar
from ml.backtesting import diagnostic_readiness as prior, development_readiness as dr
from ml.backtesting import comparison_readiness as cr, exposure_diagnostics as ex

BACKEND=p.BACKEND
VERSION='exposure-diagnostics-v1'
REPORT='reports/backtesting-v1/'+VERSION+'/exposure_diagnostics.json'
DIAG_ID='e74f4b5590a94a7a70c113950a37f0e6919d5678eb75e869a1260ac456cf21a1'
DIAG_CONTRACT='9519a917d78d0e8d4c5cbfae66c7a647fa9d257374d8ed96a4267e5df629880f'
DIAG_CONTEXT='1d1f88ff8311722e658bcf0324b6965f8f6b0b71f8423714d16ec81ac56947b3'
DIAG_FP={'bytes':269140,'sha256':'3d7dfc7d98fef51ed872b0224475cce625ed6970bdfc5caa1e1c5daba204ca17'}
IMPLEMENTATIONS=tuple('ml/backtesting/'+n for n in ('exposure_diagnostics.py','exposure_readiness.py','explore_exposure_diagnostics.py'))
require=p.require


def contract():
    return {'version':VERSION,'parent_diagnostic_id':DIAG_ID,'reference_git_commit':prior.MILESTONE,
            'profiles':list(ex.PROFILES),'months':dict(ex.MONTHS),'cells':164,
            'exposure':'BTC-positive close snapshots divided by all eligible snapshots; flat snapshots complement; not capital-weighted exposure or intrabar time',
            'drawdown':'approved liquidation-equity peak/trough witness; elapsed minutes from peak to trough only; null peak time denotes initial capital at first candle open; null duration for zero drawdown',
            'holding':'actual closed-trade holding minutes; open positions excluded from mean; turnover is executed notional divided by initial cash',
            'monthly':'end minus start liquidation equity; continuous monthly equity; exact signed changes telescope to net P&L',
            'concentration':'positive shares use positive monthly changes only; absolute shares use absolute changes; signed net shares may be negative or exceed one; null for zero denominator',
            'groups':'descriptive medians omit null; 1% exposure and 10% drawdown counts are descriptive only, not new gates',
            'sensitivity':'matched signed differences; not causal attribution',
            'unavailable':['full drawdown duration or recovery time','intrabar risk and capital-weighted exposure','trade-level profit concentration and distribution tails','daily or hourly P&L','monthly holding bars and trade counts','causal directional-error attribution'],
            'limitations':['Development only, shared market history and overlapping configurations; no statistical independence claims.', 'Monthly concentration uses three continuous liquidation marks, not trade-level realized profit.', 'No new eligibility criteria, ranking or selection; NO_TRADE preserved.']}


def policy():
    return dict(prior.policy()) | {'detailed_ledgers_reconstructed':False,'new_eligibility_gates':0,'remote_git_push_performed':False}


def authenticate(raw):
    require(p.fingerprint(raw)==DIAG_FP,'Approved diagnostic bytes changed')
    r=p.verified(raw,'diagnostic_readiness_id',DIAG_ID)
    require(r['diagnostic_contract_id']==p.identity(r['diagnostic_contract'])==DIAG_CONTRACT and r['source_context_id']==p.identity(r['source_context'])==DIAG_CONTEXT,'Diagnostic identity changed')
    require(r['policy']==prior.policy() and r['diagnostic_contract']==prior.contract(),'Diagnostic contract/policy changed')
    return r


def context_for(parent,fps):
    require(set(fps)==set(IMPLEMENTATIONS),'Implementation inventory changed')
    return {'diagnostic_readiness_id':DIAG_ID,'diagnostic_contract_id':DIAG_CONTRACT,'diagnostic_source_context_id':DIAG_CONTEXT,'diagnostic_report_fingerprint':dict(DIAG_FP),'parent_source_context':deepcopy(parent['source_context']),'implementation_fingerprints':deepcopy(fps)}


def snapshot(root):
    diag=authenticate(ar.checked_path(root,prior.REPORT).read_bytes())
    ctx,cmp=prior.snapshot(root)
    require(p.canonical(prior.build_report(ctx,cmp))==p.canonical(diag),'Diagnostic reconstruction mismatch')
    dev=cr.authenticate_report(ar.checked_path(root,dr.REPORT).read_bytes())
    require(cmp['source_context']['parent_source_context']==dev['source_context'],'Development context mismatch')
    return context_for(diag,{n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}),diag,cmp,dev


def build_report(ctx,diag,cmp,dev):
    require(ctx==context_for(diag,ctx['implementation_fingerprints']),'Context mismatch')
    c=contract()
    report={'version':VERSION,'status':'PASSED','source_context':deepcopy(ctx),'source_context_id':p.identity(ctx),'exposure_contract':c,'exposure_contract_id':p.identity(c),'analysis':ex.analyze(diag,cmp,dev),'policy':policy()}
    report['exposure_readiness_id']=p.identity(report)
    return report


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve(); target=ar.checked_path(root,REPORT)
    inputs=snapshot(root); expected=build_report(*inputs)
    require(snapshot(root)==inputs,'Sources changed during analysis')
    if target.exists():
        require(p.canonical(p.parse(target.read_bytes()))==p.canonical(expected),'Existing exposure report differs; refusing overwrite')
        return ('VERIFIED' if verify_only else 'REUSED'),expected
    require(not verify_only,'Exposure report missing')
    dr.atomic_publish(target,expected)
    return 'CREATED',expected

"""Freeze research protocol before historical strategy evaluation. No market decoding."""
from copy import deepcopy
from pathlib import Path
import json
import os
import tempfile
from decimal import Decimal
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar
from ml.backtesting import evaluation_protocol as e

BACKEND=p.BACKEND
VERSION='evaluation-protocol-v1'
REPORT='reports/backtesting-v1/'+VERSION+'/evaluation_protocol.json'
ALIGNMENT_ID='24a5ddcd87f5889378aff70bfc481fdbf1af945df00f160a3e94f82f370a016a'
ALIGNMENT_CONTRACT_ID='5bcf6a58cbc1dbe9d445d46f0d7a0389b8b543ea93b384ddcf718f4e79b0b31d'
ALIGNMENT_FP={'bytes':27526,'sha256':'e49aeb366902f4891f1bcbd3752ddf468df4728ea92f7ab00683674a3a443986'}
CSV_FP={'bytes':19485511,'sha256':'967de5e736994f5751d1c6a88c18aa7f68bc6fd55c578e2b7c616c4527f89027'}
IMPLEMENTATIONS=tuple('ml/backtesting/'+n for n in ('evaluation_protocol.py','protocol_readiness.py','explore_evaluation_protocol.py'))
require=p.require
POLICY={'protocol_frozen':True,'historical_csv_bytes_verified_only':True,
        'historical_csv_decoded':False,'historical_strategy_evaluated':False,
        'historical_threshold_optimization':False,'model_deserialized':False,'model_fits':0,
        'calibrator_fits':0,'test_partition_used':False,'final_strategy_selected':False,
        'trading_approved':False,'remote_git_push_performed':False,
        'development_period_previously_examined':True}


def contract():
    return {'parent_alignment_id':ALIGNMENT_ID,'parent_alignment_contract_id':ALIGNMENT_CONTRACT_ID,
        'market':'Binance BTCUSDT spot','rows':131025,'first_open':'2026-04-01T00:00:00+00:00',
        'last_open':'2026-06-30T23:44:00+00:00','last_mark':'2026-06-30T23:45:00+00:00',
        'execution_tail':False,'initial_cash_usdt':str(e.INITIAL_CASH),'initial_btc':'0',
        'allocation_ppm':e.ALLOCATION_PPM,'budget':'floor_quote_atoms(0.95 * min(available_cash,initial_cash))',
        'sizing':'largest_whole_1e-8_BTC_quantity_with_rounded_buy_notional_plus_fee_at_signal_close_le_budget_subject_to_simulator_quantity_limit',
        'sizing_note':'Same signal-time capital rule for passive and active; profits above initial capital are not reinvested; fill-time cost can exceed signal budget but not cash.',
        'zero_quantity':'HOLD; passive makes no later retry','affordability':'actual_open_fee_inclusive_recheck; no resizing or borrowing',
        'strategy_rule_adapter':'reuse_approved_StrategySession_one_atom_probe_replace_BUY_only_no_probe_fill',
        'thresholds':'inclusive; UP/DOWN symmetric; movement and conditional directional symmetric; original tie_break_and_timeout',
        'holding_durations_minutes':list(e.DURATIONS),'up_threshold_percent':list(e.UP_LEVELS),
        'movement_threshold_percent':list(e.MOVEMENT_LEVELS),'conditional_direction_threshold_percent':list(e.DIRECTION_LEVELS),
        'candidates':[p.encode(c) for c in e.candidates()],
        'execution_profiles':{n:p.encode(v) for n,v in e.profiles().items()},
        'run_order':[[c.candidate_id,n] for c in e.candidates() for n in e.profiles()],
        'candidate_count':41,'model_candidate_count':39,'run_count':164,'primary_profile':'base',
        'benchmark_policy':'cash and passive evaluated under every profile; same starting equity and allocation rule; passive one entry attempt only; report rejected passive as realized benchmark limitation; no shortlist if base passive entry fails',
        'execution_assumptions':'hypothetical Phase 4.3 profiles; not account-specific fees or measured spread/slippage; no exchange filters or liquidity constraints; zero additional delay is idealized',
        'monthly_accounting':'continuous; group by candle open UTC month; first month starts at initial cash; later months start at prior month final liquidation equity; no position/cash/order resets; month-end valuation not actual sale',
        'metrics':{
            'monetary_encoding':'exact decimal strings USDT except BTC quantity; ratios exact rational strings; null if denominator zero',
            'marked_return':'(final marked equity - initial cash) / initial cash',
            'net_return':'(final liquidation equity - initial cash) / initial cash; primary',
            'max_drawdown':'max((running peak - liquidation equity)/running peak), include initial cash as initial peak; close snapshots only',
            'closed_trade_statistics':'net realized closed trades only; wins >0 losses <0 breakeven =0; win rate wins/all; profit factor positive net pnl sum / absolute negative net pnl sum; expectancy mean net pnl USDT; worst trade min net pnl; mean holding elapsed actual fill minutes',
            'exposure':'fraction of candle snapshots with positive BTC holdings after open fill',
            'turnover':'sum executed adjusted fill notionals both sides / initial cash; excludes hypothetical terminal sale',
            'costs':'paid fees and execution drag; estimated remaining exit fee and drag separate; gross total pnl and net realized/unrealized',
            'orders':'filled buys/sells, rejected, expired, pending suppressions, fee suppressions, sizing suppressions, signal cash suppressions',
            'monthly_return':'(month end liquidation equity - month start liquidation equity) / month start liquidation equity; exact ratios; undefined if zero denominator',
            'benchmark_excess':'candidate net return minus same-profile benchmark net return in ratio units; base in shortlist audit; all profiles in Phase 4.4D',
            'annualization':'none; no IID confidence intervals or annualized Sharpe from minute observations'},
        'comparison':{'purpose':'development shortlist only; not final strategy selection',
            'eligible_families':['class_based','up_probability','movement_direction'],
            'base_passive_entry_must_fill':True,'base_strictly_beats_both_benchmarks':True,'base_min_closed_trades':30,
            'base_max_drawdown_ratio':'1/10','base_drawdown_no_worse_than_passive':True,
            'stress_and_delay_net_return_strictly_positive':True,'base_min_positive_months':2,
            'rank':['base_net_return_desc','base_max_drawdown_asc','candidate_id_asc'],
            'no_eligible':'NO_TRADE','otherwise':'REVIEW_SHORTLIST','final_selection':False,
            'missing_or_failed_run':'abort comparison; do not drop or replace candidates; retain zero-trade results'},
        'limitations':['39 active candidates x four profiles plus two benchmarks; 164 runs, correlated not independent trials',
            'April-June was used for model selection; development evidence only; no independent significance claim',
            'Overlapping labels, serial dependence, multiple comparisons and regime dependence may inflate apparent results',
            'No post-result threshold additions or removal under this protocol; any amendment requires a separately versioned protocol and disclosure',
            'Cash/no-trade remains valid; shortlist is not trading approval; final test requires frozen strategy and evaluation authorization']}


# Fixed fictional sizing vectors; no historical price data is consulted.
VECTORS=(('zero','1000','100'),('base','1000','100'),('stress','1000','100'),
         ('delay','1000','100'),('base','250.1234567890123456','123.45678901'),
         ('base','1500','100'),('base','0','100'),('stress','0.00000001','100000'),
         ('base','1000','0.00000001'))


def sizing_evidence():
    out=[]
    for profile,cash,close in VECTORS:
        qty,budget,cost=e.size_at_close(Decimal(cash),Decimal(close),e.profiles()[profile])
        out.append({'profile':profile,'cash':cash,'close':close,'quantity':str(qty),'budget':str(budget),'estimated_cost':str(cost)})
    return out


def snapshot(root):
    root=Path(root).resolve(); directory=ar.checked_path(root,ar.DIRECTORY)
    require(directory.is_dir() and {v.name for v in directory.iterdir()}=={ar.REPORT,ar.STREAM},'Unexpected alignment bundle contents.')
    raw=ar.checked_path(root,ar.DIRECTORY+'/'+ar.REPORT).read_bytes()
    report=p.verified(raw,'alignment_readiness_id',ALIGNMENT_ID)
    require(p.fingerprint(raw)==ALIGNMENT_FP and report['alignment_contract_id']==ALIGNMENT_CONTRACT_ID==p.identity(report['alignment_contract']) and
            report['alignment_contract']==ar.CONTRACT and report['policy']==ar.POLICY,'Approved alignment report changed.')
    # Hash opaque bytes, never parse the historical CSV here.
    require(p.fingerprint(ar.checked_path(root,ar.DIRECTORY+'/'+ar.STREAM).read_bytes())==CSV_FP==report['stream_fingerprint'],
            'Approved aligned CSV changed.')
    _,_,_,context=ar.parent_snapshot(root)
    require(report['source_context']==context,'Inherited source context changed.')
    return {'alignment_readiness_id':ALIGNMENT_ID,'alignment_contract_id':ALIGNMENT_CONTRACT_ID,
        'alignment_report_fingerprint':dict(ALIGNMENT_FP),'aligned_csv_fingerprint':dict(CSV_FP),
        'parent_source_context':deepcopy(context),
        'implementation_fingerprints':{n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}}


def build_report(context):
    c=contract(); require(len(c['candidates'])==41 and len(c['run_order'])==164,'Grid size changed.')
    report={'version':VERSION,'status':'PASSED','source_context':deepcopy(context),
        'evaluation_contract':c,'evaluation_contract_id':p.identity(c),
        'synthetic_sizing_evidence':sizing_evidence(),'policy':dict(POLICY)}
    report['protocol_readiness_id']=p.identity(report); return report


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve(); path=ar.checked_path(root,REPORT)
    if verify_only: require(path.is_file(),'Missing evaluation protocol.')
    context=snapshot(root); report=build_report(context)
    require(snapshot(root)==context,'Sources changed during protocol freeze.')
    if path.exists():
        require(p.canonical(p.parse(path.read_bytes()))==p.canonical(report),'Existing protocol differs; no overwrite.')
        return ('VERIFIED' if verify_only else 'REUSED'),report
    require(not verify_only,'Missing evaluation protocol.')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.protocol-stage-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(json.dumps(report,indent=4,ensure_ascii=True,allow_nan=False).encode()+b'\n');f.flush();os.fsync(f.fileno())
        require(snapshot(root)==context,'Sources changed before protocol publication.')
        try: os.link(temp,path)
        except FileExistsError:
            require(p.canonical(p.parse(path.read_bytes()))==p.canonical(report),'Concurrent protocol differs.')
            return 'REUSED',report
        return 'CREATED',report
    finally: Path(temp).unlink(missing_ok=True)

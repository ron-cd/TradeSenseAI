"""Phase 4.4C orchestration. Checkpoint integrity assumes a trusted workspace.
A hash is not a signature; full replay is required to authenticate numerical
results independently of previously stored checkpoints. Never ranks candidates.
"""
from copy import deepcopy
from pathlib import Path
from fractions import Fraction
from datetime import datetime
import json
import os
import tempfile
from ml.backtesting import synthetic_readiness as p, protocol_readiness as pr
from ml.backtesting import alignment_readiness as ar, development_backtest as d

BACKEND=p.BACKEND
VERSION='historical-development-v1'
DIRECTORY='reports/backtesting-v1/'+VERSION
REPORT=DIRECTORY+'/development_backtest.json'
CHECKPOINTS=DIRECTORY+'/checkpoints'
LOCK='reports/backtesting-v1/.'+VERSION+'.lock'
PROTOCOL_ID='fb6521a55c2a87ae7f142f7a433714f05dec900f587128e1547abbab0bd15028'
CONTRACT_ID='58b3b8ae67704bb793be2218e41494360046c8923e844a0f2b9ec5f6696e7d82'
PROTOCOL_FP={'bytes':54741,'sha256':'ec77f3402d8d2dfee00f31164c34cf0dc3fc64df38d0e1733480b018b54a4f16'}
IMPLEMENTATIONS=tuple('ml/backtesting/'+n for n in ('development_backtest.py','development_readiness.py','explore_development_backtest.py'))
require=p.require


def policy():
    return {'historical_strategy_evaluated':True,'development_partition_only':True,
            'development_period_previously_examined':True,'threshold_changes':False,
            'historical_threshold_optimization':False,'eligibility_evaluated':False,'candidate_ranked':False,
            'final_strategy_selected':False,'trading_approved':False,'test_partition_used':False,
            'model_deserialized':False,'model_fits':0,'calibrator_fits':0,'remote_git_push_performed':False}


def run_contract():
    return {'version':VERSION,'parent_protocol_id':PROTOCOL_ID,'parent_evaluation_contract_id':CONTRACT_ID,
            'stream_fingerprint':dict(pr.CSV_FP),'rows_per_run':131025,'run_count':164,
            'run_order':deepcopy(pr.contract()['run_order']), 'months':dict(d.MONTHS),
            'first_open':'2026-04-01T00:00:00+00:00','last_open':'2026-06-30T23:44:00+00:00',
            'last_mark':'2026-06-30T23:45:00+00:00','execution_tail':False,
            'ledger_hash':'SHA256 of each record encoded with approved synthetic_readiness.encode and canonical JSON, followed by LF, in ledger order; empty ledger SHA256 of empty bytes',
            'ledgers':['steps','orders','trades','decisions','step_costs','order_costs','trade_costs'],
            'checkpoint_policy':'one immutable self-hashed checkpoint per run, contiguous prefix only, bound to source context and run contract; trusted workspace; full replay detects rehashed numerical changes',
            'execution_policy':'sequential; one full result at a time; exact per-step independent accounting reconciliation; frozen summary cross-check; no ranking',
            'verification_policy':'verify-only checks all checkpoint and report identities, source bytes and compact evidence; replay repeats every simulation and matches all records by fingerprints and summaries'}


def snapshot(root):
    raw=ar.checked_path(root,pr.REPORT).read_bytes()
    require(p.fingerprint(raw)==PROTOCOL_FP,'Approved evaluation protocol bytes changed.')
    parent=p.verified(raw,'protocol_readiness_id',PROTOCOL_ID)
    require(parent['evaluation_contract_id']==p.identity(parent['evaluation_contract'])==CONTRACT_ID,'Unapproved evaluation contract.')
    pc=pr.snapshot(root)
    require(p.canonical(pr.build_report(pc))==p.canonical(parent),'Frozen protocol reconstruction differs.')
    return {'protocol_readiness_id':PROTOCOL_ID,'evaluation_contract_id':CONTRACT_ID,
            'protocol_report_fingerprint':dict(PROTOCOL_FP),'parent_source_context':pc,
            'implementation_fingerprints':{n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}}


def load_market(root):
    raw=ar.checked_path(root,ar.DIRECTORY+'/'+ar.REPORT).read_bytes()
    require(p.fingerprint(raw)==pr.ALIGNMENT_FP,'Alignment report bytes changed.')
    r=p.verified(raw,'alignment_readiness_id',pr.ALIGNMENT_ID)
    data=ar.checked_path(root,ar.DIRECTORY+'/'+ar.STREAM).read_bytes()
    require(p.fingerprint(data)==pr.CSV_FP==r['stream_fingerprint'],'Approved CSV bytes changed.')
    market=ar.a.decode(data)
    require(ar.a.validate_development(market,r['evidence']['sections'])==r['evidence']['boundaries'],'Aligned boundaries changed.')
    return market


def sha(value):
    return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def validate_payload(payload,contract,candidate,profile):
    """Compact checkpoint consistency, not independent replay of missing ledgers."""
    require(set(payload)=={'metrics','evidence','ledger_sha256'},'Cell payload schema mismatch.')
    m,v,h=payload['metrics'],payload['evidence'],payload['ledger_sha256']; f=Fraction
    require(set(m)==set(('initial_cash final_marked_equity final_liquidation_equity marked_return net_return max_drawdown closed_trades wins losses breakeven_trades win_rate profit_factor closed_trade_net_profit expectancy_usdt worst_trade_usdt mean_holding_minutes exposure turnover filled_buys filled_sells rejected_orders expired_orders pending_suppressions fee_suppressions sizing_suppressions signal_cash_suppressions fees_paid execution_drag estimated_exit_fee estimated_exit_drag gross_total_pnl net_realized_pnl net_unrealized_pnl final_quantity months').split()) and
            set(v)==set(('bars order_events closed_trades bars_in_position turnover_notional winning_pnl losing_pnl_absolute holding_minutes_sum final_cash final_cost_basis final_market_value gross_realized_pnl gross_unrealized_pnl drawdown_witness').split()),'Unexpected compact evidence schema.')
    require(set(h)==set(contract['ledgers']) and all(sha(x) for x in h.values()),'Ledger hash schema mismatch.')
    empty=p.fingerprint(b'')['sha256']
    for key,n in (('steps',v['bars']),('step_costs',v['bars']),('decisions',v['bars']),('orders',v['order_events']),('order_costs',v['order_events']),('trades',v['closed_trades']),('trade_costs',v['closed_trades'])):
        require((h[key]==empty)==(n==0),'Ledger hash/count mismatch.')
    require(all(type(v[k]) is int for k in ('bars','closed_trades','order_events')) and v['bars']==contract['rows_per_run'] and v['closed_trades']==m['closed_trades']==m['filled_sells'],'Cell count mismatch.')
    counters=('closed_trades','wins','losses','breakeven_trades','filled_buys','filled_sells','rejected_orders','expired_orders','pending_suppressions','fee_suppressions','sizing_suppressions','signal_cash_suppressions')
    require(all(type(m[k]) is int and 0<=m[k]<=v['bars'] for k in counters),'Invalid count.')
    require(type(v['bars_in_position']) is int and 0<=v['bars_in_position']<=v['bars'] and
            type(v['holding_minutes_sum']) is int and 0<=v['holding_minutes_sum']<=v['bars'],'Invalid exposure/duration.')
    require(v['order_events']==sum(m[k] for k in ('filled_buys','filled_sells','rejected_orders','expired_orders'))<=v['bars'] and m['expired_orders']<=1,'Order count mismatch.')
    require(m['wins']+m['losses']+m['breakeven_trades']==m['closed_trades'] and m['filled_buys']-m['filled_sells']==int(f(m['final_quantity'])>0),'Trade/position count mismatch.')
    initial=f(m['initial_cash']); cash=f(v['final_cash']); cost=f(v['final_cost_basis']); value=f(v['final_market_value']); marked=f(m['final_marked_equity']); liq=f(m['final_liquidation_equity']); qty=f(m['final_quantity'])
    realized=f(m['net_realized_pnl']); unreal=f(m['net_unrealized_pnl']); fees=f(m['fees_paid']); drag=f(m['execution_drag']); exit_fee=f(m['estimated_exit_fee']); exit_drag=f(m['estimated_exit_drag']); gross=f(m['gross_total_pnl']); win=f(v['winning_pnl']); loss=f(v['losing_pnl_absolute']); n=m['closed_trades']
    require(initial==1000 and min(cash,cost,value,marked,liq,qty,fees,drag,exit_fee,exit_drag,win,loss)>=0 and (qty==0)==(cost==0)==(value==0),'Terminal state invalid.')
    require(cash+cost==initial+realized and marked==cash+value==initial+realized+unreal==initial+gross-fees-drag and unreal==value-cost and liq==marked-exit_fee-exit_drag,'Terminal accounting mismatch.')
    require(gross==f(v['gross_realized_pnl'])+f(v['gross_unrealized_pnl']) and realized==win-loss==f(m['closed_trade_net_profit']),'Trade P&L mismatch.')
    def rat(x,y):return str(x/y) if y else None
    expected={'marked_return':rat(marked-initial,initial),'net_return':rat(liq-initial,initial),'win_rate':rat(f(m['wins']),n),'profit_factor':rat(win,loss),'expectancy_usdt':rat(realized,n),'mean_holding_minutes':rat(f(v['holding_minutes_sum']),n),'exposure':rat(f(v['bars_in_position']),v['bars']),'turnover':rat(f(v['turnover_notional']),initial)}
    require(all(m[k]==x for k,x in expected.items()),'Summary ratio mismatch.')
    require((m['worst_trade_usdt'] is None)==(n==0) and (n!=0 or win==loss==0) and (m['wins']>0)==(win>0) and (m['losses']>0)==(loss>0),'Closed-trade evidence mismatch.')
    if n: require((f(m['worst_trade_usdt'])<0)==(m['losses']>0) and f(m['worst_trade_usdt'])*n<=realized,'Worst trade mismatch.')
    witness=v['drawdown_witness']; require(set(witness)=={'peak','trough','peak_time','trough_time'},'Drawdown witness schema mismatch.'); peak=f(witness['peak']); trough=f(witness['trough']); dd=f(m['max_drawdown'])
    require(peak>=initial and 0<=trough<=peak and dd==(peak-trough)/peak and dd>=(max(initial,liq)-liq)/max(initial,liq),'Drawdown evidence mismatch.')
    if dd:
        first=datetime.fromisoformat(contract['first_open']); last=datetime.fromisoformat(contract['last_mark']); tt=datetime.fromisoformat(witness['trough_time']); pt=datetime.fromisoformat(witness['peak_time']) if witness['peak_time'] is not None else first
        require(first<=pt<tt<=last,'Drawdown witness outside stream.')
    else: require(witness['peak_time'] is None and witness['trough_time'] is None,'Unexpected drawdown witness.')
    require(set(m['months'])==set(contract['months']),'Month coverage changed.')
    last=initial
    for month,bars in sorted(contract['months'].items()):
        r=m['months'][month]; require(set(r)=={'bars','start_liquidation_equity','end_liquidation_equity','return'},'Month schema mismatch.'); end=f(r['end_liquidation_equity'])
        require(r['bars']==bars and f(r['start_liquidation_equity'])==last and end>=0 and r['return']==rat(end-last,last),'Monthly continuity mismatch.')
        last=end
    require(last==liq and sum(contract['months'].values())==v['bars'],'Terminal month mismatch.')
    if candidate=='cash':require(v['order_events']==v['bars_in_position']==0 and marked==liq==initial and dd==0 and fees==drag==0,'Cash benchmark changed.')
    if candidate=='passive':require(v['order_events']<=1 and m['closed_trades']==0,'Passive benchmark changed.')
    if profile=='zero':require(fees==drag==exit_fee==exit_drag==0,'Zero-cost profile charged costs.')


def make_cell(index,pair,payload,context_id,contract):
    candidate,profile=pair; validate_payload(payload,contract,candidate,profile)
    cell={'index':index,'candidate_id':candidate,'profile_id':profile,'source_context_id':context_id,
          'run_contract_id':p.identity(contract),'payload':deepcopy(payload)}
    cell['checkpoint_id']=p.identity(cell); return cell


def verify_cell(cell,index,pair,context_id,contract):
    require(p.canonical(cell)==p.canonical(make_cell(index,pair,cell['payload'],context_id,contract)), 'Checkpoint identity or context mismatch.')
    return cell


def checkpoint_name(index,pair): return f'{index:03d}_{pair[0]}_{pair[1]}.json'


def load_prefix(root,contract,context_id):
    directory=ar.checked_path(root,CHECKPOINTS)
    if not directory.exists():return []
    require(directory.is_dir(),'Invalid checkpoint directory.')
    actual={x.name for x in directory.iterdir()}
    order=contract['run_order']; expected={checkpoint_name(i,pair) for i,pair in enumerate(order[:len(actual)],1)}
    require(actual==expected,'Checkpoint directory must contain exactly a contiguous prefix; no gaps or extra files.')
    return [verify_cell(p.parse(ar.checked_path(root,CHECKPOINTS+'/'+checkpoint_name(i,pair)).read_bytes()),i,pair,context_id,contract) for i,pair in enumerate(order[:len(actual)],1)]


def atomic_publish(path,report):
    """Exclusive hardlink, same filesystem; no overwrite. Temp is outside checkpoint directory."""
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.development-stage-',suffix='.tmp',dir=path.parent.parent if path.parent.name=='checkpoints' else path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(json.dumps(report,indent=2,ensure_ascii=True,allow_nan=False).encode()+b'\n');f.flush();os.fsync(f.fileno())
        os.link(temp,path)
    finally:Path(temp).unlink(missing_ok=True)


def build_report(context,contract,cells):
    require(len(cells)==contract['run_count']==len(contract['run_order']),'Incomplete experiment.')
    context_id=p.identity(context)
    for i,(pair,cell) in enumerate(zip(contract['run_order'],cells,strict=True),1):verify_cell(cell,i,pair,context_id,contract)
    report={'version':VERSION,'status':'PASSED','source_context':deepcopy(context),'source_context_id':context_id,
            'run_contract':deepcopy(contract),'run_contract_id':p.identity(contract),'cells':deepcopy(cells),
            'inventory':{'runs':len(cells),'completed_candle_events':sum(c['payload']['evidence']['bars'] for c in cells),
                         'order_events':sum(c['payload']['evidence']['order_events'] for c in cells),
                         'closed_trades':sum(c['payload']['metrics']['closed_trades'] for c in cells)},'policy':policy()}
    report['development_readiness_id']=p.identity(report);return report


def run_readiness(*,mode='run',backend=BACKEND,progress=print):
    require(mode in ('run','verify','replay'),'Unknown execution mode.')
    root=Path(backend).resolve(); path=ar.checked_path(root,REPORT);lock=ar.checked_path(root,LOCK)
    lock.parent.mkdir(parents=True,exist_ok=True)
    try:lock.mkdir()
    except FileExistsError as exc:raise ValueError('Experiment lock exists; check for an active process before removing a stale empty lock.') from exc
    try:
        context=snapshot(root); contract=run_contract(); context_id=p.identity(context)
        cells=load_prefix(root,contract,context_id); total=contract['run_count'];order=contract['run_order']
        existing=path.exists()
        if existing or mode!='run':
            require(existing,'Complete report required for verification/replay.')
            expected=build_report(context,contract,cells)
            require(p.canonical(p.parse(path.read_bytes()))==p.canonical(expected),'Published report differs from verified checkpoints.')
            if mode=='replay':
                market=load_market(root)
                for i,pair in enumerate(order,1):
                    progress(f'[{i}/{total}] REPLAY {pair[0]} / {pair[1]}')
                    actual=make_cell(i,pair,d.execute_cell(market,*pair),context_id,contract)
                    require(p.canonical(actual)==p.canonical(cells[i-1]),f'Replay mismatch at cell {i}.')
            require(snapshot(root)==context,'Sources changed during verification.')
            require(load_prefix(root,contract,context_id)==cells and p.canonical(p.parse(path.read_bytes()))==p.canonical(expected),'Report/checkpoints changed during verification.')
            return {'run':'REUSED','verify':'VERIFIED','replay':'REPLAYED'}[mode],expected
        progress(f'Validated checkpoint prefix: {len(cells)}/{total}')
        if len(cells)<total:
            market=load_market(root)
            for i,pair in enumerate(order[len(cells):],len(cells)+1):
                progress(f'[{i}/{total}] RUN {pair[0]} / {pair[1]}')
                cell=make_cell(i,pair,d.execute_cell(market,*pair),context_id,contract)
                require(snapshot(root)==context,'Sources changed before checkpoint publication.')
                target=ar.checked_path(root,CHECKPOINTS+'/'+checkpoint_name(i,pair))
                atomic_publish(target,cell);cells.append(cell)
                progress(f'[{i}/{total}] CHECKPOINTED')
        require(snapshot(root)==context,'Sources changed during experiment; do not reuse mismatched checkpoints.')
        require(load_prefix(root,contract,context_id)==cells,'Checkpoint files changed before publication.')
        report=build_report(context,contract,cells);atomic_publish(path,report)
        return 'CREATED',report
    finally:lock.rmdir()

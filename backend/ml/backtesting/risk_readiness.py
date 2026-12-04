"""Phase 4.5C: immutable synthetic safety evidence, no historical replay."""
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar
from ml.backtesting import exposure_readiness as prior, development_readiness as dr
from ml.backtesting.risk_controls import RiskConfig, RiskEngine, Q, ACK, SYNTHETIC_STRATEGY

BACKEND=p.BACKEND
VERSION='risk-controls-v1'
REPORT='reports/backtesting-v1/'+VERSION+'/risk_readiness.json'
EXPOSURE_ID='65db929e1b150392604d55d843b1628f47552d5e57bd1a5837ecf3d0480b1837'
EXPOSURE_CONTRACT='f66e1e89671ac07a7737bc60ef1d473b55cd7c4b300c2cf58263d5de42b6cfd5'
EXPOSURE_CONTEXT='975954b5dc700620ab473eeca22027d4f6fc21405c0a8232378e4d9f30d87e03'
EXPOSURE_FP={'bytes':591822,'sha256':'9ede18bebbbd393a81ad9b95efe9b07c8696c1a92bf15ccbf4c6fb0bb77aa96a'}
IMPLEMENTATIONS=tuple('ml/backtesting/'+n+'.py' for n in ('risk_controls','risk_readiness','explore_risk_readiness'))
require=p.require
T=946684800  # 2000-01-01 UTC, fictional data only
P=1000*10**8
SIZE=40000000


def fixtures():
    def ev(k,t,**kw):return {'kind':k,'now':T+t,**kw}
    def mark(t,price=P,close=None):return ev('MARK',t,price=price,close_time=T+(t if close is None else close))
    def buy(t=0,q=SIZE,strategy=SYNTHETIC_STRATEGY):return ev('REQUEST',t,side='BUY',quantity=q,strategy=strategy)
    def sell(t=0):return ev('REQUEST',t,side='SELL',quantity=0,strategy='risk-exit')
    def fill(t=0,price=P):return ev('FILL',t,order_id='pending',price=price)
    def end(k,t):return ev(k,t,order_id='pending')
    def recover(t,ack=ACK,head='head'):return ev('RECOVER',t,ack=ack,expected_head=head)
    def account(t,cash,quantity):return ev('ACCOUNT',t,cash=cash,quantity=quantity)
    def case(name,events,expected,*,authorized=True,**kwargs):
        return {'name':name,'config':asdict(RiskConfig(synthetic_authorized=authorized,**kwargs)),
                'events':events,'expected':expected.split('|')}
    # Expected outcomes are declared independently of the engine's result.
    return [
        case('default_no_trade',[mark(0),buy(),sell(),ev('REQUEST',0,side='HOLD',quantity=0,strategy='none')],
             'MARKED|BLOCKED:NO_AUTHORIZATION|BLOCKED:NO_POSITION|HOLD',authorized=False),
        case('authorized_roundtrip',[mark(0),buy(),buy(),fill(),mark(60,P+10**8),sell(60),fill(60,P+10**8)],
             'MARKED|QUEUED|BLOCKED:PENDING_ORDER|FILLED|MARKED|QUEUED|FILLED'),
        case('wrong_strategy',[mark(0),buy(strategy='not-approved')],'MARKED|BLOCKED:NO_AUTHORIZATION'),
        case('allocation_fee_boundary',[mark(0),buy(q=50000000)],'MARKED|BLOCKED:ALLOCATION_LIMIT'),
        case('quantity_limit',[mark(0),buy(q=100000001)],'MARKED|BLOCKED:QUANTITY_LIMIT'),
        case('cash_reserve',[mark(0),buy()],'MARKED|BLOCKED:CASH_RESERVE',reserve_atoms=700*Q),
        case('insufficient_cash',[mark(0),buy(q=100000000)],'MARKED|BLOCKED:INSUFFICIENT_CASH'),
        case('fill_price_gap',[mark(0),buy(),fill(price=1300*10**8)],'MARKED|QUEUED|REJECTED:ALLOCATION_LIMIT'),
        case('projected_loss',[mark(0),buy()],'MARKED|BLOCKED:PROJECTED_LOSS_LIMIT',daily_loss_ppm=500),
        case('emergency_pending',[mark(0),buy(),ev('EMERGENCY',0),fill(),buy(),recover(0),buy()],
             'MARKED|QUEUED|SUSPENDED|REJECTED:PERSISTENT_SUSPENSION|BLOCKED:PERSISTENT_SUSPENSION|RECOVERED|QUEUED'),
        case('emergency_exit',[mark(0),buy(),fill(),ev('EMERGENCY',0),sell(),fill(),buy(),recover(0)],
             'MARKED|QUEUED|FILLED|SUSPENDED|QUEUED|FILLED|BLOCKED:PERSISTENT_SUSPENSION|RECOVERED'),
        case('daily_midnight',[mark(86220),buy(86220),fill(86220),mark(86280,950*10**8),sell(86280),fill(86280,950*10**8),buy(86280),recover(86280),mark(86340,950*10**8),mark(86400,950*10**8),buy(86400)],
             'MARKED|QUEUED|FILLED|MARKED|QUEUED|FILLED|BLOCKED:DAILY_SUSPENSION|BLOCKED:RECOVERY_LOSS_LIMIT|MARKED|MARKED|QUEUED',fee_ppm=0,adverse_ppm=0),
        case('drawdown_persistent',[mark(86280),buy(86280),fill(86280),mark(86340,875*10**8),sell(86340),fill(86340,875*10**8),mark(86400,875*10**8),recover(86400),buy(86400)],
             'MARKED|QUEUED|FILLED|MARKED|QUEUED|FILLED|MARKED|BLOCKED:RECOVERY_LOSS_LIMIT|BLOCKED:PERSISTENT_SUSPENSION',fee_ppm=0,adverse_ppm=0),
        case('stale_future_duplicate_gap',[buy(),mark(0),buy(61),mark(61,close=120),mark(62,close=0),mark(120),buy(120),recover(120),buy(120)],
             'BLOCKED:DATA_NOT_FRESH|MARKED|BLOCKED:DATA_NOT_FRESH|BLOCKED:INVALID_MARK|BLOCKED:INVALID_MARK|MARKED|BLOCKED:PERSISTENT_SUSPENSION|RECOVERED|QUEUED'),
        case('account_reconcile_exit',[mark(0),buy(),fill(),account(0,1,0),sell(),account(0,1000*Q-4005001000000000000,SIZE),sell(),fill(),recover(0)],
             'MARKED|QUEUED|FILLED|BLOCKED:ACCOUNT_MISMATCH|BLOCKED:ACCOUNT_UNRECONCILED|RECONCILED|QUEUED|FILLED|RECOVERED'),
        case('execution_failures',[mark(0),buy(),end('REJECT',0),buy(),end('REJECT',0),buy(),recover(0,ack='wrong'),recover(0,head='wrong'),recover(0),buy()],
             'MARKED|QUEUED|REJECTED:EXECUTION_REJECTED|QUEUED|REJECTED:EXECUTION_REJECTED|BLOCKED:PERSISTENT_SUSPENSION|BLOCKED:RECOVERY_ACK_REQUIRED|BLOCKED:RECOVERY_ACK_REQUIRED|RECOVERED|QUEUED'),
        case('pending_expiry',[mark(0),buy(),end('EXPIRE',1),mark(60),mark(120),fill(120),buy(120),end('CANCEL',120)],
             'MARKED|QUEUED|BLOCKED:NOT_EXPIRED|MARKED|MARKED|REJECTED:ORDER_EXPIRED|QUEUED|CANCELLED'),
        case('explicit_expiry',[mark(0),buy(),mark(60),mark(120),end('EXPIRE',120)],'MARKED|QUEUED|MARKED|MARKED|EXPIRED:ORDER_EXPIRED'),
        case('exit_freshness',[mark(0),buy(),fill(),sell(61),mark(120),sell(120),fill(120)],
             'MARKED|QUEUED|FILLED|BLOCKED:DATA_NOT_FRESH|MARKED|QUEUED|FILLED'),
        case('recovery_requires_flat',[mark(0),buy(),recover(0),fill(),ev('EMERGENCY',0),recover(0),sell(),fill(),recover(0)],
             'MARKED|QUEUED|BLOCKED:RECOVERY_UNSAFE|FILLED|SUSPENDED|BLOCKED:RECOVERY_UNSAFE|QUEUED|FILLED|RECOVERED'),
        case('zero_tick_exit',[mark(0),buy(),fill(),mark(60,1),sell(60)],'MARKED|QUEUED|FILLED|MARKED|BLOCKED:INVALID_EXIT_PRICE'),
        case('no_trade_recovery',[mark(0),ev('EMERGENCY',0),recover(0),buy()], 'MARKED|SUSPENDED|RECOVERED|BLOCKED:NO_AUTHORIZATION',authorized=False),
    ]


def synthetic_evidence():
    out=[]
    for spec in fixtures():
        eng=RiskEngine(RiskConfig(**spec['config']))
        for i,(template,expected) in enumerate(zip(spec['events'],spec['expected'],strict=True)):
            event=deepcopy(template)
            if event.get('order_id')=='pending':event['order_id']=eng.state['pending']['id']
            if event.get('expected_head')=='head':event['expected_head']=eng.head
            r=eng.apply(event)
            require(r['outcome']+(':'+r['reason'] if r['reason'] else '')==expected,'Synthetic scenario mismatch: '+spec['name']+' event '+str(i+1)+' '+str(r['reason']))
            # Every prefix can be restored with its independently retained anchor.
            if i==len(spec['events'])//2:
                eng=RiskEngine.restore(eng.journal(),trusted_head=eng.head)
        journal=eng.journal();require(RiskEngine.restore(journal,trusted_head=eng.head).state==eng.state,'Restart mismatch')
        out.append({'name':spec['name'],'journal':journal,'final_state':eng.state,'expected':spec['expected']})
    return out


def contract():
    return {'version':VERSION,'parent_exposure_id':EXPOSURE_ID,'reference_git_commit':'c71c36d47ff5bf02cc0abd33ad42ca164cd273d2',
            'disposition':'NO_TRADE','production_authorization':False,'synthetic_strategy':SYNTHETIC_STRATEGY,
            'default_config':asdict(RiskConfig()),'authorized_fixture_config':asdict(RiskConfig(synthetic_authorized=True)),
            'units':{'cash':'1e-16 USDT','price':'1e-8 USDT/BTC','quantity':'1e-8 BTC','rates':'integer ppm','time':'UTC Unix seconds'},
            'valuation':'cash plus hypothetical full sale proceeds at latest valid completed minute mark; adverse rounding and fee ceiling; not intrabar monitoring',
            'entry':'synthetic fixture only; flat, fresh same UTC day mark, reconciled account, no pending or latches, no daily halt; fee-inclusive cap on min(current liquidation equity,initial capital), reserve, quantity and projected loss; repeat at synthetic fill price',
            'exit':'full position only; fresh same-day mark, reconciled account, no conflicting pending order, positive net proceeds; bypass entry-only restrictions',
            'daily':'first valid mark of new UTC date uses preceding valid equity as baseline, resets daily halt only; missing minute latches DATA',
            'suspension':'inclusive daily and high-water drawdown limits; persistent DATA, ACCOUNT, EXECUTION, EMERGENCY, DRAWDOWN latches; no high-water reset; actual fill revalues at last valid mark',
            'execution':'one pending token; explicit cancel/reject/expire or synthetic fill; fill rechecks gate; successful fill resets failure count but not latch; blocked fill resolves as simulated rejection; expiry at or after configured age',
            'recovery':'explicit acknowledgement and current audit head, fresh mark, matching synthetic ledger account, flat, no pending, no daily halt or current loss breach; never enables production authorization',
            'restart':'canonical hash chain replay against caller-supplied trusted latest head; no external durable journal store, signatures or rollback protection without trusted anchor',
            'invalid_input':'malformed or backward-clock event raises without mutation or authorization; caller must stop on exception; invalid well-formed mark blocks and latches DATA',
            'limitations':['Synthetic single-writer state machine only; no broker, live data, actual fill reconciliation, order submission or authenticated operator integration.', 'Caller supplies trusted UTC clock, marks and reconciliation values. Acknowledgement is not authentication.', 'Limits are illustrative engineering parameters, not optimized or approved production settings; gaps can cause losses beyond limits. No partial fills or forced exits.', 'No historical strategy reevaluation, fitting, selection, final test access or new authorization.'],
            'fixture_spec_sha256':p.identity(fixtures())}


def policy():
    return dict(prior.policy())|{'synthetic_safety_only':True,'production_authorization':False,'live_trading':False,'historical_strategy_rules_modified':False}


def authenticate(raw):
    require(p.fingerprint(raw)==EXPOSURE_FP,'Approved exposure bytes changed')
    r=p.verified(raw,'exposure_readiness_id',EXPOSURE_ID)
    require(r['exposure_contract_id']==p.identity(r['exposure_contract'])==EXPOSURE_CONTRACT and r['source_context_id']==p.identity(r['source_context'])==EXPOSURE_CONTEXT,'Exposure identity changed')
    require(r['policy']==prior.policy() and r['exposure_contract']==prior.contract() and r['analysis']['disposition']=='NO_TRADE','Exposure policy changed')
    return r


def context_for(parent,fps):
    require(set(fps)==set(IMPLEMENTATIONS),'Implementation inventory changed')
    return {'exposure_readiness_id':EXPOSURE_ID,'exposure_contract_id':EXPOSURE_CONTRACT,'exposure_source_context_id':EXPOSURE_CONTEXT,'exposure_report_fingerprint':dict(EXPOSURE_FP),'parent_source_context':deepcopy(parent['source_context']),'implementation_fingerprints':deepcopy(fps)}


def snapshot(root):
    parent=authenticate(ar.checked_path(root,prior.REPORT).read_bytes())
    inputs=prior.snapshot(root)
    require(p.canonical(prior.build_report(*inputs))==p.canonical(parent),'Exposure reconstruction mismatch')
    return context_for(parent,{n:p.fingerprint(ar.checked_path(root,n).read_bytes()) for n in IMPLEMENTATIONS}),parent


def build_report(ctx,parent):
    require(ctx==context_for(parent,ctx['implementation_fingerprints']),'Context mismatch')
    c=contract(); cases=synthetic_evidence()
    result={'version':VERSION,'status':'PASSED','source_context':deepcopy(ctx),'source_context_id':p.identity(ctx),'risk_contract':c,'risk_contract_id':p.identity(c),'cases':cases,'inventory':{'cases':len(cases),'events':sum(len(x['journal']['records']) for x in cases)},'policy':policy(),'disposition':'NO_TRADE'}
    result['risk_readiness_id']=p.identity(result)
    return result


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve();target=ar.checked_path(root,REPORT)
    inputs=snapshot(root);expected=build_report(*inputs)
    require(snapshot(root)==inputs,'Sources changed during safety verification')
    if target.exists():
        require(p.canonical(p.parse(target.read_bytes()))==p.canonical(expected),'Existing risk report differs; refusing overwrite')
        return ('VERIFIED' if verify_only else 'REUSED'),expected
    require(not verify_only,'Risk report missing')
    dr.atomic_publish(target,expected)
    return 'CREATED',expected

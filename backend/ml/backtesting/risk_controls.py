"""Synthetic-only, deterministic spot risk gate. No broker/network interfaces.

All money uses integer quote atoms (1e-16 USDT); price and quantity use
1e-8 ticks/atoms. Event timestamps are UTC Unix seconds supplied by a trusted
caller. This is a single-writer research state machine, not a live order manager.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

Q = 10**16
PPM = 10**6
MAX_TIME = 4102444800
MAX_AMOUNT = 10**36
SYNTHETIC_STRATEGY = 'synthetic-fixture'
ACK = 'ACKNOWLEDGE_SYNTHETIC_RECOVERY'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(v, low=0, high=MAX_AMOUNT):
    require(type(v) is int and low <= v <= high, 'Invalid integer units')
    return v


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('utf-8')


def identity(v):
    return sha256(canonical(v)).hexdigest()


@dataclass(frozen=True, slots=True)
class RiskConfig:
    synthetic_authorized: bool = False
    max_allocation_ppm: int = 500000
    reserve_atoms: int = 100 * Q
    max_quantity_atoms: int = 10**8
    daily_loss_ppm: int = 20000
    drawdown_ppm: int = 50000
    max_failures: int = 2
    freshness_seconds: int = 60
    pending_seconds: int = 120
    fee_ppm: int = 1000
    adverse_ppm: int = 250

    def __post_init__(self):
        require(type(self.synthetic_authorized) is bool, 'Authorization must be bool')
        for v in (self.max_allocation_ppm,self.daily_loss_ppm,self.drawdown_ppm):
            integer(v,1,PPM-1)
        integer(self.reserve_atoms); integer(self.max_quantity_atoms,1,10**20)
        integer(self.max_failures,1,100); integer(self.freshness_seconds,1,60)
        integer(self.pending_seconds,1,3600)
        integer(self.fee_ppm,0,100000); integer(self.adverse_ppm,0,100000)


def ceildiv(n,d):
    return -(-n//d)


def buy_cost(price,qty,cfg):
    notional=ceildiv(price*(PPM+cfg.adverse_ppm),PPM)*qty
    return notional+ceildiv(notional*cfg.fee_ppm,PPM)


def sell_value(price,qty,cfg):
    notional=(price*(PPM-cfg.adverse_ppm)//PPM)*qty
    return notional-ceildiv(notional*cfg.fee_ppm,PPM)


SCHEMAS = {
    'MARK': {'close_time','price'}, 'REQUEST': {'side','quantity','strategy'},
    'FILL': {'order_id','price'}, 'REJECT': {'order_id'}, 'CANCEL': {'order_id'},
    'EXPIRE': {'order_id'}, 'EMERGENCY': set(), 'ACCOUNT': {'cash','quantity'},
    'RECOVER': {'ack','expected_head'},
}


class RiskEngine:
    def __init__(self, config=RiskConfig(), *, initial_cash=1000*Q):
        require(type(config) is RiskConfig,'Expected RiskConfig')
        integer(initial_cash,1,10**28)
        self._config=config; self._initial=initial_cash
        self._genesis={'version':'risk-journal-v1','config':asdict(config),'initial_cash':initial_cash}
        self._head=identity(self._genesis); self._records=[]
        self._state={'cash':initial_cash,'quantity':0,'clock':None,'mark_time':None,
                     'price':None,'mark_ok':False,'account_ok':True,'day':None,
                     'day_start':initial_cash,'daily_halt':False,'high_water':initial_cash,
                     'equity':initial_cash,'latches':[],'failures':0,'pending':None}

    @property
    def state(self):return deepcopy(self._state)

    @property
    def head(self):return self._head

    def journal(self):
        return {'genesis':deepcopy(self._genesis),'records':deepcopy(self._records),'head':self._head}

    @classmethod
    def restore(cls,journal,*,trusted_head):
        require(type(journal) is dict and set(journal)=={'genesis','records','head'},'Invalid journal')
        g=journal['genesis']; require(type(g) is dict and set(g)=={'version','config','initial_cash'} and g['version']=='risk-journal-v1','Invalid genesis')
        eng=cls(RiskConfig(**g['config']),initial_cash=g['initial_cash'])
        require(canonical(g)==canonical(eng._genesis) and type(journal['records']) is list,'Invalid journal schema')
        for record in journal['records']:
            require(type(record) is dict and 'event' in record,'Invalid record')
            require(canonical(eng.apply(record['event']))==canonical(record),'Journal replay mismatch')
        require(type(trusted_head) is str and eng.head==journal['head']==trusted_head,'Journal anchor mismatch')
        return eng

    def _validate(self,e):
        require(type(e) is dict and type(e.get('kind')) is str and e['kind'] in SCHEMAS,'Unknown event')
        k=e['kind']; require(set(e)=={'kind','now'}|SCHEMAS[k],'Event schema mismatch')
        now=integer(e['now'],0,MAX_TIME)
        require(self._state['clock'] is None or now>=self._state['clock'],'Clock moved backwards')
        if k=='MARK':integer(e['close_time'],0,MAX_TIME);integer(e['price'],1,10**20)
        if k=='REQUEST':
            require(type(e['side']) is str and e['side'] in ('BUY','SELL','HOLD'),'Invalid side')
            require(type(e['strategy']) is str and 0<len(e['strategy'])<=80,'Invalid strategy')
            integer(e['quantity'],0,10**20)
            require((e['quantity']>0)==(e['side']=='BUY'),'Only BUY takes quantity')
        if k in ('FILL','REJECT','CANCEL','EXPIRE'):
            integer(e['order_id'],1)
            p=self._state['pending'];require(p is not None and e['order_id']==p['id'],'Unknown pending order')
        if k=='FILL':integer(e['price'],1,10**20)
        if k=='ACCOUNT':integer(e['cash']);integer(e['quantity'],0,10**20)
        if k=='RECOVER':require(type(e['ack']) is str and type(e['expected_head']) is str,'Invalid recovery fields')

    def _latch(self,s,reason):
        s['latches']=sorted(set(s['latches'])|{reason})

    def _fresh(self,s,now):
        t=s['mark_time']
        return s['mark_ok'] and t is not None and 0<=now-t<=self._config.freshness_seconds and t//86400==now//86400

    def _valuation(self,s,price):
        return s['cash']+sell_value(price,s['quantity'],self._config)

    def _loss(self,s,equity):
        c=self._config
        return ((s['day_start']-equity)*PPM>=s['day_start']*c.daily_loss_ppm,
                (s['high_water']-equity)*PPM>=s['high_water']*c.drawdown_ppm)

    def _risk(self,s):
        s['equity']=self._valuation(s,s['price'])
        s['high_water']=max(s['high_water'],s['equity'])
        daily,draw=self._loss(s,s['equity'])
        s['daily_halt'] |= daily
        if draw:self._latch(s,'DRAWDOWN')

    def _failure(self,s):
        s['failures']+=1
        if s['failures']>=self._config.max_failures:self._latch(s,'EXECUTION')

    def _gate(self,s,now,side,qty,strategy,price):
        c=self._config
        if not self._fresh(s,now):self._latch(s,'DATA');return 'DATA_NOT_FRESH'
        if not s['account_ok']:return 'ACCOUNT_UNRECONCILED'
        if side=='SELL':
            if not s['quantity']:return 'NO_POSITION'
            if sell_value(price,s['quantity'],c)<=0:return 'INVALID_EXIT_PRICE'
            return 'PERMITTED'
        if not c.synthetic_authorized or strategy!=SYNTHETIC_STRATEGY:return 'NO_AUTHORIZATION'
        if s['latches']:return 'PERSISTENT_SUSPENSION'
        if s['daily_halt']:return 'DAILY_SUSPENSION'
        if s['quantity']:return 'POSITION_ALREADY_OPEN'
        if qty>c.max_quantity_atoms:return 'QUANTITY_LIMIT'
        cost=buy_cost(price,qty,c)
        if cost>s['cash']:return 'INSUFFICIENT_CASH'
        if s['cash']-cost<c.reserve_atoms:return 'CASH_RESERVE'
        if cost*PPM>min(s['equity'],self._initial)*c.max_allocation_ppm:return 'ALLOCATION_LIMIT'
        projected=s['cash']-cost+min(sell_value(price,qty,c),sell_value(s['price'],qty,c))
        if any(self._loss(s,projected)):return 'PROJECTED_LOSS_LIMIT'
        return 'PERMITTED'

    def apply(self,event):
        """Return an audit record. Malformed events raise without mutation or permission."""
        self._validate(event); e=deepcopy(event); s=self.state; k=e['kind'];now=e['now'];s['clock']=now
        outcome=''; reason=None; order_id=None
        if k=='MARK':
            t=e['close_time']; old=s['mark_time']
            if t%60 or t>now or now-t>self._config.freshness_seconds or (old is not None and t<=old):
                s['mark_ok']=False;self._latch(s,'DATA');outcome='BLOCKED';reason='INVALID_MARK'
            else:
                if old is not None and t-old!=60:self._latch(s,'DATA')
                day=t//86400
                if s['day']!=day:
                    s['day_start']=s['equity'];s['day']=day;s['daily_halt']=False
                s['mark_time']=t;s['price']=e['price'];s['mark_ok']=True;self._risk(s);outcome='MARKED'
        elif k=='ACCOUNT':
            s['account_ok']=e['cash']==s['cash'] and e['quantity']==s['quantity']
            if not s['account_ok']:self._latch(s,'ACCOUNT')
            outcome='RECONCILED' if s['account_ok'] else 'BLOCKED';reason=None if s['account_ok'] else 'ACCOUNT_MISMATCH'
        elif k=='EMERGENCY':self._latch(s,'EMERGENCY');outcome='SUSPENDED'
        elif k=='RECOVER':
            if e['ack']!=ACK or e['expected_head']!=self.head:reason='RECOVERY_ACK_REQUIRED'
            elif not self._fresh(s,now) or not s['account_ok'] or s['pending'] or s['quantity']:reason='RECOVERY_UNSAFE'
            elif s['daily_halt'] or any(self._loss(s,s['equity'])):reason='RECOVERY_LOSS_LIMIT'
            else:s['latches']=[];s['failures']=0
            outcome='RECOVERED' if reason is None else 'BLOCKED'
        elif k=='REQUEST':
            if e['side']=='HOLD':outcome='HOLD'
            else:
                if s['pending']:reason='PENDING_ORDER'
                else:reason=self._gate(s,now,e['side'],e['quantity'],e['strategy'],s['price'])
                if reason=='PERMITTED':
                    order_id=len(self._records)+1
                    s['pending']={'id':order_id,'side':e['side'],'quantity':e['quantity'],'strategy':e['strategy'],'created':now}
                    outcome='QUEUED';reason=None
                else:outcome='BLOCKED'
        else:
            pending=s['pending'];order_id=pending['id']; expired=now-pending['created']>=self._config.pending_seconds
            if k=='EXPIRE' and not expired:outcome='BLOCKED';reason='NOT_EXPIRED'
            else:
                s['pending']=None
                if k=='FILL':
                    reason='ORDER_EXPIRED' if expired else self._gate(s,now,pending['side'],pending['quantity'],pending['strategy'],e['price'])
                    if reason=='PERMITTED':
                        if pending['side']=='BUY':s['cash']-=buy_cost(e['price'],pending['quantity'],self._config);s['quantity']=pending['quantity']
                        else:s['cash']+=sell_value(e['price'],s['quantity'],self._config);s['quantity']=0
                        s['failures']=0;self._risk(s);outcome='FILLED';reason=None
                    else:self._failure(s);outcome='REJECTED'
                elif k=='CANCEL':outcome='CANCELLED'
                else:self._failure(s);outcome='EXPIRED' if k=='EXPIRE' else 'REJECTED';reason='ORDER_EXPIRED' if k=='EXPIRE' else 'EXECUTION_REJECTED'
        require(s['cash']>=0 and s['quantity']>=0 and s['equity']>=0,'Invalid internal state')
        record={'sequence':len(self._records)+1,'previous':self._head,'event':e,'outcome':outcome,'reason':reason,'order_id':order_id,'state':s}
        record['record_id']=identity(record)
        self._state=s;self._head=record['record_id'];self._records.append(record)
        return deepcopy(record)

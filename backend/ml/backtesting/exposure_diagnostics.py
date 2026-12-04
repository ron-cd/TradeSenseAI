"""Phase 4.5B: descriptive exposure and time concentration, summary inputs only."""
from datetime import datetime, timezone
from fractions import Fraction as F
from statistics import median

PROFILES=('zero','base','stress','delay')
MONTHS={'2026-04':43200,'2026-05':44640,'2026-06':43185}
BARS=sum(MONTHS.values())
START=datetime(2026,4,1,tzinfo=timezone.utc)
END=datetime(2026,6,30,23,45,tzinfo=timezone.utc)


def require(ok,msg):
    if not ok: raise ValueError(msg)


def timestamp(value):
    t=datetime.fromisoformat(value)
    require(t.tzinfo is not None and t.utcoffset().total_seconds()==0 and t.second==t.microsecond==0 and START<t<=END,'Invalid close witness time')
    return t


def cell(m,e,d):
    n=e['bars']; held=e['bars_in_position']; trades=m['closed_trades']; duration=e['holding_minutes_sum']
    require(type(n) is int and n==BARS and type(held) is int and 0<=held<=n,'Exposure inventory')
    require(type(trades) is int and trades==e['closed_trades']>=0 and type(duration) is int and 0<=duration<=held,'Holding inventory')
    flat=F(m['final_quantity'])==0
    require(flat==d['terminal_flat'] and (not flat or duration==held),'Flat exposure mismatch')
    mean=str(F(duration,trades)) if trades else None
    require(mean==m['mean_holding_minutes']==d['mean_holding_minutes'],'Holding mean mismatch')
    exposure=F(held,n); capital=F(m['initial_cash']); turnover=F(e['turnover_notional'])/capital
    require(capital==1000 and exposure==F(m['exposure'])==F(d['exposure']) and turnover==F(m['turnover'])==F(d['turnover']) and turnover>=0,'Exposure/turnover mismatch')
    w=e['drawdown_witness']; peak,trough=F(w['peak']),F(w['trough']); dd=F(m['max_drawdown'])
    require(peak>=capital and 0<=trough<=peak and dd==(peak-trough)/peak==F(d['max_drawdown']),'Drawdown mismatch')
    if dd:
        a=START if w['peak_time'] is None else timestamp(w['peak_time']); b=timestamp(w['trough_time'])
        require(a<b and (w['peak_time'] is not None or peak==capital),'Witness ordering')
        span=(b-a).days*1440+(b-a).seconds//60
    else:
        require(w['peak_time'] is None and w['trough_time'] is None and peak==trough==capital,'Zero drawdown witness')
        span=None
    require(set(m['months'])==set(MONTHS),'Month inventory')
    prev=capital; changes=[]; months={}; product=F(1)
    for name,count in MONTHS.items():
        row=m['months'][name]; a,b=F(row['start_liquidation_equity']),F(row['end_liquidation_equity'])
        require(row['bars']==count and a==prev and a>0 and b>=0,'Monthly continuity')
        delta=b-a; rate=delta/a; require(rate==F(row['return']),'Monthly return mismatch')
        changes.append(delta); product*=1+rate; prev=b
        months[name]={'bars':count,'start_equity_usdt':str(a),'end_equity_usdt':str(b),'pnl_usdt':str(delta),'return':str(rate)}
    total=sum(changes,F(0)); positive=sum((max(x,F(0)) for x in changes),F(0)); negative=sum((max(-x,F(0)) for x in changes),F(0)); absolute=positive+negative
    require(prev==F(m['final_liquidation_equity']) and total==F(d['liquidation_pnl_usdt']) and total/capital==F(m['net_return'])==F(d['net_return'])==product-1,'Terminal/monthly mismatch')
    for row,delta in zip(months.values(),changes,strict=True):
        row['share_of_positive_month_pnl']=str(max(delta,F(0))/positive) if positive else None
        row['share_of_absolute_month_pnl']=str(abs(delta)/absolute) if absolute else None
        row['share_of_net_pnl']=str(delta/total) if total else None
    return {'bars':n,'holding_bars':held,'flat_bars':n-held,'exposure':str(exposure),'flat_fraction':str(1-exposure),
            'closed_trades':trades,'closed_holding_minutes_sum':duration,'mean_holding_minutes':mean,'terminal_flat':flat,
            'closed_trades_per_1000_bars':str(F(trades*1000,n)),'turnover':str(turnover),
            'max_drawdown':str(dd),'drawdown_witness':{'peak_equity_usdt':str(peak),'trough_equity_usdt':str(trough),'peak_time':w['peak_time'],'trough_time':w['trough_time'],'peak_to_trough_minutes':span},
            'net_return':str(total/capital),'net_pnl_usdt':str(total),'months':months,'positive_months':sum(x>0 for x in changes),
            'negative_months':sum(x<0 for x in changes),'positive_month_pnl_usdt':str(positive),'negative_month_pnl_absolute_usdt':str(negative),
            'largest_positive_month_share':str(max(changes)/positive) if positive else None,
            'largest_absolute_month_share':str(max(map(abs,changes))/absolute) if absolute else None,
            'june_share_of_net_pnl':str(changes[-1]/total) if total else None}


def group(cells):
    keys=('exposure','max_drawdown','turnover','mean_holding_minutes','closed_trades_per_1000_bars','largest_positive_month_share','largest_absolute_month_share','june_share_of_net_pnl')
    out={'count':len(cells),'positive_net':sum(F(c['net_return'])>0 for c in cells),'exposure_below_one_percent':sum(F(c['exposure'])<F(1,100) for c in cells),'drawdown_at_most_ten_percent':sum(F(c['max_drawdown'])<=F(1,10) for c in cells)}
    for key in keys:
        vals=[F(c[key]) for c in cells if c[key] is not None]
        out['median_'+key]=str(median(vals)) if vals else None
    return out


def analyze(diag,comparison,development):
    ds=diag['analysis']; cs=comparison['analysis']; cells=development['cells']
    require(ds['disposition']==cs['frozen_comparison']['disposition']=='NO_TRADE' and cs['eligible_count']==0 and not cs['frozen_comparison']['eligible_ranked'],'Disposition changed')
    require(len(cells)==164 and len(ds['rows'])==len(cs['rows'])==41,'Inventory mismatch')
    index={(c['candidate_id'],c['profile_id']):c['payload'] for c in cells}
    require(len(index)==164,'Duplicate cell')
    rows=[]; seen=set()
    for d,c in zip(ds['rows'],cs['rows'],strict=True):
        name=d['candidate_id']; require(name not in seen and name==c['candidate_id'] and d['family']==c['family'],'Candidate mismatch');seen.add(name)
        require(set(d['profiles'])==set(c['profiles'])==set(PROFILES),'Profile mismatch')
        failures=None if c['eligibility'] is None else [k for k,v in c['eligibility']['gates'].items() if not v]
        require(failures==d['failed_gates'],'Gate mismatch')
        profiles={}
        for pr in PROFILES:
            payload=index[name,pr]; m=c['profiles'][pr]['metrics']; require(m==payload['metrics'],'Comparison metrics mismatch')
            profiles[pr]=cell(m,payload['evidence'],d['profiles'][pr])
        contrasts={a+'_to_'+b:{k:str(F(profiles[b][k])-F(profiles[a][k])) for k in ('exposure','max_drawdown','turnover','net_return')} | {'closed_trades':profiles[b]['closed_trades']-profiles[a]['closed_trades']} for a,b in (('zero','base'),('base','stress'),('base','delay'))}
        rows.append({'candidate_id':name,'family':d['family'],'profiles':profiles,'sensitivity':contrasts,'failed_gates':failures})
    require([r['candidate_id'] for r in rows[:2]]==['cash','passive'] and all(r['failed_gates'] for r in rows[2:]),'Reference/eligibility inventory')
    active=rows[2:]; near=[r['candidate_id'] for r in active if r['failed_gates']==['minimum_trades']]
    require(near==ds['eligibility_intersections']['only_minimum_trades_failed'],'Near miss mismatch')
    return {'rows':rows,'active_by_profile':{p:group([r['profiles'][p] for r in active]) for p in PROFILES},
            'active_by_family':{f:{p:group([r['profiles'][p] for r in active if r['family']==f]) for p in PROFILES} for f in sorted({r['family'] for r in active})},
            'near_miss_ids':near,'disposition':'NO_TRADE'}

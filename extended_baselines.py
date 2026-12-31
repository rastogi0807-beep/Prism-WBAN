"""Independent matched-action extensions; not reimplementations of published methods."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from prism_wban import policies as P, simulation as S
from prism_wban.config import load_config
from prism_wban.traffic import make_trace
from analyze_study import summarize, paired_comparisons
original_choose=P.choose

def choose(views, available, trace, t, policy, cfg, rr_cursor, n, rule, safe_only=False):
    if rule not in ('fuzzy','matching'):
        return original_choose(views,available,trace,t,policy,cfg,rr_cursor,n,rule,safe_only)
    if not views or not available: return None
    # Input membership degrees are bounded by the same features available to PRISM.
    candidates=[]
    for v in views:
        risk=v.terms[0]/cfg['risk_weight']
        pressure=v.terms[1]/cfg['deadline_weight']
        relevance=v.terms[2]/cfg['relevance_weight']
        freshness=v.terms[4]/cfg['freshness_weight']
        for c in available:
            if safe_only and not P._allowed(trace,t,v,c,cfg): continue
            link=trace.predicted[t,v.node,c]
            if rule=='fuzzy':
                # Fuzzy OR of urgent evidence; AND of risk & relevance; channel readiness.
                urgency=max(pressure,min(risk,relevance),min(freshness,relevance))
                utility=0.65*urgency+0.35*link
            else:
                utility=link*(0.45+0.30*pressure+0.15*risk+0.10*freshness)
            if v.verified: utility+=2.0
            candidates.append((v,c,utility))
    if not candidates: return None
    if rule=='fuzzy':
        v,c,_=max(candidates,key=lambda x:(x[2],-x[0].pending.last_tx_slot,-x[0].pending.arrival.packet_id,-x[1]))
        return v,c
    # Collapse to best candidate per body/channel; exact maximum-weight partial assignment.
    bodies=sorted({v.wban for v,c,u in candidates}); bi={b:i for i,b in enumerate(bodies)}; ci={c:i for i,c in enumerate(available)}
    mat=np.full((len(bodies)+len(available),len(available)),-1e9);mat[len(bodies):,:]=0
    best={}
    for v,c,u in candidates:
        i,j=bi[v.wban],ci[c]
        if u>mat[i,j]:
            mat[i,j]=u;best[i,j]=(v,c,u)
    rows,cols=linear_sum_assignment(mat,maximize=True)
    chosen=[best[i,j] for i,j in zip(rows,cols) if (i,j) in best]
    if not chosen:return None
    v,c,_=max(chosen,key=lambda x:(x[2],-x[0].pending.last_tx_slot,-x[0].pending.arrival.packet_id,-x[1]))
    return v,c

def one(args):
    density,seed=args; cfg=load_config(); P.choose=choose; S.choose=choose
    trace=make_trace(cfg,density,seed)
    main,_,_=P.policies(cfg)
    rows=[]; classes=[]
    for name in ('fuzzy','matching'):
        baseline=replace(main,name='shielded_'+name,rule=name,recategorize=False,hierarchy=False,fairness_weight=0)
        result=S.simulate(cfg,trace,baseline)
        meta=dict(scenario='nominal',density=density,seed=seed,experiment='extension',policy=baseline.name,factor='',value='')
        rows.append(dict(**meta,**result.summary)); classes.extend(dict(**meta,**c) for c in result.by_class)
    return rows,classes

if __name__=='__main__':
    cfg=load_config(); base=Path(__file__).parent; out=base/'extension';out.mkdir(exist_ok=True)
    tasks=[(d,s) for d in cfg['densities'] for s in range(cfg['seeds']['first'],cfg['seeds']['first']+cfg['seeds']['count'])]
    rows=[];classes=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,(r,c) in enumerate(pool.map(one,tasks)):
            rows.extend(r);classes.extend(c)
            if (i+1)%30==0:print(i+1,'/',len(tasks),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'extension_seed_metrics.csv',index=False);pd.DataFrame(classes).to_csv(out/'extension_class_metrics.csv',index=False)
    ref=pd.read_csv(base/'data/seed_metrics.csv').query("experiment=='primary' and policy=='prism'").copy();ref['experiment']='extension'
    x=pd.concat([ref,df],ignore_index=True)
    summary=summarize(x,np.random.default_rng(123456),2000);summary.to_csv(out/'extension_summary.csv',index=False)
    pair=paired_comparisons(x,np.random.default_rng(234567),2000);pair.to_csv(out/'extension_paired.csv',index=False)

"""Seven-policy comparisons at 24 WBANs, fresh paired stress and nominal traces."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from prism_wban import policies as P,simulation as S
from prism_wban.config import load_config
from prism_wban.traffic import make_trace,trace_digest
from prism_wban.aro_simulation import simulate
from prism_wban.aro import AROConfig
import extended_baselines as E
R=Path('results')
from dataclasses import replace
SEL=AROConfig(**json.loads((R/'fc_selection.json').read_text())['configuration'])
SC=['nominal','emergency_burst','radio_shift','telemetry_outage']
def stress(task):
 sc,seed=task;d=24;cfg=load_config();P.choose=E.choose;S.choose=E.choose
 tr=make_trace(cfg,d,seed,sc);main,base,_=P.policies(cfg);a=replace(main,name='aro',rule='aro',hierarchy=False)
 specs=[(pol.name,pol,None) for pol in base]+[
 ('shielded_fuzzy',replace(main,name='shielded_fuzzy',rule='fuzzy',recategorize=False,hierarchy=False,fairness_weight=0),None),
 ('shielded_matching',replace(main,name='shielded_matching',rule='matching',recategorize=False,hierarchy=False,fairness_weight=0),None),('fcdr',a,SEL)]
 rr=[];cc=[]
 for name,pol,par in specs:
  res=simulate(cfg,tr,pol,keep_packets=True,aro_params=par) if par is not None else S.simulate(cfg,tr,pol,keep_packets=True)
  meta=dict(density=d,scenario=sc,seed=seed,policy=name)
  alarms=[p for p in res.packets if p.arrival.traffic_class==1]
  lat=np.array([(p.terminal_slot-p.arrival.slot)*cfg['network']['slot_ms'] if p.status=='delivered' else p.arrival.deadline_ms for p in alarms])
  res.summary.update(c1_p95_ms=res.by_class[0]['p95_delay_ms_delivered'],c1_penalized_delay_ms=float(lat.mean()) if len(lat) else np.nan,c1_within20=float(np.mean(lat<=20)) if len(lat) else np.nan)
  rr.append(dict(**meta,**res.summary));cc.extend(dict(**meta,**c) for c in res.by_class)
 return rr,cc,dict(density=d,scenario=sc,seed=seed,trace_sha256=trace_digest(tr))
if __name__=='__main__':
 tasks=[(sc,seed) for sc in SC for seed in range(48000,48020)];rr=[];cc=[];tt=[]
 with ProcessPoolExecutor(max_workers=8) as ex:
  for i,(r,c,t) in enumerate(ex.map(stress,tasks)):
   rr+=r;cc+=c;tt.append(t)
   if (i+1)%10==0:print(i+1,'/',len(tasks),flush=True)
 f=pd.DataFrame(rr);assert len(f)==560;assert f.groupby(['scenario','seed']).policy.nunique().eq(7).all();assert f.groupby(['scenario','seed']).generated.nunique().eq(1).all();assert f.groupby(['scenario','seed']).c1_generated.nunique().eq(1).all();assert (f.generated-f.delivered==f.missed_total).all();assert (f.c1_generated-f.c1_delivered==f.c1_missed).all()
 f.to_csv(R/'seven_stress_seed_metrics.csv',index=False);pd.DataFrame(cc).to_csv(R/'seven_stress_class_metrics.csv',index=False);pd.DataFrame(tt).to_csv(R/'seven_stress_trace_manifest.csv',index=False)

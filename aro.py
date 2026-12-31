"""ARO-PRISM-WBAN: causal reliability-aware, risk-constrained slot matching.

Only present estimates and queue state enter the decision. The quadrature map
is specific to the synthetic radio law. It is NOT a calibrated clinical model.
"""
from dataclasses import dataclass,asdict,replace
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import roots_laguerre,expit,logit

@dataclass(frozen=True)
class AROConfig:
    c1_target:float=.78
    routine_target:float=.52
    debt_weight:float=.12
    risk_weight:float=.10
    energy_weight:float=.05
    delay_weight:float=.24
    adaptive_reserve:bool=True
    reliability_deferral:bool=True
    dynamic_debt:bool=True
    uncertainty_aware:bool=True
    exact_matching:bool=True
    # Disabled by default for exact original ARO behaviour.
    delay_guard_slots:int=0
    early_c1_floor:float=.40
    delay_debt_gain:float=0.
    retry_relaxation:float=.08
    # FCDR is opt-in; all previous policies retain exactly their original paths.
    fc_enabled:bool=False
    fc_first:float=.48
    fc_retry:float=.65
    fc_guard:int=2
    fc_decay:float=.035
    fc_floor:float=.35
    fc_fair_gain:float=1.4
    fc_fair_ratio:float=.85
    fc_fair_floor:float=.32
    fc_quota:int=1
    def __post_init__(self):
        assert 0<=self.c1_target<=1 and 0<=self.routine_target<=1
        assert min(self.debt_weight,self.risk_weight,self.energy_weight,self.delay_weight)>=0

@dataclass
class Decision:
    actions:list
    reserve:int
    eligible_ready_c1:int
    forced_c1:int
    deferred_c1:int
    deferred_routine:int
    objective:float
    radio_relaxations:int

def reliability_table(cfg):
    # qhat = sigmoid((S-knee-2.5)/s); integrate model q over F~Exp(1).
    x,w=roots_laguerre(64)
    grid=np.linspace(1e-7,1-1e-7,8193)
    z=logit(grid)[:,None]+(2.5+10*np.log10(x)[None,:])/cfg['radio']['decode_slope_db']
    return grid,expit(z)@w

def _assignment(matrix, emergency, reserve, greedy=False):
    """matrix[0]: routine; matrix[1]: verified. NaN means forbidden.
    Exact enumeration of channel type masks, one rectangular assignment per mask.
    Positive weight finite edges; dummy rows permit routine idling.
    Retain best across patterns with >= reserve verified assignments.
    """
    _,B,C=matrix.shape
    if C==0:return [],0.0
    if greedy:
        masked=matrix.copy()
        chosen=[];obj=0.;banned=set();used=set()
        for step in range(C):
            options=[]
            for k in range(2):
                if step<reserve and k==0:continue
                for b in range(B):
                    if b in banned:continue
                    for c in range(C):
                        if c not in used and np.isfinite(masked[k,b,c]):
                            options.append((masked[k,b,c],k,b,c))
            if not options:break
            weight,k,b,c=max(options,key=lambda a:(a[0],-a[2],-a[3],a[1]))
            chosen.append((k,b,c));obj+=weight;banned.add(b);used.add(c)
        # A greedy path can strand a required C1 assignment; restore feasibility.
        if sum(k==1 for k,b,c in chosen)>=reserve:return chosen,obj
    best=[];bestval=-np.inf
    # Only available types are considered; at most 8 patterns for 3 channels.
    allow_emergency=np.isfinite(matrix[1]).any(axis=0)
    for mask in product(*[(0,1) if allow_emergency[c] else (0,) for c in range(C)]):
        if sum(mask)<reserve:continue
        m=np.full((B+C,C),-1e9)
        for c,k in enumerate(mask):
            m[:B,c]=np.nan_to_num(matrix[k,:,c],nan=-1e9)
            if k==0:m[B:,c]=0.
        rows,cols=linear_sum_assignment(m,maximize=True)
        v=float(m[rows,cols].sum())
        if np.any(m[rows,cols]<-1e8):continue
        if v>bestval+1e-10:
            best=[(mask[c],int(b),int(c)) for b,c in zip(rows,cols) if b<B]
            bestval=v
    if not np.isfinite(bestval):return [],-np.inf
    return best,bestval

def _fair_assignment(matrix,reserve,quota):
    # Layer 0: ordinary, 1: C1, 2: underserved routine. An exact
    # type-mask enumeration, emergency reservation takes precedence.
    _,B,C=matrix.shape
    avail=[tuple(k for k in range(3) if np.isfinite(matrix[k,:,c]).any() or k==0) for c in range(C)]
    for required in range(quota,-1,-1):
        best=[];bestval=-np.inf
        for mask in product(*avail):
            if mask.count(1)<reserve or mask.count(2)<required:continue
            m=np.full((B+C,C),-1e9)
            for c,k in enumerate(mask):
                m[:B,c]=np.nan_to_num(matrix[k,:,c],nan=-1e9)
                if k==0:m[B:,c]=0.
            ri,ci=linear_sum_assignment(m,maximize=True)
            if np.any(m[ri,ci]<-1e8):continue
            val=float(m[ri,ci].sum())
            if val>bestval+1e-10:
                best=[(mask[c],int(b),int(c)) for b,c in zip(ri,ci) if b<B];bestval=val
        if np.isfinite(bestval):return best,bestval,required
    raise RuntimeError("Emergency reservation infeasible")

def plan(views,trace,t,cfg,params,table,remaining_energy,energy_cost,fallback,channels,service_history=None):
    """Joint decision for an entire slot; returns unique body/channel assignments."""
    if not views:return Decision([],0,0,0,0,0,0.,0)
    P=cfg['prototype']; C=channels; B=trace.density
    m=np.full((3 if params.fc_enabled else 2,B,C),np.nan); owner={}
    rates={}; reference=1.
    if params.fc_enabled and service_history is not None:
        eligible,served=service_history
        # One successful-service prior avoids labeling a new head starved.
        rates={node:(served[node]+1)/(n+1) for node,n in eligible.items()}
        if rates:reference=float(np.mean(list(rates.values())))
    pmap=np.interp(trace.predicted[t,[v.node for v in views],:],*table)
    load=min(1.,len({v.wban for v in views})/max(1,3*C))
    # Only measured/estimated present state is read; no access to trace.success here.
    # Criticality reserves sufficient remaining attempt slots, plus one contention guard.
    crit_b=set();ready_b=set();demand={};deferred1=deferred0=0
    for i,v in enumerate(views):
        a=v.pending.arrival; k=int(v.verified)
        slots=max(1,v.pending.last_tx_slot-t+1)
        tries=cfg['classes']['retransmissions'][a.traffic_class-1]+1-v.pending.attempts
        urgent=slots<=tries+1
        age=min(1.,(t+1-a.slot)*cfg['network']['slot_ms']/a.deadline_ms)
        pressure=min(1.,tries/slots)
        u=float(trace.uncertainty[t,v.wban]) if params.uncertainty_aware else 0.
        risk=(1-u)*float(trace.risk[t,v.wban])+u*.125
        if fallback:risk=0.
        relevance=v.terms[2]/P['relevance_weight']
        freshness=v.terms[4]/P['freshness_weight']
        debt=v.terms[5]/P['fairness_weight'] if P['fairness_weight'] else 0.
        q=v.terms[3]/P['queue_weight']
        clas=(5-v.pending.current_class)/4
        energy=energy_cost[v.node]/max(1e-9,energy_cost.max())
        reserve_penalty=energy*(1+.5*(1-remaining_energy[v.node]/cfg['radio']['initial_energy_mj']))
        # Dynamic fairness gain increases with competing bodies; when disabled use
        # exactly the same fixed gain and the legacy target-share recurrence.
        fair_gain=params.debt_weight*(.55+1.45*load) if params.dynamic_debt else params.debt_weight
        # Model-risk target for retry budget; this is a heuristic independence
        # reference, not a guarantee under correlated fading.
        ref=cfg['classes']['reference_on_time_c1_fraction']
        retry_req=1-(1-ref)**(1/max(1,tries))
        nominal_req=1-(1-ref)**(1/3)
        target=(params.c1_target+.25*(retry_req-nominal_req)-.16*age if k else
                params.routine_target-.18*load-.18*age-(.10*debt if params.dynamic_debt else 0.))
        target=max(.05,target)
        # A soft completion-age budget (including the current slot) opens all
        # C1 links at the guard. It cannot guarantee service under contention.
        fast_guard=k and params.delay_guard_slots>0
        if fast_guard:
            elapsed=t+1-a.slot
            fast_urgent=elapsed>=params.delay_guard_slots
            urgent=urgent or fast_urgent
            # Shrink the acceptance floor continuously with elapsed age and
            # previous unsuccessful transmissions, anticipating retry latency.
            remaining_fraction=max(0.,1-(elapsed-1)/params.delay_guard_slots)
            target=min(target,max(.05,params.early_c1_floor*remaining_fraction
                                  -params.retry_relaxation*v.pending.attempts))
        if not k and params.delay_guard_slots>0:
            fair_gain*=1+params.delay_debt_gain*max(age,debt)
        protected=False
        if params.fc_enabled:
            elapsed=t+1-a.slot
            if k:
                # Avoid exhausting retries on poor links. Earlier first attempt,
                # a more conservative retry floor; age relaxes both.
                base=params.fc_first if v.pending.attempts==0 else params.fc_retry
                target=max(params.fc_floor,base-params.fc_decay*max(0,elapsed-params.fc_guard))
                # Soft priority guard, distinct from deadline guard: it does
                # not bypass admission, unlike DC-ARO's unconditional guard.
                # When telemetry fallback is active, retain conservative retry
                # admission, but no future outcome is inspected.
                if fallback and v.pending.attempts:target=min(.9,target+.04)
            else:
                rate=rates.get(v.node,1.)
                deficit=max(0.,params.fc_fair_ratio*reference-rate)
                protected=deficit>1e-9
                # Relative service-deficit multiplier and fairness admission
                # slack only for underserved routine nodes.
                if protected:
                    target=min(target,params.fc_fair_floor)
        if k and urgent:crit_b.add(v.wban)
        ok=0
        for c in range(C):
            p=float(pmap[i,c])
            if params.reliability_deferral and not urgent and p<target:continue
            # The original radio limits define an interpretable soft violation.
            # Deadline-critical work is allowed to relax the limits; other
            # accepted links incur a penalty, never a fabricated guarantee.
            unsafe=trace.predicted[t,v.node,c]<P['min_predicted_delivery'] or trace.interference[t,v.wban,c]>P['max_interference_index']
            cost=params.energy_weight*reserve_penalty
            if k:
                # Last-attempt reliability and imminent-deadline loss are emphasized.
                util=.85+p*(1.25+params.delay_weight*(age+pressure)+.12/tries)+.24*age-cost
                if urgent:util+=12.0 # dominates any ordinary three-channel reward
                if params.fc_enabled:
                    util+=.30*min(4.,elapsed/max(1,params.fc_guard))
                if fast_guard:
                    # Age-sensitive urgency above routine reward; preserve
                    # reliability as the channel selector for a given packet.
                    util+=.35*min(3.,(t+1-a.slot)/params.delay_guard_slots)
            else:
                util=p*(1+params.delay_weight*age+params.risk_weight*risk*relevance+.08*freshness+.07*q+.045*clas)+fair_gain*debt-cost
                if params.fc_enabled:
                    util+=params.fc_fair_gain*max(0.,1-rate)+params.fc_fair_gain*deficit
                if urgent:util+=.45
            util-=.055*int(unsafe)
            util=max(.0001,util)
            if not np.isfinite(m[k,v.wban,c]) or util>m[k,v.wban,c]+1e-12:
                m[k,v.wban,c]=util;owner[k,v.wban,c]=(v,c,p,unsafe,urgent)
            if params.fc_enabled and not k and protected:
                if not np.isfinite(m[2,v.wban,c]) or util>m[2,v.wban,c]+1e-12:
                    m[2,v.wban,c]=util;owner[2,v.wban,c]=(v,c,p,unsafe,urgent)
            ok+=1
        if not ok:
            if k:deferred1+=1
            else:deferred0+=1
        elif k:
            ready_b.add(v.wban)
            # Causal attempt-load proxy. Sum one demand per body.
            demand[v.wban]=max(demand.get(v.wban,0),min(1.,tries/(slots*max(.35,float(pmap[i].max())))))
    # Exact maximum feasible number of ready C1 bodies under channel eligibility.
    # No readiness/deferral for urgent C1, so urgent coverage is feasible first.
    e=np.isfinite(m[1]); max_ready=0
    if e.any():
        a=np.vstack([np.where(e,1.,-1e9),np.zeros((C,C))])
        ri,ci=linear_sum_assignment(a,maximize=True);max_ready=int(sum(a[ri,ci]>.5))
    requested=max(len(crit_b),int(np.ceil(sum(demand.values()))),int(bool(ready_b))) if params.adaptive_reserve else max(int(bool(ready_b)),len(crit_b))
    reserve=min(C,max_ready,requested)
    if params.fc_enabled:
        chosen,objective,_=_fair_assignment(m,reserve,min(params.fc_quota,C-reserve))
    else:
        chosen,objective=_assignment(m,e,reserve,greedy=not params.exact_matching)
    if not np.isfinite(objective):raise RuntimeError('Feasible reserve could not be satisfied')
    acts=[owner[k,b,c] for k,b,c in chosen]
    assert len({a[0].wban for a in acts})==len(acts)==len({a[1] for a in acts})
    assert sum(a[0].verified for a in acts)>=reserve
    # This is the joint planned order, not sequential replanning.
    acts.sort(key=lambda x:(not x[0].verified, not x[4], x[0].pending.last_tx_slot,x[1]))
    return Decision(acts,reserve,len(ready_b),len(crit_b),deferred1,deferred0,objective,sum(a[3] for a in acts))

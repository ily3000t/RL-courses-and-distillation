"""Measure the oracle ceiling and scene-held-out observability before fitting any actor."""
from collections import Counter
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .gap_choice import GATE, OPTIONS, SEEDS


def report(rows):
    ids=sorted({r["scene"] for r in rows})
    if len(rows)!=len(ids)*len(SEEDS) or len({(r["scene"],r["pilot"]) for r in rows})!=len(rows):
        raise ValueError("Incomplete pilot/scene pairing.")
    ys=np.array([[int(v=="success") for v in r["outcomes"]] for r in rows])
    xs=np.array([r.get("observation",[0.]*11) for r in rows])
    eligible=np.array([r["eligible"] for r in rows])
    scenes=np.array([r["scene"] for r in rows])
    pilots=np.array([r["pilot"] for r in rows])
    foldids=np.array_split(np.random.default_rng(104753).permutation(ids),5)
    pred=np.zeros(len(rows),int)
    fixed=pred.copy()
    # When the rear is closing quickly within 22.5 m, wait; otherwise take the current gap.
    rule=np.where(eligible,np.where((xs[:,8]<.15)&(xs[:,9]>0),2,1),0)
    for fold in foldids:
        held=np.isin(scenes,fold)
        train=~held & eligible
        fixed[held]=ys[~held].mean(0).argmax()
        if train.any() and (held & eligible).any():
            scores=np.column_stack([DecisionTreeRegressor(max_depth=2,min_samples_leaf=10,random_state=17)
                         .fit(xs[train],ys[train,opt]).predict(xs[held&eligible]) for opt in range(3)])
            pred[held&eligible]=scores.argmax(1)
    indices=np.arange(len(rows))
    learned=ys[indices,pred]
    baseline=ys[indices,fixed]
    heuristic=ys[indices,rule]
    optimistic=int(ys.max(1).sum())
    constant=ys.sum(0)
    advantage=100*(optimistic-constant.max())/len(rows)
    deltas=[100*float((learned-arm).mean()) for arm in (baseline,heuristic)]
    primary=baseline if baseline.sum()>=heuristic.sum() else heuristic
    changes=[int((learned-primary)[pilots==s].sum()) for s in SEEDS]
    exclusive={name:len(set(scenes[(ys[:,i]==1)&(ys.sum(1)==1)])) for i,name in enumerate(OPTIONS)}
    fidelity={}
    for i,name in enumerate(OPTIONS[1:],1):
        successful=[r for r in rows if r["eligible"] and r["outcomes"][i]=="success"]
        fidelity[name]={"merged":len(successful),"intended":sum(r["actual_gap"][i]==name for r in successful)}
    learned_collision=sum(r["outcomes"][p]=="collision" for r,p in zip(rows,pred))
    pilot_collision=sum(r["outcomes"][0]=="collision" for r in rows)
    checks={"oracle":advantage>=GATE["minimum_oracle_pp"],
            "both_gap_choices_have_exclusive_support":min(exclusive["current"],exclusive["next"])>=GATE["minimum_exclusive_scenes_per_gap"],
            "first_divergence_observable":min(deltas)>=GATE["minimum_oof_over_both_pp"],
            "replicated":sum(v>0 for v in changes)>=GATE["minimum_net_positive_pilots"],
            "intended_gaps":all(v["merged"]>0 and v["intended"]/v["merged"]>=GATE["minimum_intended_gap_fraction"] for v in fidelity.values()),
            "collision_guard":learned_collision<=pilot_collision}
    return {"n":len(rows),"eligible":int(eligible.sum()),"scenes":len(ids),"oracle":optimistic,
            "fixed_success":dict(zip(OPTIONS,constant.tolist())),"oracle_minus_best_fixed_pp":advantage,
            "outcomes":{name:dict(Counter(r["outcomes"][i] for r in rows)) for i,name in enumerate(OPTIONS)},
            "candidate_exclusive_scenes":exclusive,"gap_fidelity":fidelity,
            "oof":{"learned":int(learned.sum()),"train_fold_constant":int(baseline.sum()),"rule":int(heuristic.sum()),
                   "gain_over_constant_rule_pp":deltas,"per_pilot_net":changes,"collisions":learned_collision,
                   "folds":[v.tolist() for v in foldids]},
            "checks":{k:bool(v) for k,v in checks.items()},"train_actor":all(checks.values()),
            "simulator_decisions":sum(r["decisions"] for r in rows)}

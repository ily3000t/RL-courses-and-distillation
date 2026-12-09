"""Can deployable observations distinguish helpful one-step teacher acceleration?"""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .environment import OBSERVATION_FIELDS
from .records import manifest, new_output, read_json, run_with_status, write_json
from .warm_start import file_hash


SEEDS=(42,43,44,45,46)
FOLD_SEED=104763
GATE={"primary":"exceed the best fixed action source and fold-trained constant on held-out scenes",
      "support":"rescues in >=3 scenes and >=3 pilots",
      "replication":"positive learner minus best fixed in >=3 pilots",
      "safety":"no added collisions versus best fixed",
      "estimator":"depth-2 regression tree on paired success difference; minimum 12 rows/leaf"}


def checked(path,digest):
    if file_hash(path)!=digest:
        raise ValueError(f"Archived file changed: {path}")
    return read_json(path)


def join_inputs(dose,duration):
    for folder in (dose,duration):
        if read_json(folder/"status.json")["state"]!="completed":
            raise ValueError(f"Incomplete archive: {folder}")
    summary=read_json(duration/"report.json")
    config=checked(duration/"manifest.json",summary["manifest_sha256"])["config"]
    archive=checked(dose/"protocol.json",config["source_protocol_sha256"])["config"]
    episodes=checked(duration/"episodes.json",summary["episodes_sha256"])
    anchors=checked(dose/"anchors.json",config["anchors_sha256"])
    keys=lambda r:(r["pilot"],r["scene_id"],r["scene_seed"])
    a={keys(r):r for r in anchors}
    expected={(s,r["scene_id"],r["seed"]) for s in SEEDS for r in archive["catalog"]["train"] if r["difficulty"]=="hard"}
    if (len(a)!=len(anchors) or len(episodes)!=len(expected) or set(a)!=expected or
            {keys(r) for r in episodes}!=expected):
        raise ValueError("Incomplete or duplicate archived anchors.")
    combined=[]
    for e in episodes:
        r=a[keys(e)]
        if (r["decision"]!=e["anchor_decision"] or r["outcomes"]["zero"]!=e["zero"] or
                r["outcomes"]["full"]!=e["four"]["full"] or len(r["observation"])!=len(OBSERVATION_FIELDS)):
            raise ValueError("Source state or outcome mismatch.")
        combined.append({"pilot":r["pilot"],"scene":r["scene_id"],"scene_seed":r["scene_seed"],
                         "observation":r["observation"],"student_action":r["pilot_action"],
                         "teacher_acceleration":r["teacher_action"][0],
                         "unchanged":e["zero"],"corrected":e["one"]["full"]})
    return combined, {"duration_report_sha256":file_hash(duration/"report.json"),
                      "observations_sha256":config["anchors_sha256"],"episodes_sha256":summary["episodes_sha256"],
                      "archived_incremental_one_step_cost":summary["cost"]}


def evaluate(rows):
    xs=np.array([r["observation"] for r in rows])
    scenes=np.array([r["scene"] for r in rows])
    seeds=np.array([r["pilot"] for r in rows])
    labels=np.array([[r["unchanged"],r["corrected"]] for r in rows])
    success=(labels=="success").astype(int)
    delta=success[:,1]-success[:,0]
    idx=np.arange(len(rows))
    selected=np.zeros(len(rows),int)
    constant=selected.copy()
    folds=[]
    for i,hold in enumerate(np.array_split(np.random.default_rng(FOLD_SEED).permutation(sorted(set(scenes))),5)):
        test=np.isin(scenes,hold)
        train=~test
        default=int(success[train].mean(0).argmax())
        tree=DecisionTreeRegressor(max_depth=2,min_samples_leaf=12,random_state=17).fit(xs[train],delta[train])
        scores=tree.predict(xs[test])
        selected[test]=np.where(scores==0,default,scores>0)
        constant[test]=default
        folds.append({"scenes":hold.tolist(),"train_rows":int(train.sum()),"test_rows":int(test.sum()),"default":default})
    fixed=int(success.sum(0).argmax())
    picked=success[idx,selected]
    net=picked-success[:,fixed]
    choices=labels[idx,selected]
    rescue=delta>0
    checks={"support":min(len(set(scenes[rescue])),len(set(seeds[rescue])))>=3,
            "improves_fixed":picked.sum()>success[:,fixed].sum() and picked.sum()>success[idx,constant].sum(),
            "positive_three_pilots":sum(net[seeds==s].sum()>0 for s in SEEDS)>=3,
            "no_more_collisions":sum(choices=="collision")<=sum(labels[:,fixed]=="collision")}
    bounds=success.max(1)
    report={"n":len(rows),"student_success":int(success[:,0].sum()),"teacher_step_success":int(success[:,1].sum()),
            "rescued":int(rescue.sum()),"harmed":int((delta<0).sum()),
            "rescued_scenes":len(set(scenes[rescue])),"harmed_scenes":len(set(scenes[delta<0])),
            "oracle_success":int(bounds.sum()),"oracle_over_best_fixed_pp":100*float((bounds-success[:,fixed]).mean()),
            "scene_held_out_success":int(picked.sum()),"fold_constant_success":int(success[idx,constant].sum()),
            "outcomes":dict(Counter(choices.tolist())),"teacher_choices":int(selected.sum()),
            "net_per_pilot":{s:int(net[seeds==s].sum()) for s in SEEDS},
            "checks":{k:bool(v) for k,v in checks.items()},"train_distillation":all(checks.values()),"folds":folds}
    predictions=[{**r,"choose_teacher":bool(selected[i]),"fold_control":int(constant[i])} for i,r in enumerate(rows)]
    return report,predictions


def run(args):
    rows,source=join_inputs(args.dose,args.duration)
    root=new_output(args.output)
    cfg={**source,"dose":str(args.dose.resolve()),"duration":str(args.duration.resolve()),
         "gate":GATE,"fold_seed":FOLD_SEED,"new_sumo_decisions":0,"new_teacher_queries":0}
    protocol = manifest(cfg, list(SEEDS), "cpu", False)
    protocol["versions"]["scikit-learn"] = version("scikit-learn")
    write_json(root / "protocol.json", protocol)
    def execute():
        report,predictions=evaluate(rows)
        write_json(root/"predictions.json",predictions)
        write_json(root/"report.json",{**report,"protocol_sha256":file_hash(root/"protocol.json"),
                   "predictions_sha256":file_hash(root/"predictions.json")})
    run_with_status(root,execute)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dose",type=Path,required=True)
    p.add_argument("--duration",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())

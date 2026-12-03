"""Expand the phase-current catalogue using all three terminal constraints."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(archive):
    global ctx
    previous=archive/"phase_current"
    sys.path.insert(0,str(previous))
    import run_phase_pair as pair

    protocol=json.loads((HERE/"protocol.json").read_bytes())
    source=previous/"replay/holdout/result.json"
    lock=previous/"replay/budget-lock.json"
    assert digest(source)==protocol["baseline_result_sha256"]
    assert digest(lock)==protocol["budget_lock_sha256"]
    pair.initialise(archive,"holdout",previous/"replay/development/result.json",lock)
    spec,locked,_,profile,phases,model,duration,b,replay,_=pair.context
    original=json.loads(source.read_bytes())
    assert b.array_digest(profile)==original["profile_sha256"]
    assert locked["budget"]==original["budget"]
    weights=duration.WEIGHTS
    ctx=protocol,spec,original,pair,profile,phases,model,duration,b,replay,weights


def generate(point):
    _,_,_,pair,profile,phases,model,duration,_,replay,base=ctx
    if len(point)==2:
        duration.WEIGHTS=base+((0.,point[0],0.),(0.,point[1],0.))
        name=(0,6,7)
    else:
        duration.WEIGHTS=base
        name=tuple(point)
    plan=duration.timed_candidate((name,profile,phases,model))
    if isinstance(plan,dict):
        return plan,None
    return plan,replay.currents(plan.actions)


def key(row):
    return row["whole_RMS_A"],row["peak_C"],row["label"]


def run(archive,output,workers):
    setup(archive)
    protocol,spec,old,pair,profile,phases,model,duration,b,_,weights=ctx
    ref=old["selected"]["thermal"]
    budget=old["budget"]
    rel=spec["service_rel"]
    relative_limit=(1+rel)*ref["traction_RMS_A"]
    strict_limit=min(spec["rms_cap_A"],relative_limit)
    rms_limit=min(spec["rms_cap_A"],relative_limit+spec["rms_offset_A"])
    work=ref["traction_work_J"]
    work_band=rel*abs(work)

    def eligible(row):
        return row["completed"] and row["rest_max_A"]<=spec["rest_abs_phase_limit_A"] and row["traction_work_J"]>0

    def work_error(row):
        return abs(row["traction_work_J"]-work)

    def violation(row,cap):
        return [max(0.,(row["traction_RMS_A"]-cap)/(cap-ref["traction_RMS_A"])),
                max(0.,work_error(row)/work_band-1),max(0.,row["RF_max"]/budget-1)]

    def matches(row,cap):
        return eligible(row) and row["traction_RMS_A"]<=cap and work_error(row)<=work_band

    def encode(point,plan,rest,stage):
        label="B-"+"-".join(f"{v:.6f}" for v in point)
        if isinstance(plan,dict):
            return dict(plan,label=label,balance=list(point),stage=stage,completed=False)
        w=float(plan.service[0,2])
        return dict(label=label,balance=list(point),stage=stage,completed=True,rest_max_A=rest,
                    action_sha256=b.array_digest(plan.actions),peak_C=float(plan.limits[0]),
                    traction_RMS_A=pair.phase_rms(plan),whole_RMS_A=float(np.sqrt(plan.mse)),
                    traction_work_J=w,traction_work_pct=100*(w-work)/abs(work),RF_max=plan.worst_damage,
                    RF_devices=plan.damage.tolist(),terminal=plan.terminal,within_budget=plan.feasible(budget))

    original=[]
    for row in old["catalogue"]:
        policy=row["policy"]
        row=dict(row,label="L-"+"-".join(str(i) for i in policy),stage="original")
        if all(weights[i][0]==0 for i in policy):
            row["balance"]=[weights[i][1] for i in policy[1:]]
        original.append(row)

    library=list(original)
    known={tuple(row["balance"]) for row in original if "balance" in row}
    saved={}
    history=[]
    stages=[("grid",list(product(protocol["grid_balance"],repeat=2)))]
    with ProcessPoolExecutor(workers,initializer=setup,initargs=(archive,)) as pool:
        for index in range(len(protocol["refinement_radii"])+1):
            if index:
                radius=protocol["refinement_radii"][index-1]
                seed_pool=[r for r in library if eligible(r) and "balance" in r]
                tighten=any(matches(row,rms_limit) and row["RF_max"]<=budget for row in library)
                cap=strict_limit if tighten else rms_limit

                def score(row):
                    v=violation(row,cap)
                    return max(v),sum(v),*key(row)

                good_rf=[r for r in seed_pool if r["RF_max"]<=budget and work_error(r)<=work_band]
                good_service=[r for r in seed_pool if matches(r,cap)]
                # Bracket the joint boundary with one seed from each side, then use the nearest unrepresented seed.
                seeds=[]
                groups=(sorted(good_rf,key=score),sorted(good_service,key=lambda r:(r["RF_max"],*score(r))),sorted(seed_pool,key=score))
                for group in groups:
                    new=next((r for r in group if tuple(r["balance"]) not in seeds),None)
                    if new is not None:
                        seeds.append(tuple(new["balance"]))
                    if len(seeds)==2:
                        break
                stage=f"refine-{index}"
                points=[tuple(round(min(1.5,max(0.,v+d*radius)),6) for v,d in zip(centre,direction))
                        for centre in seeds for direction in protocol["neighbours"]]
                history.append(dict(stage=stage,search_rms_A=cap,centres=seeds))
            else:
                stage,points=stages[0]
            points=sorted(set(points)-known)
            known.update(points)
            print(stage,len(points),flush=True)
            for number,(point,(plan,rest)) in enumerate(zip(points,pool.map(generate,points)),1):
                row=encode(point,plan,rest,stage)
                library.append(row)
                if row["completed"]:
                    saved[row["label"]]=plan.actions
                print(f"{stage} {number}/{len(points)}",point,
                      (round(row["traction_RMS_A"],5),round(row["RF_max"],5),matches(row,rms_limit)) if row["completed"] else row["reason"],flush=True)

    for row in library:
        row["service_matched"]=matches(row,rms_limit)
        row["strict_service_matched"]=matches(row,strict_limit)
        if eligible(row):
            row["violation"]=violation(row,rms_limit)

    def select(cap):
        matched=[r for r in library if matches(r,cap)]
        admissible=[r for r in matched if r["RF_max"]<=budget]
        thermal=min(matched,key=key)
        soft=min(matched,key=lambda r:(r["whole_RMS_A"]**2/spec["soft_mse_reference_A2"]+r["RF_max"]/spec["soft_rf_reference"],*key(r)))
        hard=min(admissible,key=key,default=None)
        decision=("refuse" if hard is None else "retain" if hard["action_sha256"]==thermal["action_sha256"] else "change")
        picks=dict(thermal=thermal,soft=soft)
        if hard is not None:
            picks["hard"]=hard
        return dict(matched=len(matched),within=len(admissible),
                    distinct_matched=len({r["action_sha256"] for r in matched}),
                    distinct_within=len({r["action_sha256"] for r in admissible}),decision=decision,picks=picks)

    primary,strict=select(rms_limit),select(strict_limit)
    # Repeat the eligibility calculation against the best expanded-library tracker as a separate diagnostic.
    expanded_ref=primary["picks"]["thermal"]
    expanded_work=expanded_ref["traction_work_J"]
    expanded_rms=min(spec["rms_cap_A"],(1+rel)*expanded_ref["traction_RMS_A"]+spec["rms_offset_A"])
    rebased=[r for r in library if eligible(r) and r["traction_RMS_A"]<=expanded_rms
             and abs(r["traction_work_J"]-expanded_work)<=rel*abs(expanded_work)]
    new_within=[r for r in rebased if r["RF_max"]<=budget]
    rebased_hard=min(new_within,key=key,default=None)
    rebase=dict(distinct_matched=len({r["action_sha256"] for r in rebased}),
                distinct_within=len({r["action_sha256"] for r in new_within}),
                hard=rebased_hard["label"] if rebased_hard else None)

    def witness(row):
        if row["label"] in saved:
            actions=saved[row["label"]]
        else:
            plan,_=generate(tuple(row["policy"]))
            actions=plan.actions
        assert b.array_digest(actions)==row["action_sha256"]
        return actions

    from fractions import Fraction
    from rf_enclosure import decimal_bound,enclose
    archive_actions={}
    arithmetic={}
    by_digest={}
    for regime,summary in (("primary",primary),("strict",strict)):
        for label,row in summary["picks"].items():
            archive_actions[f"{regime}_{label}"]=witness(row)

    chosen={f"{regime}_{label}":row for regime,summary in (("primary",primary),("strict",strict))
            for label,row in summary["picks"].items()}
    accepted={row["label"]:row for row in library if row["service_matched"] and row["RF_max"]<=budget}
    for label,row in accepted.items():
        if row["action_sha256"] not in {v["action_sha256"] for v in chosen.values()}:
            tag=f"primary_admissible_{label}"
            archive_actions[tag]=witness(row)
            chosen[tag]=row

    for tag,row in chosen.items():
        actions=archive_actions[tag]
        fingerprint=row["action_sha256"]
        if fingerprint not in by_digest:
            n,fail,service,_,_,snap,_,temps=b.verify_replay(profile,phases,actions,*model,record_rf=True)
            assert n==len(profile) and not fail and duration.terminal_check(snap,*model[:2])["pass_terminal"]
            np.testing.assert_array_equal(b.FACTOR*duration.cooldown_damage(snap),row["RF_devices"])
            np.testing.assert_allclose(np.sqrt(service[0,1]/service[0,0]),row["traction_RMS_A"],rtol=1e-12)
            np.testing.assert_allclose(service[0,2],row["traction_work_J"],rtol=1e-12)
            bounds,_=enclose(temps)
            lo,hi=max(item[0] for item in bounds),max(item[1] for item in bounds)
            numeric_budget=Fraction(str(budget))
            by_digest[fingerprint]=dict(lower=decimal_bound(lo,False),upper=decimal_bound(hi,True),
                                        state="within" if hi<=numeric_budget else "over" if lo>numeric_budget else "unresolved")
        arithmetic[tag]=by_digest[fingerprint]

    report=dict(budget=budget,rms_limit_A=rms_limit,strict_limit_A=strict_limit,work_reference_J=work,
                work_relative=rel,protocol_sha256=digest(HERE/"protocol.json"),reference=ref,
                old_attempted=len(original),attempted=len(library),primary=primary,strict=strict,
                expanded_reference_diagnostic=rebase,arithmetic=arithmetic,search_history=history,catalogue=library)
    output.mkdir(exist_ok=False)
    (output/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    np.savez_compressed(output/"witness_actions.npz",**archive_actions)
    print(primary["decision"],f"{primary['distinct_within']}/{primary['distinct_matched']}",
          "strict",strict["decision"],f"{strict['distinct_within']}/{strict['distinct_matched']}",arithmetic,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(args.archive.resolve(),args.output.resolve(),args.workers)

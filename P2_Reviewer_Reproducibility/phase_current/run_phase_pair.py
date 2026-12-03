"""Run matched measured-phase benchmarks with a separate development budget."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from phase_fit import fit


SOURCE = Path(__file__).resolve().parent
LOCK = "2acd7a1af5eaee66734445d89201de508170d7fbb1158fbf638fdfebd8ea0925"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def budget_from(development):
    data = json.loads(development.read_bytes())
    assert data["case"] == "development" and data["protocol_sha256"] == LOCK
    assert data["budget"] is None
    rows = [r for r in data["catalogue"] if r.get("matched",False)]
    low,high = (data["selected"][key]["RF_max"] for key in ("minimum","thermal"))
    assert low == min(r["RF_max"] for r in rows)
    assert high == min(rows,key=lambda r:(r["whole_RMS_A"],r["peak_C"],r["policy"]))["RF_max"]
    return dict(protocol_sha256=LOCK,development_sha256=fingerprint(development),
                minimum=low,thermal=high,budget=low+(high-low)/2)


def initialise(archive,case,development,budget_file):
    global context
    proto = SOURCE/"protocol.json"
    assert fingerprint(proto) == LOCK
    spec=json.loads(proto.read_bytes())
    fits={}
    for name in ("development","holdout"):
        path=SOURCE/f"{name}-phase-current.csv"
        assert fingerprint(path)==spec[f"{name}_trace_sha256"]
        fits[name]=fit(path)
        assert max(fits[name][metric] for metric in ("phase_a_held_rmse_fraction","phase_b_rmse_fraction")) <= spec["max_relative_current_rmse"]
    if case == "holdout":
        locked=json.loads(budget_file.read_bytes())
        assert locked == budget_from(development)
    else:
        locked=None

    core=archive/"DeCuong_4Bai/P2_sim"
    sys.path[:0]=[str(p) for p in (archive,core,archive/"madrid_holdout",archive/"locked_rail",archive/"rail_transfer")]
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    from core_recorded import simulate_recorded
    import run_holdout as replay

    duration.WEIGHTS=tuple(tuple(row) for row in json.loads((archive/"rail_transfer/transfer_protocol.json").read_bytes())["weights"])
    gain=spec["benchmark_crest_A"]/fits["development"]["amplitude_A"]
    source=fits[case]
    end=spec["plateau_s"]
    time=np.arange(round((end+spec["rest_s"])/b.DT))*b.DT
    active=time<end
    gate=np.clip(time/spec["edge_taper_s"],0.,1.)*np.clip((end-time)/spec["edge_taper_s"],0.,1.)
    amplitude=gain*source["amplitude_A"]*gate
    profile=np.column_stack((amplitude,spec["modulation"]*gate,np.where(active,spec["power_factor"],1.),
                             np.where(active,source["frequency_Hz"],spec["rest_frequency_Hz"])))
    phases=np.where(active,0,2).astype(np.int64)
    model=b.model()
    replay.b,replay.duration,replay.profile,replay.phases,replay.model=b,duration,profile,phases,model
    replay.spec={"recorded_s":end,"rest_settling_s":spec["rest_settling_s"]}
    replay.simulator=simulate_recorded
    context=spec,locked,fits,profile,phases,model,duration,b,replay,gain


def candidate(policy):
    _,_,_,profile,phases,model,duration,_,replay,_=context
    plan=duration.timed_candidate((policy,profile,phases,model))
    if isinstance(plan,dict):
        return plan,None
    return plan,replay.currents(plan.actions)


def phase_rms(plan):
    n,se,_,_=plan.service[0]
    return float(np.sqrt(se/n))


def run(archive,case,output,workers,development,budget_file):
    initialise(archive,case,development,budget_file)
    spec,locked,fits,profile,_,_,_,b,replay,gain=context
    budget=locked["budget"] if locked else None
    options=[(0,j,k) for j,k in product(range(6),repeat=2)]
    print(case,"protocol",LOCK,"budget",budget,"fit",fits[case],"gain",gain,flush=True)
    rows=[]
    with ProcessPoolExecutor(workers,initializer=initialise,initargs=(archive,case,development,budget_file)) as pool:
        for policy,(plan,peak) in zip(options,pool.map(candidate,options)):
            rows.append((policy,plan,peak))
            print(f"{case} {len(rows)}/{len(options)} {policy}",flush=True)

    ready=[(p,peak) for _,p,peak in rows if not isinstance(p,dict)]
    screened=[p for p,peak in ready if peak<=spec["rest_abs_phase_limit_A"] and p.service[0,2]>0]
    thermal=min(screened,key=b.tracking_key)
    assert len({b.array_digest(p.actions[:b.BLOCK_STEPS]) for p,_ in ready})==1
    ref_work=thermal.service[0,2]
    rel=spec["service_rel"]
    cap=min(spec["rms_cap_A"],(1+rel)*phase_rms(thermal)+spec["rms_offset_A"])
    matched=[p for p in screened if phase_rms(p)<=cap and abs(p.service[0,2]-ref_work)<=rel*abs(ref_work)]
    within=[p for p in matched if budget is not None and p.feasible(budget)]
    lowest=min(matched,key=b.backup_key)
    soft=min(matched,key=lambda p:(p.mse/spec["soft_mse_reference_A2"]+p.worst_damage/spec["soft_rf_reference"],*b.tracking_key(p)))
    hard=min(within,key=b.tracking_key,default=None)
    selected={"thermal":thermal,"minimum":lowest,"soft":soft}
    if hard is not None:
        selected["hard"]=hard
    decision=("calibration" if budget is None else "refuse" if hard is None else
              "retain" if np.array_equal(hard.actions,thermal.actions) else "change")
    arithmetic={}
    if case == "holdout":
        from fractions import Fraction
        from rf_enclosure import decimal_bound,enclose
        _,_,_,_,phases,model,duration,_,_,_=context
        bounds={}
        for key,plan in selected.items():
            digest=b.array_digest(plan.actions)
            if digest not in bounds:
                n,failed,_,_,_,snap,_,temps=b.verify_replay(profile,phases,plan.actions,*model,record_rf=True)
                assert n==len(profile) and not failed
                assert duration.terminal_check(snap,*model[:2])["pass_terminal"]
                counted=b.FACTOR*duration.cooldown_damage(snap)
                np.testing.assert_array_equal(counted,plan.damage)
                all_intervals,_=enclose(temps)
                assert all(lo<=Fraction(float(value))<=hi for value,(lo,hi) in zip(counted,all_intervals))
                lo,hi=max(a for a,_ in all_intervals),max(z for _,z in all_intervals)
                cap_exact=Fraction(str(budget))
                bounds[digest]=dict(lower=decimal_bound(lo,False),upper=decimal_bound(hi,True),
                                    state="within" if hi<=cap_exact else "over" if lo>cap_exact else "unresolved")
            arithmetic[key]=bounds[digest]

    def summary(p):
        work=p.service[0,2]
        return dict(policy=list(p.policy),action_sha256=b.array_digest(p.actions),peak_C=float(p.limits[0]),
                    traction_RMS_A=phase_rms(p),whole_RMS_A=float(np.sqrt(p.mse)),traction_work_J=float(work),
                    traction_work_pct=float(100*(work-ref_work)/abs(ref_work)),RF_max=p.worst_damage,
                    RF_devices=p.damage.tolist(),terminal=p.terminal,within_budget=None if budget is None else p.feasible(budget))

    catalogue=[dict(completed=False,**p) if isinstance(p,dict) else
               dict(completed=True,matched=any(p is q for q in matched),rest_max_A=peak,**summary(p)) for _,p,peak in rows]
    result=dict(case=case, protocol_sha256=LOCK, profile_sha256=b.array_digest(profile), budget=budget, budget_lock=locked,
                fit=fits[case],scale=gain,dt_s=b.DT,steps=len(profile),crest_A=float(profile[:,0].max()),
                attempted=len(options), completed=len(ready), matched=len(matched),within=len(within) if locked else None,
                distinct_matched=len({b.array_digest(p.actions) for p in matched}),
                distinct_within=len({b.array_digest(p.actions) for p in within}) if locked else None,
                selected={key:summary(p) for key,p in selected.items()},decision=decision,arithmetic=arithmetic,catalogue=catalogue)
    output.mkdir(exist_ok=False)
    write_json(output/"result.json",result)
    np.savez_compressed(output/"witness_actions.npz",**{key:p.actions for key,p in selected.items()})
    print(case,decision,f"{result['distinct_within']}/{result['distinct_matched']}",arithmetic,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("case",choices=("development","lock","holdout"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--development",type=Path)
    parser.add_argument("--budget-file",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.case=="lock":
        if not args.development: parser.error("lock requires --development")
        if args.output.exists(): parser.error("budget lock already exists")
        write_json(args.output,budget_from(args.development))
    else:
        if args.case=="holdout" and (not args.development or not args.budget_file):
            parser.error("holdout requires the development result and budget lock")
        run(args.archive.resolve(),args.case,args.output.resolve(),args.workers,args.development,args.budget_file)

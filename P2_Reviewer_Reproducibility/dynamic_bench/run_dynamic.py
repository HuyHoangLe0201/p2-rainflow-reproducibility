"""Replay the frozen full-length traction–braking bench protocol."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PROTOCOL_SHA256 = "6716376ac04473d3058ccffdd3579aa764ec8f9e61775afcf9e272e2fd430b76"
PHASES = ("traction", "braking")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path, expected):
    assert fingerprint(path) == expected, f"SHA-256 mismatch: {path.name}"
    return json.loads(path.read_bytes())


def initialize(archive, trace_path):
    global ctx
    spec = load(HERE/"dynamic_protocol.json", PROTOCOL_SHA256)
    bench = archive/"phase_current"
    engine = archive/"DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(p) for p in (bench, engine, archive, archive/"madrid_holdout")]
    from run_phase_pair import budget_from
    import mission_rf_budget as base
    import mission_rf_glm_followup as duration
    from core_recorded import simulate_recorded

    bench_replay = bench/"replay"
    lock = load(bench_replay/"budget-lock.json", spec["budget_lock_sha256"])
    dev = bench_replay/"development/result.json"
    assert fingerprint(dev) == spec["development_sha256"]
    assert budget_from(dev) == lock and spec["budget"] == lock["budget"]
    legacy = load(archive/"rail_transfer/transfer_protocol.json", spec["catalogue_sha256"])
    duration.WEIGHTS = tuple(tuple(weights) for weights in legacy["weights"])
    assert len(duration.WEIGHTS) == 6

    assert fingerprint(trace_path) == spec["trace_sha256"]
    t, motor, rectifier, battery, speed, _ = np.loadtxt(trace_path, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(t, np.linspace(0,spec["end_s"],1201), rtol=0, atol=1e-9)
    standstill = speed <= spec["standstill_speed_rad_s"]
    last_nonstop = np.flatnonzero(~standstill)[-1]
    stop = t[last_nonstop+1]
    assert stop > spec["minimum_stop_search_s"]
    assert stop + spec["rest_settling_s"] < spec["end_s"]
    dc_power = rectifier+battery
    rmse = np.sqrt(np.mean((motor-dc_power)**2))/np.max(np.abs(motor))
    assert rmse <= spec["normalized_power_rmse_limit"]

    checks = {}
    for name, sign in zip(PHASES,(1,-1),strict=True):
        mask = (sign*motor > 0) & (t < stop)
        ac, dc = (float(np.trapezoid(np.where(mask,p,0),t)/3.6) for p in (motor,dc_power))
        fraction = (dc-ac)/abs(ac)
        assert abs(fraction) <= spec["energy_fraction_limit"]
        checks[name] = dict(motor_AC_Wh=ac, total_source_DC_Wh=dc, relative_residual=fraction)

    step = base.DT
    clock = np.arange(round(spec["end_s"]/step))*step
    shaft = np.maximum(np.interp(clock,t,speed),0.)
    active = clock < stop
    raw_motor = np.interp(clock,t,motor)
    phases = np.where(active,np.where(raw_motor<0,1,0),2).astype(np.int64)
    taper_s = spec["start_stop_taper_s"]
    taper = np.clip(clock/taper_s,0,1)*np.clip((stop-clock)/taper_s,0,1)
    m_active = spec["modulation_at_zero"]+spec["modulation_span"]*np.clip(
        shaft/spec["speed_modulation_reference_rad_s"],0,1)
    crest = (spec["rated_model_crest_A"]*spec["rated_model_modulation"]/spec["bench_motor_rating_kW"]
             *np.abs(raw_motor)*taper/m_active)
    frequency = np.maximum(spec["frequency_floor_Hz"],spec["pole_pairs"]*shaft/(2*np.pi))
    cosphi = np.choose(phases,(spec["active_pf_magnitude"],-spec["active_pf_magnitude"],1.))
    profile = np.column_stack((crest,np.where(active,m_active,0.),cosphi,frequency))
    assert np.max(crest) < 600 and np.any(phases == 0) and np.any(phases == 1)
    meta = dict(protocol_sha256=PROTOCOL_SHA256, profile_sha256=base.array_digest(profile), dt_s=step,
                steps=len(profile), stop_s=stop, peak_current_reference_A=float(np.max(crest)),
                power_RMSE_over_peak=float(rmse), measured_electrical_check=checks,
                phase_steps=[int(np.count_nonzero(phases==i)) for i in range(3)])
    model_files = [engine/n for n in ("core.py","core_recorded.py","mission_rf_replay.py","stored_manager.py")]
    meta["model_sha256"] = sha256(b"".join(p.read_bytes() for p in model_files)).hexdigest()
    ctx = spec,base,duration,simulate_recorded,profile,phases,base.model(),meta


def rest_current(actions):
    spec,base,_,simulate,profile,_,tables,meta = ctx
    metrics, _, trace, _, _, _, _ = simulate(
        profile,np.zeros((1,3)),*tables,trace_stride=1,forced_actions=actions.astype(np.int64))
    assert len(trace) == len(actions) and metrics[12] == len(actions) and not metrics[14]
    start = round((meta["stop_s"]+spec["rest_settling_s"])/base.DT)
    return float(np.max(np.abs(trace[start:,1:4])))


def generate(policy):
    spec,_,duration,_,profile,phases,tables,_ = ctx
    stages_per_block = round(spec["commit_s"]/10)
    assert stages_per_block*10 == spec["commit_s"] and spec["missing_s"] == 2*spec["commit_s"]
    weights_on_grid = tuple(j for j in policy for _ in range(stages_per_block))
    plan = duration.timed_candidate((weights_on_grid,profile,phases,tables))
    if isinstance(plan,dict):
        return dict(plan,policy=policy),None
    plan.policy = policy
    return plan,rest_current(plan.actions)


def service_values(plan):
    phase_rms = np.sqrt(plan.service[:2,1]/plan.service[:2,0])
    return phase_rms,plan.service[:2,2]


def summarize(plan,rest,reference):
    spec,base,*_ = ctx
    rms,work = service_values(plan)
    _,target = service_values(reference)
    return dict(policy=list(plan.policy),completed=True,actions_sha256=base.array_digest(plan.actions),
                mission_RMS_A=float(np.sqrt(plan.mse)),phase_RMS_A=rms.tolist(),phase_work_J=work.tolist(),
                work_pct=(100*(work-target)/np.abs(target)).tolist(),peak_C=float(plan.limits[0]),
                RF_max=plan.worst_damage,RF_devices=plan.damage.tolist(),nominal_within=plan.feasible(spec["budget"]),
                terminal=plan.terminal,rest_peak_A=rest)


def service_match(plan,rest,reference):
    spec,*_ = ctx
    rms,work = service_values(plan)
    target_rms,target_work = service_values(reference)
    eps = spec["relative_service_tolerance"]
    caps = np.minimum(spec["rms_absolute_cap_A"],(1+eps)*target_rms+spec["rms_additive_A"])
    return bool(rest<=spec["rest_abs_current_A"] and work[0]>0>work[1] and np.all(rms<=caps)
                and np.all(np.abs(work-target_work)<=eps*np.abs(target_work)))


def certify(plan):
    spec,base,duration,_,profile,phases,tables,_ = ctx
    from rf_enclosure import decimal_bound,enclose

    n,fail,service,_,_,snapshot,_,temperatures = base.verify_replay(
        profile,phases,plan.actions,*tables,record_rf=True)
    assert n==len(profile) and not fail and duration.terminal_check(snapshot,*tables[:2])["pass_terminal"]
    np.testing.assert_array_equal(service,plan.service)
    np.testing.assert_array_equal(base.FACTOR*duration.cooldown_damage(snapshot),plan.damage)
    bounds,_ = enclose(temperatures)
    assert all(lo <= Fraction(float(value)) <= hi for (lo,hi),value in zip(bounds,plan.damage,strict=True))
    low,high = max(lo for lo,_ in bounds),max(hi for _,hi in bounds)
    budget = Fraction(str(spec["budget"]))
    return dict(lower=decimal_bound(low,False),upper=decimal_bound(high,True),
                state="within" if high<=budget else "over" if low>budget else "unresolved")


def loss_test(thermal, hard, admissible, reference, arithmetic, get_certificate):
    from stored_manager import Certificate, StoredManager

    spec,base,duration,_,profile,phases,tables,meta = ctx

    def pack(plan,label,valid):
        return Certificate(plan.actions,meta["profile_sha256"],meta["model_sha256"],valid,label)

    if hard is None:
        try:
            StoredManager(pack(thermal,"unverified",False))
        except ValueError as failure:
            return dict(status="refused_initialization",reason=str(failure),executed_steps=0),{}
        raise AssertionError("Manager admitted an uncertified initial policy")

    commit,loss = (round(spec[key]/base.DT) for key in ("commit_s","missing_s"))
    initial = next((p for p in sorted(admissible,key=base.backup_key)
                    if np.array_equal(p.actions[:commit],hard.actions[:commit])
                    and np.any(p.actions[commit:loss]!=hard.actions[commit:loss])
                    and get_certificate(p)["state"]=="within"), None)
    selected = pack(hard,"rainflow_selected",True)
    manager = StoredManager(pack(initial,"initial",True) if initial is not None else selected)
    rejected_thermal = False
    executed = np.empty_like(hard.actions)
    for tick in range(len(executed)):
        if tick==commit:
            if arithmetic["thermal"]["state"]=="over" and np.array_equal(thermal.actions[:commit],hard.actions[:commit]):
                assert not manager.replace(pack(thermal,"over_budget_thermal",False))
                assert manager.events[-1]["reason"]=="certificate_failed"
                rejected_thermal = True
            if initial is not None:
                assert manager.replace(selected)
                event = manager.events[-1]
                assert event["backup_before"]!=event["backup_after"]==selected.digest()
            else:
                assert not manager.replace(None)
        if tick==loss:
            assert not manager.replace(None)
            event = manager.events[-1]
            assert event["reason"]=="planner_unavailable"
            assert event["backup_before"]==event["backup_after"]==selected.digest()
        executed[tick] = manager.next_action()

    np.testing.assert_array_equal(executed,hard.actions)
    n,fail,service,_,_,snapshot,_,_ = base.verify_replay(profile,phases,executed,*tables)
    assert n==len(profile) and not fail and duration.terminal_check(snapshot,*tables[:2])["pass_terminal"]
    np.testing.assert_array_equal(service,hard.service)
    np.testing.assert_array_equal(base.FACTOR*duration.cooldown_damage(snapshot),hard.damage)
    rest = rest_current(executed)
    assert service_match(hard,rest,reference)
    detail = dict(status="completed",events=manager.events,executed_steps=n,executed_sha256=base.array_digest(executed),
                  admitted_distinct_update=initial is not None,over_budget_proposal_rejected=rejected_thermal,
                  executed_summary=summarize(hard,rest,reference))
    traces = dict(executed=executed)
    if initial is not None:
        differences = np.flatnonzero(initial.actions[:loss]!=executed[:loss])
        assert len(differences)>0 and differences[0]>=commit
        detail.update(initial_policy=list(initial.policy),first_difference_s=float(differences[0]*base.DT),
                      differences_before_loss=len(differences),initial_arithmetic=get_certificate(initial))
        traces["initial"]=initial.actions
    return detail,traces


def run(archive,trace_path,output,workers):
    initialize(archive,trace_path)
    spec,base,_,_,_,_,_,meta = ctx
    print("Validated electrical trace",meta,flush=True)
    policies = [(0,*pair) for pair in product(range(6),repeat=2)]
    records = []
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=(archive,trace_path)) as pool:
        for count,(policy,(plan,rest)) in enumerate(zip(policies,pool.map(generate,policies),strict=True),1):
            records.append((plan,rest))
            if isinstance(plan,dict):
                print(count,policy,plan["reason"],plan["steps"],flush=True)
            else:
                print(count,policy,round(plan.worst_damage,5),np.round(service_values(plan)[0],4).tolist(),flush=True)

    completed = [(p,r) for p,r in records if not isinstance(p,dict)]
    screened = [(p,r) for p,r in completed if r<=spec["rest_abs_current_A"] and p.service[0,2]>0>p.service[1,2]]
    reference = min((p for p,_ in screened),key=base.tracking_key,default=None)
    matched = [(p,r) for p,r in screened if service_match(p,r,reference)] if reference is not None else []
    passing = [p for p,_ in matched if p.feasible(spec["budget"])]
    rest_by_policy = {p.policy:r for p,r in completed}
    common_prefix_steps = round(spec["commit_s"]/base.DT)
    prefix_count = len({base.array_digest(p.actions[:common_prefix_steps]) for p,_ in completed})
    if completed:
        assert prefix_count==1

    picks, arithmetic, witnesses = {},{},{}
    certs = {}

    def get_certificate(plan):
        identity = base.array_digest(plan.actions)
        if identity not in certs:
            certs[identity] = certify(plan)
        return certs[identity]

    if matched:
        thermal = min((p for p,_ in matched),key=base.tracking_key)
        minimum = min((p for p,_ in matched),key=base.backup_key)
        soft = min((p for p,_ in matched),key=lambda p:(p.mse/spec["soft_mse_reference_A2"]
                   +spec["soft_weight"]*p.worst_damage/spec["soft_rf_reference"],*base.tracking_key(p)))
        hard = next((p for p in sorted(passing,key=base.tracking_key)
                     if get_certificate(p)["state"]=="within"),None)
        picks = dict(thermal=thermal,soft=soft,minimum=minimum)
        if hard is not None:
            picks["hard"]=hard
        arithmetic = {key:get_certificate(plan) for key,plan in picks.items()}
        decision = ("retain" if np.array_equal(thermal.actions,hard.actions) else "change") if hard is not None else "refuse"
        dropout,witnesses = loss_test(thermal,hard,passing,reference,arithmetic,get_certificate)
    else:
        decision = "refuse"
        dropout = dict(status="no_service_matched_schedule",executed_steps=0)

    def encode(plan,rest):
        if isinstance(plan,dict):
            return dict(plan,completed=False,service_matched=False)
        row = summarize(plan,rest,reference or plan)
        return dict(row,service_matched=reference is not None and service_match(plan,rest,reference))

    result = dict(meta,budget=spec["budget"],attempted=len(policies),completed=len(completed),
                  distinct_first_prefixes=prefix_count,matched=len(matched),within_budget=len(passing),
                  distinct_matched=len({base.array_digest(p.actions) for p,_ in matched}),
                  distinct_within_budget=len({base.array_digest(p.actions) for p in passing}),
                  reference=summarize(reference,rest_by_policy[reference.policy],reference) if reference is not None else None,
                  decision=decision,picks={key:summarize(p,rest_by_policy[p.policy],reference) for key,p in picks.items()},
                  arithmetic=arithmetic,dropout=dropout,catalogue=[encode(p,r) for p,r in records])
    output.mkdir(exist_ok=False)
    (output/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    np.savez_compressed(output/"actions.npz",**{key:p.actions for key,p in picks.items()},**witnesses)
    print(decision, result["distinct_within_budget"], "/",result["distinct_matched"],dropout["status"],flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("trace",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    run(args.archive.resolve(),args.trace.resolve(),args.output.resolve(),args.workers)

"""Run the pre-locked Madrid Fig. 7 common-prefix replay."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


LOCK = "f50ce0b877e3cd74f9efe3adf7e3f65068badc1f8c0891c5e32741271950c18f"
SOURCE = Path(__file__).resolve().parent


def initialize(archive):
    global spec, b, duration, model, profile, phases, meta, simulator, freeze
    protocol = (SOURCE / "protocol.json").read_bytes()
    assert sha256(protocol).hexdigest() == LOCK
    spec = json.loads(protocol)
    trace = SOURCE / "madrid-fig7-trace.csv"
    assert sha256(trace.read_bytes()).hexdigest() == spec["trace_sha256"]
    t, voltage, cabinet, rheostat, power = np.loadtxt(trace, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(voltage * (cabinet - rheostat), power, rtol=1e-8, atol=2e-6)
    assert t[0] == 0 and t[-1] == spec["recorded_s"]
    np.testing.assert_allclose(np.diff(t), spec["trace_sample_s"])

    location = archive / "DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(p) for p in (archive, location, archive / "locked_rail", archive / "rail_transfer",
                                    archive / "metro_measurement")]
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    from core_recorded import simulate_recorded
    from run_transfer import load_budget

    simulator = simulate_recorded
    transfer = archive / "rail_transfer"
    budget = load_budget(transfer / "development/budget_lock.json", transfer / "development/result.json")
    assert budget["budget"] == spec["budget"] and budget["development_sha256"] == spec["development_sha256"]
    weight_rows = json.loads((transfer / "transfer_protocol.json").read_bytes())["weights"]
    duration.WEIGHTS = tuple(tuple(row) for row in weight_rows)

    def repeat_weights(duty, weights, *tables, **settings):
        a, d = spec["commit_s"] // 10, spec["missing_s"] // 10
        return simulator(duty, np.repeat(weights, (a, d-a, 1), axis=0), *tables, **settings)

    assert b.BLOCK_STEPS * b.DT == 10
    duration.simulate_recorded = repeat_weights
    end = spec["recorded_s"]
    t_sim = np.arange(round((end + spec["rest_s"]) / b.DT)) * b.DT
    braking = t_sim < end
    taper = np.clip(t_sim / spec["end_taper_s"], 0, 1) * np.clip((end-t_sim) / spec["end_taper_s"], 0, 1)
    demand = np.minimum(np.interp(t_sim, t, power, right=0), 0) * taper / spec["inverter_equivalents"]
    peak = -2 * demand / (3 * spec["modulation"] * spec["dc_V"] / np.sqrt(3) * abs(spec["power_factor"]))
    assert 0 < peak.max() < 600 and spec["dc_V"] == 1800
    profile = np.column_stack((peak, braking * spec["modulation"],
                               np.where(braking, spec["power_factor"], 1.),
                               np.where(braking, spec["frequency_Hz"], spec["rest_frequency_Hz"])))
    phases = np.where(braking, 1, 2).astype(np.int64)
    sources = [Path(__file__), *(location / name for name in (
        "core.py", "core_recorded.py", "mission_rf_budget.py", "mission_rf_glm_followup.py",
        "mission_rf_replay.py", "stored_manager.py"))]
    model_hash = sha256(protocol + b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in sources)).hexdigest()
    model = b.model()
    meta = dict(protocol_sha256=LOCK, model_sha256=model_hash, profile_sha256=b.array_digest(profile),
                dt_s=b.DT, steps=len(profile), boundaries_s=[spec["commit_s"], spec["missing_s"]],
                source_energy_kWh=spec["source_energy_kWh"], reconstructed_energy_kWh=float(-np.trapezoid(power,t)/3.6e6),
                tapered_reference_kWh=float(-demand.sum()*b.DT*spec["inverter_equivalents"]/3.6e6),
                peak_reference_A=float(peak.max()))
    freeze = dict(budget=spec["budget"], penalty_weight=1.,
                  soft_MSE_reference_A2=958.01509303036, soft_RF_reference=6.908540936915)


def currents(actions):
    metrics, _, trace, _, _, _, _ = simulator(profile, np.zeros((1,3)), *model, trace_stride=1,
                                              forced_actions=actions.astype(np.int64))
    assert len(trace) == len(profile) and metrics[12] == len(profile) and not metrics[14]
    start = round((spec["recorded_s"] + spec["rest_settling_s"]) / b.DT)
    return float(np.max(np.abs(trace[start:, 1:4])))


def candidate(policy):
    plan = duration.timed_candidate((policy, profile, phases, model))
    if isinstance(plan, dict):
        return plan, None
    return plan, currents(plan.actions)


def braking_rms(plan):
    n, err, _, _ = plan.service[1]
    return float(np.sqrt(err / n))


def service_match(plan, reference):
    work, target = plan.service[1, 2], reference.service[1, 2]
    relative = spec["braking_relative"]
    return bool(work < 0 and abs(work-target) <= relative*abs(target)
                and braking_rms(plan) <= min(spec["braking_rms_cap_A"],
                                            (1 + relative)*braking_rms(reference) + spec["braking_rms_offset_A"]))


def summary(plan, reference):
    work, anchor = plan.service[1, 2], reference.service[1, 2]
    return dict(policy=list(plan.policy), actions_sha256=b.array_digest(plan.actions),
                rms_A=float(np.sqrt(plan.mse)), braking_rms_A=braking_rms(plan), braking_work_J=float(work),
                braking_work_change_percent=float(100*(work-anchor)/abs(anchor)),
                peak_bound_C=float(plan.limits[0]), RF_max=plan.worst_damage, RF_per_device=plan.damage.tolist(),
                budget_pass=plan.feasible(spec["budget"]), terminal=plan.terminal)


def replacement(thermal, hard, feasible, reference):
    if hard is None:
        return dict(status="no_admissible_plan"), {}
    from stored_manager import Certificate, StoredManager

    def certify(plan, label):
        return Certificate(plan.actions, meta["profile_sha256"], meta["model_sha256"],
                           plan.feasible(spec["budget"]), label)

    commit, missing = (round(spec[key] / b.DT) for key in ("commit_s", "missing_s"))
    choices = [p for p in feasible if np.any(p.actions[commit:missing] != hard.actions[commit:missing])]
    if not choices:
        return dict(status="no_distinct_continuation_before_loss"), {}

    initial = min(choices, key=b.backup_key)
    assert np.array_equal(initial.actions[:commit], hard.actions[:commit])
    stored = StoredManager(certify(initial, "initial"))
    accepted = certify(hard, "new_hard")
    executed = np.empty_like(hard.actions)
    for step in range(len(executed)):
        if step == commit:
            if not thermal.feasible(spec["budget"]):
                assert not stored.replace(certify(thermal, "thermal"))
                assert stored.events[-1]["reason"] == "certificate_failed"
            assert stored.replace(accepted)
            event = stored.events[-1]
            assert event["backup_before"] != event["backup_after"] == accepted.digest()
        if step == missing:
            assert not stored.replace(None)
            event = stored.events[-1]
            assert event["reason"] == "planner_unavailable"
            assert event["backup_before"] == event["backup_after"] == accepted.digest()
        executed[step] = stored.next_action()
    np.testing.assert_array_equal(executed, hard.actions)
    n, mask, service, _, _, snap, _, _ = b.verify_replay(profile, phases, executed, *model)
    np.testing.assert_array_equal(service, hard.service)
    np.testing.assert_array_equal(b.FACTOR * duration.cooldown_damage(snap), hard.damage)
    assert n == len(profile) and not mask and duration.terminal_check(snap, *model[:2])["pass_terminal"]
    assert service_match(hard, reference) and currents(executed) <= spec["rest_max_sampled_phase_abs_current_A"]
    diffs = np.flatnonzero(initial.actions != executed)
    return dict(status="completed", executed_steps=n, events=stored.events, initial_policy=list(initial.policy),
                first_different_step=int(diffs[0]), differences_before_loss=int(np.count_nonzero(diffs < missing)),
                executed_actions_sha256=b.array_digest(executed)), dict(initial=initial.actions, executed=executed)


def enclosure(actions):
    from rf_enclosure import decimal_bound, enclose
    n, failed, _, _, _, snap, _, temps = b.verify_replay(profile, phases, actions, *model, record_rf=True)
    assert n == len(profile) and not failed and duration.terminal_check(snap, *model[:2])["pass_terminal"]
    intervals, _ = enclose(temps)
    damage = b.FACTOR * duration.cooldown_damage(snap)
    assert all(lo <= Fraction(float(val)) <= hi for val, (lo,hi) in zip(damage,intervals))
    lo, hi = max(pair[0] for pair in intervals), max(pair[1] for pair in intervals)
    cap = Fraction(str(spec["budget"]))
    return dict(lower=decimal_bound(lo,False), upper=decimal_bound(hi,True),
                state="within" if hi <= cap else "over" if lo > cap else "unresolved")


def run(archive, output, workers):
    initialize(archive)
    policies = [(0,*p) for p in product(range(6),repeat=2)]
    print(f"Locked protocol {LOCK}, budget {spec['budget']}, peak reference {meta['peak_reference_A']:.3f} A", flush=True)
    complete, all_rows = [], []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(archive,)) as pool:
        for policy, (plan, rest) in zip(policies, pool.map(candidate, policies)):
            print(f"{len(all_rows)+1}/{len(policies)} {policy}", flush=True)
            all_rows.append((policy, plan, rest))
            if not isinstance(plan, dict):
                complete.append((plan, rest))

    prefix_n = round(spec["commit_s"]/b.DT)
    assert len({b.array_digest(p.actions[:prefix_n]) for p,_ in complete}) == 1
    admissible = [plan for plan, rest in complete if rest <= spec["rest_max_sampled_phase_abs_current_A"]
                  and plan.service[1, 2] < 0]
    reference = min(admissible, key=b.tracking_key)
    matched = [plan for plan in admissible if service_match(plan, reference)]
    feasible = [plan for plan in matched if plan.feasible(spec["budget"])]
    thermal = min(matched, key=b.tracking_key)
    hard = min(feasible, key=b.tracking_key, default=None)
    soft = min(matched, key=lambda p: (p.mse / freeze["soft_MSE_reference_A2"]
                                      + p.worst_damage / freeze["soft_RF_reference"], *b.tracking_key(p)))
    decision = ("refuse" if hard is None else "retain" if np.array_equal(hard.actions,thermal.actions) else "change")
    dropout, witness = replacement(thermal, hard, feasible, reference)
    trajectories = dict(thermal=thermal.actions, **witness)
    if hard is not None and "executed" not in witness:
        trajectories["hard"] = hard.actions
    cached = {}
    arithmetic = {}
    for label, actions in trajectories.items():
        digest = b.array_digest(actions)
        if digest not in cached:
            cached[digest] = enclosure(actions)
        arithmetic[label] = cached[digest]
    assert all(arithmetic[name]["state"] == "within" for name in witness)
    records = []
    for policy, plan, rest in all_rows:
        if isinstance(plan, dict):
            records.append(dict(completed=False, **plan))
        else:
            records.append(dict(completed=True, rest_peak_A=rest,
                                rest_pass=rest <= spec["rest_max_sampled_phase_abs_current_A"],
                                service_matched=any(plan is p for p in matched), **summary(plan,reference)))
    result = dict(**meta, parameters=freeze, attempted=len(policies), completed=len(complete),
                  matched=len(matched), distinct_matched=len({b.array_digest(p.actions) for p in matched}),
                  within=len(feasible), distinct_within=len({b.array_digest(p.actions) for p in feasible}),
                  minimum_matched_RF=min(p.worst_damage for p in matched),
                  decision=decision, thermal=summary(thermal,reference), soft=summary(soft,reference),
                  hard=summary(hard,reference) if hard is not None else None,
                  dropout=dropout, arithmetic=arithmetic, catalogue=records)
    output.mkdir(exist_ok=False)
    (output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    np.savez_compressed(output/"witness_actions.npz", **trajectories)
    print(decision, len(matched), len(feasible), dropout["status"], arithmetic, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.archive.resolve(), args.output.resolve(), args.workers)

"""Replay an independent metro duty reconstructed from a published speed measurement."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


LOCK = "3b3479335c649c5639e11cd1c9803b2afb7ce6ed2846e7c9286b6e6c04b5df1b"
TRACE = "7f853fcf7ede5d56a04ef906ec9fbae98c95e0d3640f0b0f8291bd4a5fcc778b"


def initialize(archive, source):
    global CONTEXT
    protocol = (source / "metro_protocol.json").read_bytes()
    assert sha256(protocol).hexdigest() == LOCK
    spec = json.loads(protocol)
    trace = source / "metro_trace.csv"
    assert sha256(trace.read_bytes()).hexdigest() == TRACE
    time, sampled_speed, wheel = np.loadtxt(trace, delimiter=",", skiprows=1, usecols=(0, 2, 3)).T
    assert time[0] == 0 and time[-1] == 45. and np.all(np.diff(time) == .25)

    simulation = archive / "DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(archive), str(simulation), str(archive / "rail_transfer"), str(archive / "locked_rail")]
    import fch_native as native
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    from core_recorded import simulate_recorded
    from peng_ete_benchmark import KERNEL_SHA256, add_ete
    import run_transfer as prior
    from stored_manager import Certificate, StoredManager

    reference = archive / "rail_transfer"
    budget = prior.load_budget(reference / "development/budget_lock.json",
                               reference / "development/result.json")
    assert spec["budget"] == budget["budget"]
    assert spec["development_sha256"] == budget["development_sha256"]
    assert spec["service_relative"] == native.SERVICE and spec["service_rms_additive_A"] == .05
    transfer = json.loads((reference / "transfer_protocol.json").read_bytes())
    duration.WEIGHTS = tuple(tuple(item) for item in transfer["weights"])
    times = np.arange(round((time[-1] + spec["modeled_terminal_dwell_s"]) / b.DT)) * b.DT
    speed = np.interp(times, time, sampled_speed, right=0.)
    expected = np.interp(times, time, wheel, right=0.)
    traction0, traction1 = spec["traction_window_s"]
    regen0, regen1 = spec["regeneration_window_s"]
    pulling = (times >= traction0) & (times < traction1)
    braking = (times >= regen0) & (times < regen1)
    idle = ~(pulling | braking)
    near_start = np.where(pulling, times - traction0, times - regen0)
    near_end = np.where(pulling, traction1 - times, regen1 - times)
    taper = np.clip(near_start, 0, 1) * np.clip(near_end, 0, 1)
    sign_condition = (pulling & (expected > 0.)) | (braking & (expected < 0.))
    demand = np.where(sign_condition, np.abs(expected) * taper, 0.)
    power = demand / (spec["cars_equal_share"] * spec["equivalent_converters_per_car"])
    normalized = np.minimum(speed / transfer["speed_reference_m_s"], 1.)
    m0, m1 = transfer["traction_modulation"]
    n0, n1 = transfer["braking_modulation"]
    m = np.where(pulling, m0 + m1 * normalized, n0 + n1 * normalized)
    pf = np.where(pulling, transfer["traction_power_factor"], transfer["braking_power_factor"])
    peak = 2 * power / (3 * m * transfer["link_voltage_V"] / np.sqrt(3.) * np.abs(pf))
    f0, span = transfer["electrical_frequency_Hz"]
    profile = np.column_stack((peak, np.where(idle, 0., m), np.where(idle, 1., pf),
                               f0 + span * normalized))
    phases = np.where(pulling, 0, np.where(braking, 1, 2)).astype(np.int64)
    assert peak.max() < 600. and np.all(profile[-round(5 / b.DT):, :2] == 0)
    t1, t2 = spec["boundaries_and_lost_updates_s"]
    assert t1 % 10 == t2 % 10 == 0

    def expand_weights(profile_in, weights, *tables, **settings):
        repeated = np.repeat(weights, (t1 // 10, (t2 - t1) // 10, 1), axis=0)
        return simulate_recorded(profile_in, repeated, *tables, **settings)

    duration.simulate_recorded = expand_weights
    kernel = (simulation / "core_recorded.py").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(kernel).hexdigest() == KERNEL_SHA256
    parameters = dict(budget=budget["budget"], penalty_weight=1.,
                      soft_MSE_reference_A2=958.01509303036, soft_RF_reference=6.908540936915)
    files = [simulation / name for name in ("core.py", "core_recorded.py", "mission_rf_replay.py",
                                            "viability_helpers.py", "stored_manager.py",
                                            "mission_rf_glm_followup.py", "run_campaign.py")]
    files += [archive / "peng_ete_benchmark.py", Path(__file__).resolve()]
    model_id = sha256(protocol + b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files))
    metadata = dict(protocol_sha256=LOCK, trace_sha256=TRACE, dt_s=b.DT,
                    steps=len(profile), duration_s=float(len(profile) * b.DT),
                    profile_sha256=b.array_digest(profile), model_sha256=model_id.hexdigest(),
                    developed_budget=budget, boundaries_s=[t1, t2],
                    peak_current_A={p: float(peak[phases == k].max()) for k, p in enumerate(b.REGIMES)},
                    phase_steps={p: int((phases == k).sum()) for k, p in enumerate(b.REGIMES)})
    native.active = (b, duration, None, profile, phases, b.model(), parameters,
                     add_ete(kernel.decode("utf-8")), metadata)
    CONTEXT = native, b, duration, prior, Certificate, StoredManager, spec


def generate(task):
    return CONTEXT[0].generate(task)


def replay_witness(plan, actions, reference):
    native, b, duration, _, _, _, spec = CONTEXT
    _, _, _, profile, phases, tables, _, _, meta = native.active
    n, mask, service, _, ledger, snap, _, history = b.verify_replay(
        profile, phases, actions, *tables, record_rf=True)
    assert n == len(profile) and not mask
    assert duration.terminal_check(snap, *tables[:2])["pass_terminal"]
    charges = b.FACTOR * duration.cooldown_damage(snap)
    np.testing.assert_array_equal(service, plan.service)
    np.testing.assert_array_equal(charges, plan.damage)
    assert b.common_service(plan, reference, native.SERVICE, native.SERVICE)
    j = int(np.argmax(charges))
    raw = b.FACTOR * b.reference(np.append(history[:, j], 40.), 4.8) / 40.**4.8
    np.testing.assert_allclose(raw, charges[j], rtol=2e-10, atol=1e-12)
    boundaries = [round(t / b.DT) for t in meta["boundaries_s"]]
    settled = b.FACTOR * np.vstack((ledger[[0, *(step // b.BLOCK_STEPS for step in boundaries)]], snap[12]))
    reserve = charges - settled
    assert np.all(np.diff(settled, axis=0) >= 0) and np.all(reserve >= -1e-12)
    return dict(steps=n, RF_per_device=charges.tolist(), max_RF=float(charges[j]),
                limiting_device=j + 1, budget_pass=bool(np.max(charges) <= spec["budget"]),
                service_pass=True, terminal_pass=True, actions_sha256=b.array_digest(actions),
                independent_count_error=float(abs(raw - charges[j])),
                boundary_steps=boundaries)


def dropout(thermal, hard, reference):
    native, b, _, _, Certificate, Manager, spec = CONTEXT
    meta = native.active[-1]
    def certify(plan, label):
        return Certificate(plan.actions, meta["profile_sha256"], meta["model_sha256"],
                           plan.feasible(spec["budget"]), label)

    thermal_cert = certify(thermal, "thermal")
    if hard is None:
        assert not thermal_cert.certified
        try:
            Manager(thermal_cert)
        except ValueError as exc:
            assert str(exc) == "No initial certified backup"
            return dict(status="blocked_at_initialisation", executed_steps=0, reason=str(exc)), None
        raise AssertionError("Uncertified schedule was admitted")

    initial = certify(hard, "hard")
    manager = Manager(initial)
    if not thermal_cert.certified:
        assert not manager.replace(thermal_cert)
        assert manager.events[-1]["reason"] == "certificate_failed"
    steps = set(round(t / b.DT) for t in meta["boundaries_s"])
    witness = np.empty_like(hard.actions)
    for step in range(len(witness)):
        if step in steps:
            assert not manager.replace(None)
            event = manager.events[-1]
            assert event["reason"] == "planner_unavailable"
            assert event["backup_before"] == event["backup_after"] == initial.digest()
        witness[step] = manager.next_action()
    np.testing.assert_array_equal(witness, hard.actions)
    replayed = replay_witness(hard, witness, reference)
    assert replayed["budget_pass"]
    return dict(status="completed", executed_steps=len(witness), events=manager.events,
                replay=replayed), witness


def run(archive, source, output, workers):
    initialize(archive, source)
    native, b, _, prior, _, _, _ = CONTEXT
    metadata = native.active[-1]
    parameters = native.active[6]
    tasks = prior.catalogue_tasks(native.PENG)
    rows = {}
    started = perf_counter()
    print("Frozen protocol", LOCK, "budget", parameters["budget"], metadata["peak_current_A"], flush=True)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(archive, source)) as pool:
        futures = {pool.submit(generate, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            candidate = rows[task] = future.result()
            status = candidate["reason"] if isinstance(candidate, dict) else "screened"
            print(f"{len(rows)}/{len(tasks)} {task}: {status} ({perf_counter() - started:.0f} s)", flush=True)
    screened = [(task, rows[task]) for task in tasks if not isinstance(rows[task], dict)]
    original = [(task, item) for task, item in screened if task[0] == "original"]
    ref, reference = min(((task, item) for task, item in original
                          if item.service[0, 2] > 0 > item.service[1, 2]),
                         key=lambda row: b.tracking_key(row[1]))
    original_result, _ = native.assess_pool(original, reference, parameters)
    pooled, (thermal_row, _, hard_row) = native.assess_pool(screened, reference, parameters)
    thermal = thermal_row[1]
    hard = hard_row[1] if hard_row else None
    event_result, executed = dropout(thermal, hard, reference)
    audit = replay_witness(thermal, thermal.actions, reference)
    catalogue = []
    for task in tasks:
        item = rows[task]
        if isinstance(item, dict):
            catalogue.append(dict(name=task, completed=False, **item))
        else:
            catalogue.append(dict(name=task, completed=True,
                                  service_matched=b.common_service(item, reference, native.SERVICE, native.SERVICE),
                                  **b.summarize_plan(item, parameters["budget"], reference)))
    result = dict(**metadata, attempted=len(tasks), screened=len(screened), parameters=parameters,
                  fixed_reference=ref, original=original_result, pooled=pooled, thermal_replay=audit,
                  dropout=event_result, catalogue=catalogue)
    output.mkdir(exist_ok=False)
    prior.save_json(output / "result.json", result)
    np.savez_compressed(output / "witness_actions.npz", thermal=thermal.actions,
                        **({"executed": executed} if executed is not None else {}))
    print("Decision:", pooled["decision"], "and dropout", event_result["status"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.archive.resolve(), args.source.resolve(), args.output.resolve(), args.workers)

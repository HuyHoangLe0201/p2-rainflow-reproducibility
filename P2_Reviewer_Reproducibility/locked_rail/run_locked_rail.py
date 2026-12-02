"""Run the source-time FCH2Rail protocol sealed before the test catalogue."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


LOCK = "fafe601e9660502c3bf063c4fda2a0a2d7ba031d6f956a716f5b1d685469bf34"


def initialize(archive, protocol_file):
    global context
    protocol_bytes = protocol_file.read_bytes()
    assert sha256(protocol_bytes).hexdigest() == LOCK
    spec = json.loads(protocol_bytes)
    module = archive / "DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(archive), str(module)]
    import fch_native as native
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    from mission_rf_public_rail import SOURCE_NAME
    from peng_ete_benchmark import KERNEL_SHA256, add_ete
    from stored_manager import Certificate, StoredManager

    assert spec["step_s"] == b.DT and spec["compression"] == 1
    assert spec["original_weights"] == [list(row) for row in b.WEIGHTS]
    assert spec["Peng"] == {name: list(setting) for name, setting in native.PENG.items()}
    assert spec["work_tolerance"] == spec["phase_rms_relative_tolerance"] == native.SERVICE
    assert spec["phase_rms_additive_A"] == .05
    assert spec["whole_duty_and_phase_rms_limit_A"] == 92.4
    assert spec["cold_start_C"] == 40.
    source = archive / "P2_PublicRail_FCH2Rail_20261122" / SOURCE_NAME
    prior = json.loads((source.parent / "results.json").read_bytes())
    source_digest = sha256(source.read_bytes()).hexdigest()
    assert source_digest == prior["input_trajectory_sha256"]

    first, last = spec["source_s"]
    data = np.loadtxt(source, delimiter=",", skiprows=1)
    time, distance, speed, power = data[first:last + 1].T
    assert np.array_equal(time, np.arange(first, last + 1))
    assert speed[0] == speed[-1] == power[0] == power[-1] == 0
    assert np.all(speed[-60:] == 0) and np.all(power[-60:] == 0)
    assert data[last + 1, 2] > 0 and np.any(speed > 0)

    map_spec = spec["mapping"]
    dev_0, dev_1 = map_spec["development_window_s"]
    dev = data[dev_0:dev_1 + 1]
    assert np.array_equal(dev[:, 0], np.arange(dev_0, dev_1 + 1))
    np.testing.assert_array_equal(
        [map_spec["traction_power_W"], map_spec["braking_power_magnitude_W"],
         map_spec["speed_m_s"]],
        [dev[:, 3].max(), -dev[:, 3].min(), dev[:, 2].max()])
    steps = round((last - first) / b.DT)
    grid = np.arange(steps) * b.DT
    wheel = np.interp(grid, time - first, power)
    velocity = np.interp(grid, time - first, speed)
    pulling = wheel >= 0.
    idle = (wheel == 0.) & (velocity == 0.)
    speed_unit = velocity / map_spec["speed_m_s"]
    power_unit = np.where(pulling, wheel / map_spec["traction_power_W"],
                          -wheel / map_spec["braking_power_magnitude_W"])
    limits = map_spec["clip_normalized_inputs"]
    peak = np.where(pulling, map_spec["traction_crest_A"], map_spec["braking_crest_A"])
    traction_m, regen_m = map_spec["traction_modulation"], map_spec["braking_modulation"]
    speed_ratio = np.clip(speed_unit, *limits)
    modulation = np.where(idle, 0., np.where(pulling, traction_m[0], regen_m[0])
                          + np.where(pulling, traction_m[1], regen_m[1]) * speed_ratio)
    pf = np.where(idle, 1., np.where(pulling, map_spec["traction_power_factor"],
                                     map_spec["braking_power_factor"]))
    freq_low, freq_span = map_spec["electrical_frequency_Hz"]
    profile = np.column_stack((peak * np.clip(power_unit, *limits), modulation, pf,
                               freq_low + freq_span * speed_ratio))
    phases = np.where(idle, 2, np.where(pulling, 0, 1)).astype(np.int64)
    phase_samples = np.bincount(phases, minlength=3)
    assert phases[-1] == 2 and np.all(phase_samples > 0)

    # The archived kernel changes row at multiples of 10 s. Repeat each of
    # the first two rows to implement the declared 60 s and 120 s boundaries.
    boundary_1, boundary_2 = spec["original_boundaries_s"]
    assert boundary_1 * 2 == boundary_2 and boundary_1 % 10 == 0
    assert spec["dropout_s"] == spec["original_boundaries_s"]
    simulate_recorded = duration.simulate_recorded

    def scheduled_weights(profile_in, weights, *model, **options):
        expanded = np.repeat(weights, (boundary_1 // 10, (boundary_2 - boundary_1) // 10, 1),
                             axis=0)
        return simulate_recorded(profile_in, expanded, *model, **options)

    duration.simulate_recorded = scheduled_weights
    core_path = module / "core_recorded.py"
    kernel = core_path.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(kernel).hexdigest() == KERNEL_SHA256
    ref_mse, ref_rf = spec["soft_normalisers"]
    freeze = dict(budget=spec["budget_per_device"], penalty_weight=spec["soft_penalty_weight"],
                  soft_MSE_reference_A2=ref_mse, soft_RF_reference=ref_rf)
    model_paths = [module / name for name in (
        "core.py", "core_recorded.py", "run_campaign.py", "mission_rf_replay.py",
        "viability_helpers.py", "stored_manager.py", "mission_rf_glm_followup.py")]
    model_paths += [archive / "peng_ete_benchmark.py", Path(__file__).resolve()]
    model_bytes = b"".join(path.read_bytes().replace(b"\r\n", b"\n") for path in model_paths)
    metadata = dict(source_s=[first, last], source_sha256=source_digest,
                    steps=steps, duration_s=last - first, step_s=b.DT, compression=1,
                    distance_m=float(distance[-1] - distance[0]),
                    source_motion_interval_s=[float(time[speed > 0][0]),
                                              float(time[speed > 0][-1])],
                    phase_steps=dict(zip(b.REGIMES, phase_samples.tolist())),
                    traction_power_clipped_steps=int(np.count_nonzero(pulling & (power_unit > 1))),
                    braking_power_clipped_steps=int(np.count_nonzero(~pulling & (power_unit > 1))),
                    speed_clipped_steps=int(np.count_nonzero(speed_unit > 1)),
                    model_sha256=sha256(model_bytes + protocol_bytes).hexdigest(),
                    profile_sha256=b.array_digest(profile))
    tables = b.model()
    native.active = (b, duration, None, profile, phases, tables, freeze,
                     add_ete(kernel.decode("utf-8")), metadata)
    context = native, b, duration, Certificate, StoredManager, spec


def generate(task):
    return context[0].generate(task)


def check_replay(plan, actions, reference, require_budget):
    native, b, duration, _, _, spec = context
    _, _, _, profile, phases, tables, _, _, _ = native.active
    block = round(spec["dropout_s"][0] / b.DT)
    n, failure, service, limits, ledger, snap, _, history = b.replay(
        profile, phases, actions, *tables, b.DT, block, True)
    assert n == len(profile) and not failure
    terminal = duration.terminal_check(snap, *tables[:2])
    assert terminal["pass_terminal"]
    charges = b.FACTOR * duration.cooldown_damage(snap)
    np.testing.assert_array_equal(charges, plan.damage)
    np.testing.assert_array_equal(service, plan.service)
    replayed = duration.DurationPlan(plan.policy, actions, service, limits,
                                     b.FACTOR * snap[12], charges, terminal)
    assert b.common_service(replayed, reference, native.SERVICE, native.SERVICE)
    if require_budget:
        assert replayed.feasible(spec["budget_per_device"])

    weakest = int(np.argmax(charges))
    check = b.FACTOR * b.reference(np.append(history[:, weakest], 40.), 4.8) / 40.**4.8
    np.testing.assert_allclose(check, charges[weakest], rtol=2e-10, atol=1e-12)
    # Use sampled settled RF at initialisation, both commitments, and the end.
    # Leave intermediate 180/240 s snapshots out of the decision domain.
    settled = b.FACTOR * np.vstack((ledger[:3], snap[12]))
    increment = np.diff(settled, axis=0)
    reserve = charges - settled
    assert np.all(increment >= 0) and np.all(reserve >= -1e-12)
    np.testing.assert_allclose(reserve[:-1], increment + reserve[1:], rtol=2e-13, atol=2e-13)
    return dict(steps=n, thermal_and_electrical_pass=True, terminal_pass=True,
                service_pass=True, budget_pass=bool(np.all(charges <= spec["budget_per_device"])),
                RF_per_device=charges.tolist(), limiting_device=weakest + 1,
                independent_RF=float(check), independent_RF_abs_error=float(abs(check - charges[weakest])),
                peak_bound_C=float(limits[0]), actions_sha256=b.array_digest(actions),
                ledger=[dict(step=k, settled=row.tolist(), remaining=remaining.tolist())
                        for k, row, remaining in zip([0, block, block * 2, n], settled, reserve)])


def dropout_test(hard, thermal, reference, metadata):
    _, b, _, Certificate, StoredManager, spec = context
    budget = spec["budget_per_device"]
    if thermal is None:
        raise RuntimeError("No service-matched thermal reference for the prespecified benchmark.")

    def certificate(plan, label):
        return Certificate(plan.actions, metadata["profile_sha256"], metadata["model_sha256"],
                           plan.feasible(budget), label)

    thermal_cert = certificate(thermal, "thermal")
    if hard is None:
        assert not thermal_cert.certified
        try:
            StoredManager(thermal_cert)
        except ValueError as error:
            assert str(error) == "No initial certified backup"
            return dict(status="blocked_at_initialisation", reason=str(error), executed_steps=0), None
        raise AssertionError("Manager admitted a schedule without a certificate.")

    backup = certificate(hard, "selected_budget_feasible_backup")
    manager = StoredManager(backup)
    if not thermal_cert.certified:
        assert not manager.replace(thermal_cert)
        assert manager.events[-1]["reason"] == "certificate_failed"
        assert manager.events[-1]["backup_before"] == manager.events[-1]["backup_after"]
    steps = set(round(t / b.DT) for t in spec["dropout_s"])
    executed = np.empty_like(hard.actions)
    for k in range(len(executed)):
        if k in steps:
            assert not manager.replace(None)
            event = manager.events[-1]
            assert event["reason"] == "planner_unavailable"
            assert event["backup_before"] == event["backup_after"] == backup.digest()
        executed[k] = manager.next_action()
    np.testing.assert_array_equal(executed, hard.actions)
    assert manager.position == len(executed)
    replay = check_replay(hard, executed, reference, require_budget=True)
    return dict(status="completed", executed_steps=len(executed), events=manager.events,
                replay=replay), executed


def run(archive, protocol_file, output, workers):
    initialize(archive, protocol_file)
    native, b, _, _, _, spec = context
    _, _, _, _, _, _, freeze, _, metadata = native.active
    tasks = [("original", indices) for indices in product(range(len(b.WEIGHTS)), repeat=b.BLOCKS)]
    tasks += [("Peng", setting) for setting in native.PENG]
    completed = {}
    start = perf_counter()
    print("Locked protocol", LOCK, "on", metadata["source_s"], "with", len(tasks), "entries", flush=True)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(archive, protocol_file)) as pool:
        pending = {pool.submit(generate, task): task for task in tasks}
        for future in as_completed(pending):
            task = pending[future]
            plan = completed[task] = future.result()
            state = plan["reason"] if isinstance(plan, dict) else "screened"
            print(f"{len(completed)}/{len(tasks)} {task} {state} ({perf_counter()-start:.0f} s)", flush=True)
    screened = [(task, completed[task]) for task in tasks if not isinstance(completed[task], dict)]
    original = [(task, plan) for task, plan in screened if task[0] == "original"]
    reference_name, reference = min(
        ((task, plan) for task, plan in original if plan.service[0, 2] > 0 > plan.service[1, 2]),
        key=lambda row: b.tracking_key(row[1]))
    original_result, _ = native.assess_pool(original, reference, freeze)
    pooled_result, (thermal_row, _, hard_row) = native.assess_pool(screened, reference, freeze)
    thermal = thermal_row[1] if thermal_row else None
    hard = hard_row[1] if hard_row else None
    fallback, executed = dropout_test(hard, thermal, reference, metadata)
    thermal_replay = check_replay(thermal, thermal.actions, reference, require_budget=False)

    rows = []
    for task in tasks:
        plan = completed[task]
        if isinstance(plan, dict):
            rows.append(dict(name=task, completed=False, **plan))
        else:
            rows.append(dict(name=task, completed=True,
                             service_matched=b.common_service(plan, reference, native.SERVICE, native.SERVICE),
                             **b.summarize_plan(plan, freeze["budget"], reference)))
    result = dict(protocol_sha256=LOCK, **metadata, frozen_parameters=freeze,
                  attempted=len(tasks), screened=len(screened), original=original_result,
                  pooled=pooled_result, fixed_service_reference=reference_name,
                  dropout=fallback, thermal_replay=thermal_replay, catalogue=rows)
    output.mkdir(exist_ok=False)
    np.savez_compressed(output / "witness_actions.npz", thermal=thermal.actions,
                        **({"executed": executed} if executed is not None else {}))
    (output / "locked_rail_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print("Locked decision", pooled_result["decision"], "fallback", fallback["status"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.archive.resolve(), args.protocol.resolve(), args.output.resolve(), args.workers)

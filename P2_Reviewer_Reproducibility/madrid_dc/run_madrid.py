"""Compare an observed braking duty and the benchmark at the inverter DC link."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


LOCK = "4a8a8f7f7229013b675405b23b10479773eb6cda16116fa7d758718a2e9343e5"


def match_braking(plan, reference, rms_fraction=.005, work_fraction=.005):
    """Use the shared service check on the present phases of this braking duty."""
    steps = reference.service[:, 0]
    assert steps[0] == 0 and np.all(steps[1:] > 0)
    candidate_rms = np.sqrt(plan.service[1:, 1] / steps[1:])
    reference_rms = np.sqrt(reference.service[1:, 1] / steps[1:])
    work, work_ref = plan.service[1, 2], reference.service[1, 2]
    return bool(np.array_equal(plan.service[:, 0], steps)
                and np.all(candidate_rms <= np.minimum(92.4, (1 + rms_fraction) * reference_rms + .05))
                and work < 0 and abs(work - work_ref) <= work_fraction * abs(work_ref))


def summarize(plan, budget, baseline):
    _, b, _, _, _, _, _ = CONTEXT
    service = {}
    for j, label in enumerate(b.REGIMES[1:], start=1):
        n, sse, work, ref_work = plan.service[j]
        anchor_work = baseline.service[j, 2]
        service[label] = dict(steps=int(n), rms_A=float(np.sqrt(sse / n)), work_J=float(work),
                              reference_work_J=float(ref_work),
                              work_change_percent=(float(100 * (work-anchor_work) /
                                                         abs(anchor_work)) if j == 1 else None))
    return dict(policy=list(plan.policy), actions_sha256=b.array_digest(plan.actions),
                rms_A=float(np.sqrt(plan.mse)), service=service, peak_bound_C=float(plan.limits[0]),
                RF_per_device=plan.damage.tolist(), RF_max=plan.worst_damage,
                budget_pass=plan.feasible(budget), terminal=plan.terminal)


def initialize(archive, source):
    global CONTEXT
    protocol = (source / "madrid_protocol.json").read_bytes()
    assert sha256(protocol).hexdigest() == LOCK
    spec = json.loads(protocol)
    trace = source / "madrid-fig6-trace.csv"
    assert sha256(trace.read_bytes()).hexdigest() == spec["digitised_trace_sha256"]
    t, vf, current, ir, sampled_power = np.loadtxt(trace, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(vf * (current-ir), sampled_power, rtol=1e-8, atol=2e-6)
    assert t[0] == 0. and t[-1] == spec["duration_s"]
    assert np.allclose(np.diff(t), spec["trace_sample_s"])
    s = archive / "DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(archive), str(s), str(archive / "locked_rail"),
                   str(archive / "rail_transfer"), str(archive / "metro_measurement")]
    import fch_native as native
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    import run_metro as manager
    import run_transfer as prior
    from core_recorded import simulate_recorded
    from peng_ete_benchmark import KERNEL_SHA256, add_ete
    from stored_manager import Certificate, StoredManager

    ref = archive / "rail_transfer"
    budget_lock = prior.load_budget(ref / "development/budget_lock.json", ref / "development/result.json")
    assert budget_lock["budget"] == spec["budget"]
    assert budget_lock["development_sha256"] == spec["development_sha256"]
    transfer = json.loads((ref / "transfer_protocol.json").read_bytes())
    duration.WEIGHTS = tuple(tuple(row) for row in transfer["weights"])
    t1, t2 = spec["boundaries_and_lost_updates_s"]
    assert t1 % 10 == t2 % 10 == 0

    def repeated_weights(profile, weights, *tables, **settings):
        expanded = np.repeat(weights, (t1 // 10, (t2 - t1) // 10, 1), axis=0)
        return simulate_recorded(profile, expanded, *tables, **settings)

    D = spec["duration_s"]
    timeline = np.arange(round((D + spec["additional_rest_s"]) / b.DT)) * b.DT
    measured = np.interp(timeline, t, sampled_power, right=0.)
    taper_s = spec["end_taper_s"]
    taper = np.clip(timeline / taper_s, 0, 1) * np.clip((D-timeline) / taper_s, 0, 1)
    requested = np.minimum(measured, 0.) * taper / spec["inverter_equivalents"]
    braking = timeline < D
    modulation = np.where(braking, spec["modulation"], 0.)
    pf = np.where(braking, spec["regeneration_power_factor"], 1.)
    frequency = np.where(braking, spec["electrical_frequency_Hz"], spec["rest_frequency_Hz"])
    base = spec["modulation"] * spec["model_dc_V"] / np.sqrt(3)
    peak = -2 * requested / (3 * base * abs(spec["regeneration_power_factor"]))
    assert peak.max() < 600 and spec["model_dc_V"] == 1800
    profile = np.column_stack((peak, modulation, pf, frequency))
    phases = np.where(braking, 1, 2).astype(np.int64)

    duration.simulate_recorded = repeated_weights
    b.common_service = match_braking
    b.summarize_plan = summarize
    kernel = (s / "core_recorded.py").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(kernel).hexdigest() == KERNEL_SHA256
    freeze = dict(budget=spec["budget"], penalty_weight=1.,
                  soft_MSE_reference_A2=958.01509303036, soft_RF_reference=6.908540936915)
    sources = [s/name for name in ("core.py", "core_recorded.py", "mission_rf_replay.py",
                                   "viability_helpers.py", "stored_manager.py", "mission_rf_glm_followup.py")]
    sources += [archive/"peng_ete_benchmark.py", archive/"metro_measurement/run_metro.py",
                Path(__file__).resolve()]
    model_bytes = protocol + b"".join(file.read_bytes().replace(b"\r\n", b"\n") for file in sources)
    metadata = dict(protocol_sha256=LOCK, trace_sha256=spec["digitised_trace_sha256"],
                    model_sha256=sha256(model_bytes).hexdigest(), profile_sha256=b.array_digest(profile),
                    dt_s=b.DT, steps=len(profile), recorded_braking_s=D,
                    boundaries_s=[t1,t2], measured_dc_energy_kWh=float(-np.trapezoid(sampled_power,t)/3.6e6),
                    source_braking_energy_kWh=spec["source_braking_energy_kWh"],
                    replay_target_dc_energy_kWh_per_inverter=float(-requested.sum()*b.DT/3.6e6),
                    crest_A=float(peak.max()))
    native.active = (b, duration, None, profile, phases, b.model(), freeze, add_ete(kernel.decode()), metadata)
    manager.CONTEXT = native, b, duration, prior, Certificate, StoredManager, spec
    CONTEXT = native, b, duration, prior, manager, simulate_recorded, spec


def generate(task):
    return CONTEXT[0].generate(task)


def port_energy(sequence):
    native, b, _, _, _, simulate, spec = CONTEXT
    _, _, _, profile, _, tables, _, _, meta = native.active
    n = len(sequence)
    metrics, _, trace, _, _, _, _ = simulate(profile, np.zeros((1,3)), *tables, trace_stride=1,
                                               forced_actions=sequence.astype(np.int64))
    assert trace.shape[0] == n and int(metrics[12]) == n and not metrics[14]
    from core import STATES

    # The ideal pole voltages use the pre-step midpoint imbalance. The current
    # midpoint is integrated across the held switching state. The voltage
    # before conduction drops already accounts for their contribution.
    post = trace[:, 1:4]
    midpoint = (post + np.vstack((np.zeros((1,3)), post[:-1]))) / 2
    delta = np.r_[0., trace[:-1, 7]]
    levels = STATES[sequence]
    ideal_poles = 900. * levels + .5 * delta[:, None] * np.abs(levels)
    bridge = float(np.einsum("ij,ij->", ideal_poles, midpoint) * b.DT)
    switching = float(metrics[8])
    simulated = -(bridge + switching) * spec["inverter_equivalents"] / 3.6e6
    measured = meta["measured_dc_energy_kWh"]
    return dict(steps=n, bridge_exchange_J=bridge, switching_loss_J=switching,
                reconstructed_energy_kWh=simulated,
                difference_from_digitised_percent=100 * (simulated/measured - 1),
                difference_from_source_table_percent=100 * (simulated/spec["source_braking_energy_kWh"] - 1))


def run(archive, source, output, workers):
    initialize(archive, source)
    native, b, _, prior, manager, _, _ = CONTEXT
    metadata = native.active[-1]
    freeze = native.active[6]
    tasks = prior.catalogue_tasks(native.PENG)
    rows = {}
    start = perf_counter()
    print("Locked protocol", LOCK, "B", freeze["budget"], "peak", metadata["crest_A"], flush=True)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(archive, source)) as pool:
        futures = {pool.submit(generate, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            row = rows[task] = future.result()
            status = row["reason"] if isinstance(row, dict) else "screened"
            print(f"{len(rows)}/{len(tasks)} {task}: {status} ({perf_counter()-start:.0f} s)",
                  flush=True)
    screened = [(task, rows[task]) for task in tasks if not isinstance(rows[task], dict)]
    original = [(task, row) for task, row in screened if task[0] == "original"]
    ref_name, reference = min(((task, row) for task, row in original if row.service[1,2] < 0),
                              key=lambda item: b.tracking_key(item[1]))
    before, _ = native.assess_pool(original, reference, freeze)
    pooled, (therm_row, _, hard_row) = native.assess_pool(screened, reference, freeze)
    therm = therm_row[1]
    hard = hard_row[1] if hard_row else None
    events, executed = manager.dropout(therm, hard, reference)
    audit = {"thermal": port_energy(therm.actions)}
    if executed is not None:
        audit["executed"] = audit["thermal"] if np.array_equal(therm.actions, executed) else port_energy(executed)
    rows_saved = []
    for task in tasks:
        row = rows[task]
        if isinstance(row, dict):
            rows_saved.append(dict(name=task, completed=False, **row))
        else:
            rows_saved.append(dict(name=task, completed=True, service_matched=match_braking(row, reference),
                                   **summarize(row, freeze["budget"], reference)))
    output.mkdir(exist_ok=False)
    prior.save_json(output/"result.json", dict(**metadata, attempted=len(tasks), screened=len(screened),
                    fixed_reference=ref_name, parameters=freeze, original=before, pooled=pooled,
                    dropout=events, dc_checks=audit, catalogue=rows_saved))
    np.savez_compressed(output/"witness_actions.npz", thermal=therm.actions,
                        **({"executed": executed} if executed is not None else {}))
    print(pooled["decision"], events["status"], audit, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.archive.resolve(), args.source.resolve(), args.output.resolve(), args.workers)

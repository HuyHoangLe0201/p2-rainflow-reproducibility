"""Extract plot ordinates from the archived measured-current switching witnesses."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def collect(archive):
    joint = archive / "joint_schedule"
    bench = archive / "phase_current"
    sys.path[:0] = [str(bench), str(archive / "figures")]
    from collect_mission_curves import instrument, read_verified
    import run_phase_pair as pair

    inputs = joint / "replay"
    result_path = inputs / "result.json"
    result = json.loads(result_path.read_bytes())
    lock = bench / "replay/budget-lock.json"
    pair.initialise(archive, "holdout", bench / "replay/development/result.json", lock)
    _, frozen, _, profile, phases, tables, duration, base, _, _ = pair.context
    assert frozen["budget"] == result["budget"]
    baseline = json.loads((bench / "replay/holdout/result.json").read_bytes())
    assert base.array_digest(profile) == baseline["profile_sha256"]
    engine = archive / "DeCuong_4Bai/P2_sim/mission_rf_replay.py"
    source_sha = "0edf42d76ee03746dc84fc29660f97e13d9d57223cd7e6f4234bf2baa91588e3"
    replay = instrument(read_verified(engine, source_sha).decode("utf-8"))
    window_steps = round(0.1 / base.DT)
    assert len(profile) % window_steps == 0 and window_steps * base.DT == 0.1
    edges = np.arange(0, len(profile) + 1, window_steps) * base.DT
    observed = dict(result_sha256=digest(result_path), profile_sha256=base.array_digest(profile),
                    replay_source_sha256=source_sha, time_s=edges.tolist(),
                    operating_phases_s=((np.flatnonzero(np.diff(phases)) + 1) * base.DT).tolist(),
                    budget=result["budget"], selectors={})

    witness = inputs / "witness_actions.npz"
    with np.load(witness, allow_pickle=False) as actions:
        common_prefix = actions["primary_thermal"][:base.BLOCK_STEPS]
        for name, row in result["primary"]["picks"].items():
            sequence = actions[f"primary_{name}"]
            assert base.array_digest(sequence) == row["action_sha256"]
            np.testing.assert_array_equal(sequence[:base.BLOCK_STEPS], common_prefix)
            n, fail, service, limits, ledger, snap, _, _, windows = replay(
                profile, phases, sequence, *tables, base.DT, base.BLOCK_STEPS, False, window_steps)
            assert n == len(profile) and fail == 0 and duration.terminal_check(snap, *tables[:2])["pass_terminal"]
            charge = base.FACTOR * duration.cooldown_damage(snap)
            np.testing.assert_array_equal(charge, row["RF_devices"])
            np.testing.assert_allclose(np.sqrt(service[0, 1]/service[0, 0]), row["traction_RMS_A"], rtol=2e-13)
            np.testing.assert_allclose(service[0, 2], row["traction_work_J"], rtol=2e-13)
            np.testing.assert_allclose(windows[:, 0].sum(), service[:, 1].sum(), rtol=2e-13)
            assert np.max(windows[:, 1]) == limits[0] == row["peak_C"]
            settled = base.FACTOR * np.r_[0, windows[:, 2]]
            stride = base.BLOCK_STEPS // window_steps
            np.testing.assert_allclose(settled[::stride], base.FACTOR * ledger.max(axis=1), rtol=2e-13)
            np.testing.assert_array_equal(settled[-1], base.FACTOR * np.max(snap[12]))
            assert np.all(np.diff(settled) >= 0) and charge.max() >= settled[-1]
            assert (charge.max() <= observed["budget"]) == (name != "thermal")
            observed["selectors"][name] = dict(
                action_sha256=row["action_sha256"], temperature_bound_C=windows[:, 1].tolist(),
                settled_charge=settled.tolist(), terminal_charge=charge.max())
            first_crossing = next((t for t, v in zip(edges, settled) if v > observed["budget"]), None)
            print(f"{name:7} peak {limits[0]:.6f} C, settled {settled[-1]:.6f}, "
                  f"terminal {charge.max():.6f}, first sampled crossing {first_crossing}", flush=True)
    return observed


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = collect(args.archive.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

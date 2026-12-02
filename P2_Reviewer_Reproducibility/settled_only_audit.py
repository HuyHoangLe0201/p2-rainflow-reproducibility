"""Compare terminal RF accounting with a settled-only check on the same catalogue."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.archive.resolve()
    sys.path.insert(0, str(root / "DeCuong_4Bai/P2_sim"))
    import mission_rf_budget as model
    from mission_rf_boundary_scan import scan_profiles
    from mission_rf_fixed_validation import regimes_for

    case = "brake_+200bp"
    report = json.loads(
        (root / "output/research/P2_MissionRF_BoundaryScan_20261120/results.json").read_bytes()
    )
    profile, _ = scan_profiles()[case]
    assert model.array_digest(profile) == report["profiles"][case]["profile_sha256"]
    frozen = report["freeze"]["budget"]
    plans, failures = model.make_catalog(
        profile, regimes_for(profile), *model.model(), args.workers
    )
    stored = {tuple(p["policy"]): p for p in report["full"][case]["catalog"]}
    assert len(plans) == 27 and not failures and set(stored) == {p.policy for p in plans}
    for plan in plans:
        archived = stored[plan.policy]
        assert model.array_digest(plan.actions) == archived["actions_sha256"], plan.policy
        np.testing.assert_allclose(plan.damage, archived["RF_per_device"],
                                   rtol=2e-13, atol=2e-13)
        assert np.all(np.diff(plan.settled, axis=0) >= 0)
        assert np.all(plan.settled[-1] <= plan.damage + 2e-13)
    thermal = min((p for p in plans if p.service[0, 2] > 0 > p.service[1, 2]),
                  key=model.tracking_key)
    matched = [p for p in plans if model.common_service(p, thermal, .005, .005)]
    terminal = [p for p in matched if p.feasible(frozen)]
    settled = [p for p in matched if np.all(p.settled[-1] <= frozen)]

    def describe(p):
        limiting = int(np.argmax(p.damage))
        return dict(policy=p.policy, sha256=model.array_digest(p.actions),
                    max_settled=float(p.settled[-1].max()), max_terminal=p.worst_damage,
                    terminal_limiting_device_in_figure=limiting + 1,
                    settled_on_limiting_device=float(p.settled[-1, limiting]),
                    terminal_settlement_on_limiting_device=float(
                        p.damage[limiting] - p.settled[-1, limiting]))

    result = dict(
        case=case, budget=frozen, checked=len(plans), matched=len(matched),
        settled_only_admitted=len(settled), full_accounting_admitted=len(terminal),
        settled_only_unique=len({model.array_digest(p.actions) for p in settled}),
        full_accounting_unique=len({model.array_digest(p.actions) for p in terminal}),
        selected_settled_only=describe(min(settled, key=model.tracking_key)),
        selected_full=describe(min(terminal, key=model.tracking_key)),
        settled_only_false_admissions=[describe(p) for p in settled if not p.feasible(frozen)],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

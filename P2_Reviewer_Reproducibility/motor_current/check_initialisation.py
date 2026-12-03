"""Test stored-manager initialisation using the least-charge matched witness."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def check(archive,results):
    sys.path.insert(0,str(archive/"DeCuong_4Bai/P2_sim"))
    from stored_manager import Certificate, StoredManager

    report = json.loads((results/"result.json").read_bytes())
    assert report["decision"] == "refuse" and report["distinct_within"] == 0
    selected = report["picks"]["minimum"]
    with np.load(results/"witness_actions.npz",allow_pickle=False) as actions:
        witness = actions["minimum"]
        assert sha256(witness.tobytes()).hexdigest() == selected["actions_sha256"]
        certified = selected["budget_pass"]
        assert not certified and report["arithmetic"]["minimum"]["state"] == "over"
        candidate = Certificate(witness,report["profile_sha256"],report["protocol_sha256"],certified,"minimum")
        try:
            StoredManager(candidate)
        except ValueError as exc:
            assert str(exc) == "No initial certified backup"
            return dict(status="blocked_at_initialisation",reason=str(exc),executed_steps=0,
                        attempted_policy=selected["policy"],actions_sha256=selected["actions_sha256"])
        raise AssertionError("A budget-failing schedule started the duty")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    result = check(args.archive.resolve(),args.results.resolve())
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(result["status"],result["executed_steps"])

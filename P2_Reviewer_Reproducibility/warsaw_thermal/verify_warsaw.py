"""Check selection and the locked empirical case-charge budgets."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from warsaw import MODULES,read_input


def reference_count(series):
    """Independent four-point rainflow count for a finite record."""
    if len(series)<2:
        return 0.0
    unique=[series[0]]
    for val in series[1:]:
        if val!=unique[-1]:
            unique.append(val)
    turns=[unique[0]]
    for a,b,c in zip(unique,unique[1:],unique[2:]):
        if (b>a and b>c) or (b<a and b<c):
            turns.append(b)
    turns.append(unique[-1])
    stack,damage=[],0.0
    def weight(delta):
        return (delta/40)**4.8
    for point in turns:
        stack.append(point)
        while len(stack)>=3:
            previous=abs(stack[-3]-stack[-2])
            latest=abs(stack[-2]-stack[-1])
            if latest<previous:
                break
            if len(stack)==3:
                damage+=.5*weight(previous)
                del stack[0]
            else:
                damage+=weight(previous)
                del stack[-3:-1]
    return damage+.5*sum(weight(abs(y-x)) for x,y in zip(stack,stack[1:]))


def audit(raw_path,lock_path,folder):
    base=Path(__file__).parent
    frozen=(base/"warsaw_protocol.json").read_bytes()
    spec=json.loads(frozen)
    locked=json.loads(lock_path.read_bytes(),parse_float=D)
    recorded=json.loads((folder/"result.json").read_bytes(),parse_float=D)
    assert locked==recorded["locked"] and sha256(frozen).hexdigest()==locked["protocol_sha256"]
    assert spec["exponent"]==4.8 and spec["temperature_normalization_K"]==40
    raw=read_input(raw_path,spec)
    a,b,c=locked["source_bounds_s"]
    assert raw["bounds"].tolist()==[a,b,c]
    measured_budget=[reference_count(signal) for signal in raw["temp"][a:b+1].T]
    measured_held=[reference_count(signal) for signal in raw["temp"][b:c+1].T]
    np.testing.assert_allclose(measured_budget,np.array(locked["budget"],dtype=float),rtol=2e-13,atol=1e-14)
    np.testing.assert_allclose(measured_held,np.array(recorded["thermal_check"]["holdout"]["measured_charge"],dtype=float),
                               rtol=2e-13,atol=1e-14)
    modes=len(spec["clamped_carrier_fractions"])
    rows=recorded["catalogue"]
    assert [row["policy"] for row in rows]==[[0,j,k] for j,k in product(range(modes),repeat=2)]
    viable=[]
    def track(row):
        return row["mse"],max(row["peak_case_C"]),row["policy"]
    for row in rows:
        assert len(row["charge"])==len(MODULES)
        assert row["within_peak"]==all(y<=x for x,y in zip(locked["case_temperature_screen_C"],row["peak_case_C"],strict=True))
        assert row["within_budget"]==all(y<=x for x,y in zip(locked["budget"],row["charge"],strict=True))
        assert abs(max(y/x for x,y in zip(locked["budget"],row["charge"],strict=True))-row["max_budget_ratio"])<D("1e-12")
        if row["within_peak"]:
            viable.append(row)
    thermal=min(viable,key=track)
    assert thermal==recorded["selected"]["thermal"]
    matched=[row for row in viable if all(x<=D("1.005")*y for x,y in
             zip(row["rms_proxy"],thermal["rms_proxy"],strict=True)) and all(
             abs(x-y)<=D(".005")*abs(y) for x,y in zip(row["shaft_work_J"],thermal["shaft_work_J"],strict=True))]
    admissible=[row for row in matched if row["within_budget"]]
    assert len(viable)==recorded["case_peak_pass"] and len(rows)==recorded["attempted"]
    assert len(matched)==recorded["service_matched"] and len(admissible)==recorded["within_budget"]
    assert all(row["service_matched"]==(row in matched) for row in rows)
    if len(matched)==1:
        assert recorded["selected"]["soft"]==thermal
    result=recorded["decision"]
    if not admissible:
        assert result=="refuse" and recorded["dropout"]["executed_steps"]==0
        assert "hard" not in recorded["selected"]
    else:
        hard=min(admissible,key=track)
        assert hard==recorded["selected"]["hard"]
        assert result==("retain" if hard==thermal else "change")
    with np.load(folder/"actions.npz",allow_pickle=False) as actions:
        for tag,row in recorded["selected"].items():
            assert sha256(actions[tag].astype(np.int64).tobytes()).hexdigest()==row["hash"]
        assert ("executed" in actions.files)==bool(admissible)
    print(f"Verified {result}: {len(admissible)}/{len(matched)}, budget and observed RF independently recounted.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("lock",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    audit(args.raw,args.lock,args.output)

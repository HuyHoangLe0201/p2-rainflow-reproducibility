"""Independently check the frozen service, common catalogue, and witnesses."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_bytes(),parse_float=D)


def verify(baseline,folder):
    protocol_path=Path(__file__).parent/"protocol.json"
    protocol=load(protocol_path)
    old=load(baseline)
    r=load(folder/"result.json")
    assert sha256(baseline.read_bytes()).hexdigest()==protocol["baseline_result_sha256"]
    assert sha256(protocol_path.read_bytes()).hexdigest()==r["protocol_sha256"]
    assert old["budget"]==r["budget"]==D("158.20982272246928")
    ref=old["selected"]["thermal"]
    assert ref==r["reference"]
    rms,work=ref["traction_RMS_A"],ref["traction_work_J"]
    strict=min(D("92.4"),rms*D("1.005"))
    primary=min(D("92.4"),rms*D("1.005")+D(".05"))
    assert abs(primary-r["rms_limit_A"])<D("1e-12") and abs(strict-r["strict_limit_A"])<D("1e-12")
    catalogue=r["catalogue"]
    assert len(catalogue)==r["attempted"]==len({row["label"] for row in catalogue})
    assert r["old_attempted"]==len(old["catalogue"])
    for archived,row in zip(old["catalogue"],catalogue):
        assert row["stage"]=="original" and all(row[k]==val for k,val in archived.items())
    known={tuple(row["balance"]) for row in catalogue[:r["old_attempted"]] if "balance" in row}
    stages=[("grid",set(product(protocol["grid_balance"],repeat=2)))]
    for radius,step in zip(protocol["refinement_radii"],r["search_history"],strict=True):
        points={tuple(round(min(D("1.5"),max(D(0),v+d*radius)),6) for v,d in zip(centre,direction))
                for centre in step["centres"] for direction in protocol["neighbours"]}
        stages.append((step["stage"],points))
    for stage,points in stages:
        assert {tuple(row["balance"]) for row in catalogue if row["stage"]==stage}==points-known
        known.update(points)

    def tracking(row):
        return row["whole_RMS_A"],row["peak_C"],row["label"]

    def match(row,limit,work_target=work):
        return (row["completed"] and row["rest_max_A"]<=D(".49") and row["traction_work_J"]>0
                and abs(row["traction_work_J"]-work_target)<=D(".005")*abs(work_target)
                and row["traction_RMS_A"]<=limit)

    with np.load(folder/"witness_actions.npz",allow_pickle=False) as archive:
        first_prefixes=set()
        def check_witness(tag,row):
            actions=archive[tag]
            assert actions.shape==(175000,)
            assert sha256(actions.tobytes()).hexdigest()==row["action_sha256"]
            first_prefixes.add(sha256(actions[:50000].tobytes()).hexdigest())
            bounds=r["arithmetic"][tag]
            lo,hi=D(bounds["lower"]),D(bounds["upper"])
            assert lo<=row["RF_max"]<=hi
            assert bounds["state"]==("within" if hi<=r["budget"] else "over" if lo>r["budget"] else "unresolved")
            return bounds["state"]

        for kind,limit in (("primary",primary),("strict",strict)):
            matched=[row for row in catalogue if match(row,limit)]
            within=[row for row in matched if row["RF_max"]<=r["budget"]]
            info=r[kind]
            assert len(matched)==info["matched"] and len(within)==info["within"]
            assert len({row["action_sha256"] for row in matched})==info["distinct_matched"]
            assert len({row["action_sha256"] for row in within})==info["distinct_within"]
            field="service_matched" if kind=="primary" else "strict_service_matched"
            assert all(row[field]==(row in matched) for row in catalogue)
            thermal=min(matched,key=tracking)
            soft=min(matched,key=lambda row:(row["whole_RMS_A"]**2/D("958.01509303036")
                                             +row["RF_max"]/D("6.908540936915"),*tracking(row)))
            hard=min(within,key=tracking,default=None)
            selected=dict(thermal=thermal,soft=soft)
            if hard:
                selected["hard"]=hard
            decision=("refuse" if hard is None else "retain" if hard["action_sha256"]==thermal["action_sha256"] else "change")
            assert info["picks"]==selected and info["decision"]==decision
            states={row["action_sha256"]:check_witness(f"{kind}_{which}",row) for which,row in selected.items()}
            if kind=="primary":
                for row in within:
                    action=row["action_sha256"]
                    if action not in states:
                        states[action]=check_witness(f"primary_admissible_{row['label']}",row)
                    assert states[action]=="within"
            if decision=="change":
                assert r["arithmetic"][f"{kind}_thermal"]["state"]=="over"
                assert r["arithmetic"][f"{kind}_hard"]["state"]=="within"
            print(f"Verified {kind} {decision}: {info['distinct_within']}/{info['distinct_matched']} distinct.")
        assert len(first_prefixes)==1

    new_reference=r["primary"]["picks"]["thermal"]
    new_limit=min(D("92.4"),new_reference["traction_RMS_A"]*D("1.005")+D(".05"))
    rebased=[row for row in catalogue if match(row,new_limit,new_reference["traction_work_J"])]
    rebased_within=[row for row in rebased if row["RF_max"]<=r["budget"]]
    hard=min(rebased_within,key=tracking,default=None)
    assert r["expanded_reference_diagnostic"]=={
        "distinct_matched":len({row["action_sha256"] for row in rebased}),
        "distinct_within":len({row["action_sha256"] for row in rebased_within}),
        "hard":hard["label"] if hard else None,
    }
    print(f"Verified re-anchored comparison: {len(rebased_within)}/{len(rebased)} schedules.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    verify(args.baseline,args.results)

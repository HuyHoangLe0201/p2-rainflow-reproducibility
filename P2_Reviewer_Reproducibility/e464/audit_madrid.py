"""Check whether sampling or a single rheostat scale resolves the Fig. 7 discrepancy."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def audit(path):
    t,v,ic,ir,power = np.loadtxt(path, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(power,v*(ic-ir),rtol=1e-8,atol=2e-6)
    assert t[0] == 0 and t[-1] == 50 and len(t) == 251
    energy = lambda a: float(np.trapezoid(a,t)/3.6e6)
    flow, branch = energy(-v*ic), energy(v*ir)
    published_brake, published_dissipation = 3.17, 2.53
    factors = (published_dissipation/branch,(published_brake-flow)/branch)
    return dict(trace_sha256=sha256(path.read_bytes()).hexdigest(), source_doi="10.1016/j.measurement.2021.109793",
                table_braking_kWh=published_brake, table_dissipation_kWh=published_dissipation,
                table_balance_remainder_kWh=published_brake-published_dissipation,
                plot_cabinet_export_kWh=flow, plot_rheostat_kWh=branch, plot_braking_kWh=flow+branch,
                plot_braking_0p4s_kWh=float(-np.trapezoid(power[::2],t[::2])/3.6e6),
                plot_braking_double_rheostat_kWh=flow+2*branch,
                scale_for_dissipation=factors[0], scale_for_total_braking=factors[1],
                verdict="One rheostat scale cannot match both published integrals with the digitised cabinet trace fixed.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.trace),indent=2)+"\n", encoding="utf-8", newline="\n")

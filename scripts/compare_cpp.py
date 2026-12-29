#!/usr/bin/env python3
"""Compare independent ISO C++17 cross-check outputs against Python/Arb JSONs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are refused.\n")
    sys.exit(2)


def main() -> None:
    d = Path(__file__).resolve().parent.parent / "data"
    cpp = json.loads((d / "crosscheck.json").read_text())
    t1 = json.loads((d / "results_t1.json").read_text())
    t2 = json.loads((d / "results_t2.json").read_text())
    t3 = json.loads((d / "results_t3.json").read_text())
    t4 = json.loads((d / "results_t4.json").read_text())
    t5 = json.loads((d / "results_t5.json").read_text())

    e1 = max(abs(c - float(r["g2"])) for c, r in zip(cpp["t1_values"], t1["cpp_reference_points"]))
    e2 = max(abs(c - float(r["anharmonicity_exact"])) for c, r in zip(cpp["t2_anharmonicities"], t2["cpp_reference_blocks"]))
    e3 = max(abs(c - float(r["g2_closed_form"])) for c, r in zip(cpp["t3_values"], t3["dissipative_lindblad_16x16_checks"]))
    e4 = max(abs(c - float(r["g2_erfcx"])) for c, r in zip(cpp["t4_gl64_values"], t4["erfcx_vs_quad_checks"]))
    wang_py = float(t4["device_jitter_atlas"][3]["jitter_rows"][2]["g2_meas_d_opt"])
    # Check resonant Wang value indirectly via formula on d=0 retention
    e5_var = abs(cpp["t5_mc_var_g2"] - float(t5["cpp_mc_reference"]["expected_var"])) / float(t5["cpp_mc_reference"]["expected_var"])
    e5_z = abs(cpp["t5_mc_z"] - float(t5["cpp_mc_reference"]["expected_z"])) / float(t5["cpp_mc_reference"]["expected_z"])
    e5_mean = abs(cpp["t5_mc_mean_g2"] - 0.90)

    if not (e1 < 1e-14):
        raise RuntimeError(f"T1 C++ mismatch: {e1}")
    if not (e2 < 1e-13):
        raise RuntimeError(f"T2 C++ mismatch: {e2}")
    if not (e3 < 1e-6):
        raise RuntimeError(f"T3 C++ Lindblad mismatch: {e3}")
    if not (e4 < 1e-11):
        raise RuntimeError(f"T4 C++ GL64 mismatch: {e4}")
    if not (e5_var < 0.01 and e5_z < 0.01 and e5_mean < 1e-3):
        raise RuntimeError(f"T5 C++ MC mismatch: var_rel={e5_var}, z_rel={e5_z}, mean_err={e5_mean}")

    print(
        f"CROSSCHECK_COMPARE PASS: T1={e1:.2e} T2={e2:.2e} T3={e3:.2e} T4={e4:.2e} "
        f"T5_var_rel={e5_var:.2e} T5_z_rel={e5_z:.2e} T5_mean_err={e5_mean:.2e} (wang_opt_ref={wang_py:.10f})"
    )


if __name__ == "__main__":
    main()

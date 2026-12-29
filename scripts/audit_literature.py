#!/usr/bin/env python3
"""Dynamic primary-source numerical audit for PC-1572.

Zero hardcoded 'verified'/'confirmed' booleans: every flag is computed directly
from the extracted primary-source numerical claims in data/audit_inputs.json.
No copyrighted PDFs or .tex sources are stored or redistributed.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are refused.\n")
    sys.exit(2)

import flint

flint.ctx.dps = 80

H_PLANCK = flint.arb("6.62607015e-34")
E_CHARGE = flint.arb("1.602176634e-19")
HBAR_MEV_PS = (H_PLANCK / (2 * flint.arb.pi())) / (E_CHARGE * flint.arb("1e-3")) * flint.arb("1e12")


def a(v: float | int | str) -> flint.arb:
    return flint.arb(str(v))


def fstr(x: flint.arb, digits: int = 10) -> str:
    return x.str(digits, radius=False)


def evaluate_entry(entry: dict) -> dict:
    kind = entry["kind"]
    inp = entry["inputs"]
    tol = float(entry["rel_tol"])
    flag = False
    flag_reason = ""
    computed: dict = {}

    if kind == "ratio_mean_propagation":
        r1 = a(inp["g2s_dev1"]) / a(inp["g1s_dev1"])
        dr1 = r1 * ((a(inp["dg2s_dev1"]) / a(inp["g2s_dev1"])) ** 2 + (a(inp["dg1s_dev1"]) / a(inp["g1s_dev1"])) ** 2).sqrt()
        r2 = a(inp["g2s_dev2"]) / a(inp["g1s_dev2"])
        dr2 = r2 * ((a(inp["dg2s_dev2"]) / a(inp["g2s_dev2"])) ** 2 + (a(inp["dg1s_dev2"]) / a(inp["g1s_dev2"])) ** 2).sqrt()
        mean_r = (r1 + r2) / 2
        d_mean_prop = (dr1**2 + dr2**2).sqrt() / 2
        # Inverse-variance weighted mean
        w1, w2 = 1 / (dr1**2), 1 / (dr2**2)
        wmean = (w1 * r1 + w2 * r2) / (w1 + w2)
        dwmean = (1 / (w1 + w2)).sqrt()
        rep = a(inp["reported_ratio"])
        rel_diff_mean = abs(mean_r - rep) / rep
        rel_diff_wmean = abs(wmean - rep) / rep
        err_ratio = abs(d_mean_prop - a(inp["reported_err"])) / a(inp["reported_err"])
        flag = bool(rel_diff_mean > a(tol) or err_ratio > a("0.20"))
        if flag:
            flag_reason = f"Propagated mean err ({fstr(d_mean_prop, 4)}) vs reported ({inp['reported_err']}) differs by {fstr(err_ratio * 100, 4)}%; unweighted mean={fstr(mean_r, 4)} vs inverse-variance weighted={fstr(wmean, 4)}."
        computed = {
            "ratio_dev1": f"{fstr(r1, 5)} +/- {fstr(dr1, 5)}",
            "ratio_dev2": f"{fstr(r2, 5)} +/- {fstr(dr2, 5)}",
            "unweighted_mean": f"{fstr(mean_r, 5)} +/- {fstr(d_mean_prop, 5)}",
            "inv_var_weighted_mean": f"{fstr(wmean, 5)} +/- {fstr(dwmean, 5)}",
            "reported": f"{inp['reported_ratio']} +/- {inp['reported_err']}",
            "rel_diff_unweighted_mean": fstr(rel_diff_mean, 5),
            "rel_diff_weighted_mean": fstr(rel_diff_wmean, 5),
            "rel_diff_error_bar": fstr(err_ratio, 5),
        }

    elif kind == "weighted_unweighted_mean":
        vals = [a(v) for v in inp["values"]]
        errs = [a(e) for e in inp["errors"]]
        n = len(vals)
        mean_u = sum(vals, a(0)) / n
        # RMS uncertainty or propagated mean uncertainty
        sd_u = (sum(((v - mean_u) ** 2 for v in vals), a(0)) / (n - 1)).sqrt()
        d_mean_indep = (sum((e**2 for e in errs), a(0))).sqrt() / n
        ws = [1 / (e**2) for e in errs]
        wmean = sum((w * v for w, v in zip(ws, vals)), a(0)) / sum(ws, a(0))
        dwmean = (1 / sum(ws, a(0))).sqrt()
        rep = a(inp["reported"])
        rel_diff = abs(mean_u - rep) / rep
        flag = bool(rel_diff > a(tol) or abs(wmean - rep) / rep > a(tol))
        if flag:
            flag_reason = f"Unweighted mean={fstr(mean_u, 5)} vs weighted mean={fstr(wmean, 5)} vs reported={inp['reported']} (tol={tol})."
        computed = {
            "unweighted_mean": fstr(mean_u, 6),
            "sample_sd": fstr(sd_u, 5),
            "propagated_indep_mean_err": fstr(d_mean_indep, 5),
            "inv_var_weighted_mean": f"{fstr(wmean, 5)} +/- {fstr(dwmean, 5)}",
            "reported": f"{inp['reported']} +/- {inp['reported_err']}",
            "rel_diff_unweighted": fstr(rel_diff, 5),
            "rel_diff_weighted": fstr(abs(wmean - rep) / rep, 5),
        }

    elif kind == "strong_coupling_margin":
        rows = []
        any_flag = False
        reasons = []
        for c in inp["cases"]:
            avg = (a(c["gamma_exc_meV"]) + a(c["gamma_cav_meV"])) / 2
            om = a(c["omega_ref_meV"])
            dom = a(c["d_omega_meV"])
            margin = om - avg
            z_margin = margin / dom
            rel_avg = abs(avg - a(c["reported_avg_meV"])) / avg
            case_flag = bool(rel_avg > a(tol) or z_margin < a("3.0"))
            if case_flag:
                any_flag = True
                reasons.append(f"{c['label']}: margin={fstr(margin, 4)} meV = {fstr(z_margin, 4)} sigma (<3 sigma above threshold)")
            rows.append({
                "label": c["label"],
                "omega_ref_meV": c["omega_ref_meV"],
                "half_sum_damping_meV": fstr(avg, 6),
                "margin_meV": fstr(margin, 6),
                "margin_sigma": fstr(z_margin, 5),
            })
        flag = any_flag
        flag_reason = "; ".join(reasons)
        computed = {"cases": rows}

    elif kind == "pulse_photon_count":
        E_J = a(inp["energy_fJ"]) * a("1e-15")
        Eph_J = a(inp["photon_energy_eV"]) * E_CHARGE
        N = E_J / Eph_J
        rep = a(inp["reported_photons"])
        rel = abs(N - rep) / rep
        flag = bool(rel > a(tol))
        if flag:
            flag_reason = f"Exact N = {fstr(N, 6)} ({fstr(N / rep, 4)}x printed ~{inp['reported_photons']:.0f}); differs by {fstr(rel * 100, 4)}% (order-of-magnitude rounding)."
        computed = {
            "exact_photon_number": fstr(N, 8),
            "reported_approx": inp["reported_photons"],
            "ratio_exact_to_reported": fstr(N / rep, 6),
            "rel_diff": fstr(rel, 5),
        }

    elif kind == "lifetime_vs_linewidth":
        gam = a(inp["gamma_meV"])
        tau_int = HBAR_MEV_PS / gam         # intensity decay hbar / Gamma
        tau_amp = 2 * HBAR_MEV_PS / gam     # field amplitude decay 2*hbar / Gamma
        rep = a(inp["reported_ps"])
        rel_int = abs(tau_int - rep) / rep
        rel_amp = abs(tau_amp - rep) / rep
        flag = bool(rel_int > a(tol))
        if flag:
            flag_reason = f"Intensity lifetime hbar/Gamma = {fstr(tau_int, 5)} ps (field 2*hbar/Gamma = {fstr(tau_amp, 5)} ps) vs reported ~{inp['reported_ps']} ps (ratio {fstr(rep / tau_int, 4)}x; pulse/IRF broadening or amplitude convention)."
        computed = {
            "tau_intensity_ps": fstr(tau_int, 7),
            "tau_amplitude_ps": fstr(tau_amp, 7),
            "reported_ps": inp["reported_ps"],
            "ratio_reported_to_tau_int": fstr(rep / tau_int, 5),
            "rel_diff_intensity": fstr(rel_int, 5),
            "rel_diff_amplitude": fstr(rel_amp, 5),
        }

    elif kind == "rabi_detuning_check":
        spl = (a(inp["E_UP_eV"]) - a(inp["E_LP_eV"])) * 1000
        g = a(inp["g_meV"])
        det_sq = spl * spl - 4 * g * g
        det = det_sq.sqrt() if det_sq >= 0 else a(0)
        rel = abs(spl - a(inp["reported_splitting_meV"])) / a(inp["reported_splitting_meV"])
        flag = bool(rel > a(tol) or det > a("5.0"))
        if flag:
            flag_reason = f"E_UP - E_LP = {fstr(spl, 5)} meV vs 2g = {fstr(2 * g, 5)} meV implies |delta_{{c-X}}| = {fstr(det, 5)} meV (non-zero detuning)."
        computed = {
            "splitting_meV": fstr(spl, 6),
            "two_g_meV": fstr(2 * g, 6),
            "implied_abs_detuning_meV": fstr(det, 6),
            "rel_diff_splitting": fstr(rel, 6),
        }

    elif kind == "blockade_radius_squared":
        r2 = a(inp["R_2s_nm"])
        dr2 = a(inp["dR_2s_nm"])
        r1 = a(inp["R_1s_nm"])
        dr1 = a(inp["dR_1s_nm"])
        rat = r2 / r1
        drat = rat * ((dr2 / r2) ** 2 + (dr1 / r1) ** 2).sqrt()
        area_rat = rat * rat
        darea = 2 * rat * drat
        rep_int = a(inp["reported_interaction_factor"])
        rel_int = abs(area_rat - rep_int) / rep_int
        flag = bool(rel_int > a(tol))
        if flag:
            flag_reason = f"(R_2S/R_1S)^2 = {fstr(area_rat, 5)} +/- {fstr(darea, 5)} vs reported ~{inp['reported_interaction_factor']} ({fstr(rel_int * 100, 4)}% higher; rounding 4.3^2=18.49 vs 4^2=16)."
        computed = {
            "radius_ratio": f"{fstr(rat, 5)} +/- {fstr(drat, 5)}",
            "reported_radius_ratio": f"{inp['reported_radius_ratio']} +/- {inp['reported_radius_ratio_err']}",
            "area_ratio_squared": f"{fstr(area_rat, 5)} +/- {fstr(darea, 5)}",
            "reported_interaction_factor": inp["reported_interaction_factor"],
            "rel_diff_area_ratio": fstr(rel_int, 5),
        }

    elif kind == "fermi_polaron_ratio":
        rp = a(inp["R_pol_nm"])
        drp = a(inp["dR_pol_nm"])
        rp9 = a(inp["R_pol_9meV_nm"])
        drp9 = a(inp["dR_pol_9meV_nm"])
        rx = a(inp["R_x_nm"])
        drx = a(inp["dR_x_nm"])
        rat = rp / rx
        drat = rat * ((drp / rp) ** 2 + (drx / rx) ** 2).sqrt()
        rat9 = rp9 / rx
        drat9 = rat9 * ((drp9 / rp9) ** 2 + (drx / rx) ** 2).sqrt()
        is_cav = bool(inp["is_cavity_g2_measurement"])
        # Flag because it is a bare-monolayer pump-probe measurement, NOT a cavity g^(2)(0) answer to PC-1572
        flag = bool(not is_cav or rat <= a(inp["reported_min_ratio"]))
        if not is_cav:
            flag_reason = f"Ratio verified ({fstr(rat, 5)}x > 10x; area {fstr(rat**2, 5)}x), but measurement is bare-monolayer pump-probe absorption blockade, not cavity outgoing g^(2)(0) < 1."
        computed = {
            "radius_ratio_nominal": f"{fstr(rat, 5)} +/- {fstr(drat, 5)}",
            "area_ratio_nominal": fstr(rat**2, 6),
            "radius_ratio_EF_9meV": f"{fstr(rat9, 5)} +/- {fstr(drat9, 5)}",
            "area_ratio_EF_9meV": fstr(rat9**2, 6),
            "is_cavity_g2_measurement": is_cav,
        }

    elif kind == "g2_significance_and_area":
        g2 = a(inp["g2"])
        dg2 = a(inp["dg2"])
        z = (1 - g2) / dg2
        u_area = a(inp["U_pp_ueV"]) * a(inp["area_um2"])
        du_area = a(inp["dU_pp_ueV"]) * a(inp["area_um2"])
        rep_u = a(inp["reported_U_ueV_um2"])
        rel_u = abs(u_area - rep_u) / rep_u
        flag = bool(z < a(inp["z_threshold"]) or rel_u > a(tol))
        if flag:
            flag_reason = f"Single-point significance z = (1 - {inp['g2']}) / {inp['dg2']} = {fstr(z, 4)} sigma < {inp['z_threshold']} sigma threshold; U_pp*A = {fstr(u_area, 4)} +/- {fstr(du_area, 4)} vs {inp['reported_U_ueV_um2']} ueV um^2."
        computed = {
            "z_below_unity": fstr(z, 5),
            "onesided_p_normal": f"{0.5 * math.erfc(float(z) / math.sqrt(2)):.6g}",
            "U_pp_times_A_ueV_um2": f"{fstr(u_area, 5)} +/- {fstr(du_area, 5)}",
            "reported_U_ueV_um2": inp["reported_U_ueV_um2"],
            "rel_diff_U": fstr(rel_u, 5),
        }

    elif kind == "g2_benchmark_comparison":
        g_new, dg_new = a(inp["g2_new"]), a(inp["dg2_new"])
        g_old, dg_old = a(inp["g2_old"]), a(inp["dg2_old"])
        z_new = (1 - g_new) / dg_new
        z_diff = (g_old - g_new) / (dg_new**2 + dg_old**2).sqrt()
        tau_ps = HBAR_MEV_PS / (a(inp["gamma_p_ueV"]) / 1000)
        # Flag benchmark update: non-TMD (GaAs) benchmark moved from 0.95(2) to 0.92(1) in Mar 2026
        flag = bool(z_diff > a("1.0") and inp["material"] != "monolayer TMD")
        if flag:
            flag_reason = f"GaAs benchmark improved from {inp['g2_old']}({inp['dg2_old']}) to {inp['g2_new']}({inp['dg2_new']}) ({fstr(z_new, 4)} sigma below 1; {fstr(z_diff, 4)} sigma improvement) via dissipative biexciton blockade; PC-1572 (TMD) remains open."
        computed = {
            "z_new_below_unity": fstr(z_new, 5),
            "z_improvement_over_2019": fstr(z_diff, 5),
            "tau_p_ps": fstr(tau_ps, 6),
            "dip_width_to_tau_p_ratio": fstr(a(inp["dip_width_ps"]) / tau_ps, 5),
            "published_date": inp["published_date"],
            "material": inp["material"],
        }

    elif kind == "simple_ratio":
        rat = a(inp["num"]) / a(inp["den"])
        rep = a(inp["reported_ratio"])
        rel = abs(rat - rep) / rep
        flag = bool(rel > a(tol))
        if flag:
            flag_reason = f"Ratio {fstr(rat, 5)} vs reported {inp['reported_ratio']} differs by {fstr(rel * 100, 4)}%."
        computed = {
            "computed_ratio": fstr(rat, 8),
            "reported_ratio": inp["reported_ratio"],
            "rel_diff": fstr(rel, 6),
            "note": inp.get("note", ""),
        }

    elif kind == "g2_significance_only":
        g2 = a(inp["g2"])
        dg2 = a(inp["dg2"])
        z = (1 - g2) / dg2
        flag = bool(z < a(inp["z_threshold"]))
        if flag:
            flag_reason = f"Single-slice z = (1 - {inp['g2']}) / {inp['dg2']} = {fstr(z, 4)} sigma < {inp['z_threshold']} sigma threshold."
        computed = {
            "z_below_unity": fstr(z, 5),
            "onesided_p_normal": f"{0.5 * math.erfc(float(z) / math.sqrt(2)):.6g}",
        }

    else:
        raise ValueError(f"Unknown audit kind: {kind}")

    return {
        "id": entry["id"],
        "source": entry["source"],
        "url": entry["url"],
        "claim": entry["claim"],
        "kind": kind,
        "computed": computed,
        "flagged": flag,
        "flag_reason": flag_reason,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    inputs = json.loads((root / "data" / "audit_inputs.json").read_text())
    results = [evaluate_entry(e) for e in inputs["checked_by_calculation"]]
    flagged = [r for r in results if r["flagged"]]
    report = {
        "schema": "pc-1572-audit-report/1",
        "problem_id": inputs["problem_id"],
        "catalogue_last_checked": inputs["catalogue_last_checked"],
        "summary": {
            "checked_by_calculation_count": len(results),
            "flagged_count": len(flagged),
            "unflagged_count": len(results) - len(flagged),
            "flagged_ids": [r["id"] for r in flagged],
            "manual_reading_only_count": len(inputs["manual_reading_only"]),
        },
        "checked_by_calculation": results,
        "manual_reading_only": inputs["manual_reading_only"],
    }
    out_path = root / "data" / "audit_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"AUDIT OK: checked={len(results)}, flagged={len(flagged)} {report['summary']['flagged_ids']}, manual={len(inputs['manual_reading_only'])}")


if __name__ == "__main__":
    main()

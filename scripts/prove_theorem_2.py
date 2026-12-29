#!/usr/bin/env python3
"""Theorem 2: Two-mechanism discrimination between Coulomb exchange (Kerr),
phase-space filling saturation (PSF), excitation-induced dephasing (EID), and
exact N=1,2 coupled exciton-photon / saturable-trion block diagonalization.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are refused.\n")
    sys.exit(2)

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80


def arb_str(x: flint.arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t2.json"

    # ------------------------------------------------------------------
    # 1. Exact Hopfield projection of exchange (g_XX) and PSF saturation (g_s)
    #    H = w_c c^dag c + w_x x^dag x + g(c^dag x + x^dag c)
    #        + (g_XX / 2) x^dag x^dag x x
    #        - (g_s / 2) (c^dag x^dag x x + x^dag x^dag x c)
    #    Lower polariton: p = C c - X x  =>  c = C p + X u,  x = -X p + C u
    #    with C, X > 0 real (so <p|g(c^dag x + x^dag c)|p> = -2 g C X < 0)
    # ------------------------------------------------------------------
    C, X, g_xx, g_s = sp.symbols("C X g_xx g_s", positive=True)
    c_op = C
    x_op = -X
    # Coefficient of (p^dag p^dag p p) / 2 is U_LP
    u_xx_proj = sp.simplify(g_xx * x_op**4)
    u_sat_proj = sp.simplify(-g_s * (c_op * x_op**3 + x_op**3 * c_op))
    assert u_xx_proj == g_xx * X**4
    assert u_sat_proj == 2 * g_s * X**3 * C, f"Unexpected PSF coeff: {u_sat_proj}"

    # Verify with x = |X|^2 in (0, 1), C^2 = 1 - x, linewidth gamma(x) = kappa*(1 + (r-1)*x)
    x = sp.Symbol("x", positive=True)
    r = sp.Symbol("r", positive=True)  # r = gamma_X / kappa
    f_xx = x**2 / (1 + (r - 1) * x)
    f_sat = 2 * x ** sp.Rational(3, 2) * (1 - x) ** sp.Rational(1, 2) / (1 + (r - 1) * x)

    # Constant-linewidth (r = 1) optima
    df_sat_r1 = sp.simplify(sp.diff(f_sat.subs(r, 1), x))
    x_opt_r1 = [s for s in sp.solve(df_sat_r1, x) if s.is_real and 0 < s < 1]
    assert x_opt_r1 == [sp.Rational(3, 4)], f"Expected x=3/4, got {x_opt_r1}"
    max_sat_r1 = sp.simplify(f_sat.subs({r: 1, x: sp.Rational(3, 4)}))
    assert sp.simplify(max_sat_r1 - 3 * sp.sqrt(3) / 8) == 0, f"Got {max_sat_r1}"
    # Check x^{3/2}(1-x)^{1/2} = 3*sqrt(3)/16 (and factor of 2 gives 3*sqrt(3)/8)
    assert sp.simplify(max_sat_r1 / 2 - 3 * sp.sqrt(3) / 16) == 0

    # Derivative of f_xx for all r > 0 and x in (0,1): numerator = x * (2 + (r-1)*x) > 0
    df_xx = sp.factor(sp.diff(f_xx, x))
    num_xx = sp.expand(sp.numer(df_xx))
    assert sp.simplify(num_xx - x * (2 + (r - 1) * x)) == 0
    # At x in (0,1) and r > 0: 2 + (r-1)*x = 2 - x + r*x > 1 > 0 always!
    for rv in [sp.Rational(1, 10), sp.Integer(1), sp.Integer(10), sp.Integer(100)]:
        for xv in [sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(9, 10)]:
            assert df_xx.subs({r: rv, x: xv}) > 0

    # Exact interior optimum of f_sat(x; r) for general r > 0!
    # d/dx ln f_sat = 3/(2x) - 1/(2(1-x)) - (r-1)/(1+(r-1)x) = 0
    log_deriv = sp.together(sp.Rational(3, 2) / x - sp.Rational(1, 2) / (1 - x) - (r - 1) / (1 + (r - 1) * x))
    poly_num = sp.expand(sp.numer(log_deriv))
    # Should be quadratic in x: (3 - 4x)(1 + (r-1)x) - 2x(1-x)(r-1) = 3 + (r-5)x - 2(r-1)x^2
    assert sp.simplify(poly_num - (3 + (r - 5) * x - 2 * (r - 1) * x**2)) == 0, f"poly={poly_num}"
    # Exact closed-form root valid smoothly across r=1: 6 / (5 - r + sqrt(r^2 + 14*r + 1))
    # Wait check discriminant: (r-5)^2 + 24(r-1) = r^2 - 10r + 25 + 24r - 24 = r^2 + 14r + 1!
    x_star_r = 6 / (5 - r + sp.sqrt(r**2 + 14 * r + 1))
    assert sp.simplify(poly_num.subs(x, x_star_r)) == 0, "x_star_r is not an exact root!"
    assert sp.simplify(x_star_r.subs(r, 1) - sp.Rational(3, 4)) == 0
    assert sp.limit(x_star_r, r, sp.oo) == sp.Rational(1, 2), "High gamma_X/kappa limit should be 1/2"
    # Wait check limit! As r -> inf: (5-r + r + 7) = 12, so 6/12 = 1/2!
    assert sp.limit(x_star_r, r, 0) == 1, "Zero exciton loss limit should be 1"

    # ------------------------------------------------------------------
    # 2. Exact EID non-Hermitian eigenvalue & Exceptional-Point theorem
    #    From Wang et al. PRL 136, 146901 (2026) / arXiv:2411.16635 Eq.
    #    E_pm = (E_X + E_c)/2 - i(gamma_X + gamma_c)/4 +/- sqrt(g^2 + (delta - i(gamma_c - gamma_X)/2)^2 / 4)
    # ------------------------------------------------------------------
    g_sym, gc, gx, del_sym = sp.symbols("g gamma_c gamma_X delta", real=True, positive=True)
    del_r = sp.Symbol("delta_r", real=True)
    sqrt_arg = g_sym**2 + (del_r - sp.I * (gc - gx) / 2) ** 2 / 4
    E_lp_zero_del = -sp.I * (gx + gc) / 4 - sp.sqrt(g_sym**2 - (gx - gc) ** 2 / 16)
    E_up_zero_del = -sp.I * (gx + gc) / 4 + sp.sqrt(g_sym**2 - (gx - gc) ** 2 / 16)
    # Exceptional point at delta = 0: gx - gc = 4*g
    ep_cond = sp.solve(sp.Eq(g_sym**2 - (gx - gc) ** 2 / 16, 0), gx)
    assert gc + 4 * g_sym in ep_cond
    # Opposite-sign shift theorem: for gc < gx < gc + 4g, Re(E_LP) INCREASES (blueshift) and Re(E_UP) DECREASES (redshift)
    # relative to balanced splitting -g and +g!
    dgx = sp.diff(E_lp_zero_del, gx)
    # Re(d E_LP / d gx) = (gx - gc) / (16 * sqrt(g^2 - (gx-gc)^2/16)) > 0 for gx > gc
    assert sp.simplify(dgx.subs(gx, gc)) == -sp.I / 4
    d2_re_lp = sp.simplify(sp.re(sp.diff(E_lp_zero_del, gx, 2)).subs(gx, gc))
    d2_re_up = sp.simplify(sp.re(sp.diff(E_up_zero_del, gx, 2)).subs(gx, gc))
    assert d2_re_lp == 1 / (16 * g_sym) and d2_re_up == -1 / (16 * g_sym), (d2_re_lp, d2_re_up)
    # Compare pure EID shift with Wang et al. 2026 numbers (g = 16.8 meV, gamma_c = 1.4 meV, gamma_X = 1.0 -> 68.6 meV)
    eid_rows = []
    g_w = flint.arb("16.8")
    gc_w = flint.arb("1.4")
    ep_diff_w = 4 * g_w
    ep_gx_w = gc_w + ep_diff_w
    assert abs(ep_diff_w - flint.arb("67.2")) < flint.arb("1e-20")
    assert abs(ep_gx_w - flint.arb("68.6")) < flint.arb("1e-20")
    for gx_s in ["1.0", "5.0", "10.0", "20.0", "40.0", "60.0", "68.6"]:
        gx_a = flint.arb(gx_s)
        disc = g_w * g_w - (gx_a - gc_w) ** 2 / 16
        at_ep = bool(disc.contains(0))
        if at_ep:
            rabi_half = flint.arb(0)
            shift_lp = g_w
            shift_up = -g_w
            lw_lp = (gx_a + gc_w) / 2
            ep_flag = False
        elif disc > 0:
            rabi_half = disc.sqrt()
            shift_lp = g_w - rabi_half  # blueshift of LP (positive)
            shift_up = rabi_half - g_w  # redshift of UP (negative)
            lw_lp = (gx_a + gc_w) / 2
            ep_flag = False
        else:
            rabi_half = flint.arb(0)
            shift_lp = g_w
            shift_up = -g_w
            lw_lp = (gx_a + gc_w) / 2 - (-disc).sqrt() * 2
            ep_flag = True
        eid_rows.append({
            "gamma_X_meV": float(gx_s),
            "rabi_splitting_meV": arb_str(2 * rabi_half, 14),
            "LP_shift_meV": arb_str(shift_lp, 14),
            "UP_shift_meV": arb_str(shift_up, 14),
            "LP_FWHM_meV": arb_str(lw_lp, 14),
            "at_EP": at_ep,
            "past_EP": ep_flag,
        })

    # ------------------------------------------------------------------
    # 3. Exact N=1 and N=2 block diagonalization (exciton-photon dimer +
    #    optional trion saturation factor f_sat(n_X) = sqrt(1 - (n_X-1)/N_s))
    #    Following Kyriienko, Krizhanovskii & Shelykh, PRL 125, 197402 (2020)
    # ------------------------------------------------------------------
    def exact_n1_n2_anharmonicity(
        delta_val: float,
        g_val: float,
        gxx_val: float,
        gs_val: float,
        Ns_val: float | None = None,
    ) -> dict:
        """Diagonalize exact 2x2 (N=1) and 3x3 (N=2) Hermitian blocks in 80-dps mpmath."""
        dv = mp.mpf(str(delta_val))
        gv = mp.mpf(str(g_val))
        gxx = mp.mpf(str(gxx_val))
        gs = mp.mpf(str(gs_val))
        # N = 1 basis: |1,0>, |0,1> (c, x)
        H1 = mp.matrix([[dv, gv], [gv, 0]])
        evals1, evecs1 = mp.eigh(H1)
        E_lp1 = evals1[0]
        # N = 2 basis: |2,0>, |1,1>, |0,2>
        # Off-diag <2,0|H|1,1> = sqrt(2) * g
        # Off-diag <1,1|H|0,2>:
        #   For H_s = -(g_s/2)(c^dag x^dag x x + h.c.), <1,1|H_s|0,2> = -(sqrt(2)/2) g_s,
        #   so g_12 = g - g_s / 2 (matches U_sat = 2 g_s X^3 C identically!).
        #   For Kyriienko saturable boson coupling: <1,1|c^dag b_T|0,2> = sqrt(2) * g * sqrt(1 - 1/Ns).
        if Ns_val is not None:
            Ns_m = mp.mpf(str(Ns_val))
            g_12 = gv * mp.sqrt(1 - mp.mpf(1) / Ns_m)
        else:
            g_12 = gv - gs / 2
        H2 = mp.matrix([
            [2 * dv, mp.sqrt(2) * gv, 0],
            [mp.sqrt(2) * gv, dv, mp.sqrt(2) * g_12],
            [0, mp.sqrt(2) * g_12, gxx],
        ])
        evals2, _ = mp.eigh(H2)
        E_lp2 = evals2[0]
        anh = E_lp2 - 2 * E_lp1
        # First-order Hopfield perturbation
        # LP eigenvector from H1:
        C_lp = abs(evecs1[0, 0])
        X_lp = abs(evecs1[1, 0])
        x_frac = X_lp * X_lp
        gs_eff = gs if Ns_val is None else 2 * gv * (1 - mp.sqrt(1 - mp.mpf(1) / mp.mpf(str(Ns_val))))
        anh_pert = gxx * x_frac**2 + 2 * gs_eff * X_lp**3 * C_lp
        return {
            "delta": delta_val,
            "g": g_val,
            "g_xx": gxx_val,
            "g_s": gs_val,
            "N_s": Ns_val,
            "x_frac": mp.nstr(x_frac, 14),
            "E_lp1": mp.nstr(E_lp1, 18),
            "E_lp2": mp.nstr(E_lp2, 18),
            "anharmonicity_exact": mp.nstr(anh, 18),
            "anharmonicity_pert": mp.nstr(anh_pert, 18),
            "rel_diff_exact_vs_pert": mp.nstr(abs(anh - anh_pert) / abs(anh_pert) if anh_pert != 0 else 0, 10),
        }

    block_checks = [
        exact_n1_n2_anharmonicity(0.0, 10.0, 0.05, 0.0),      # pure Kerr, perturbative
        exact_n1_n2_anharmonicity(0.0, 10.0, 0.0, 0.05),      # pure PSF, perturbative
        exact_n1_n2_anharmonicity(0.0, 10.0, 0.05, 0.05),     # mixed Kerr + PSF
        exact_n1_n2_anharmonicity(11.547005383792515, 10.0, 0.0, 0.05),  # x=3/4 PSF optimum! (delta = 2g/sqrt(3))
        exact_n1_n2_anharmonicity(0.0, 10.0, 2.0, 0.0),       # strong Kerr, non-perturbative
        exact_n1_n2_anharmonicity(0.0, 10.0, 0.0, 0.0, Ns_val=100.0),  # Kyriienko trion N_s=100
        exact_n1_n2_anharmonicity(0.0, 10.0, 0.0, 0.0, Ns_val=20.0),   # Kyriienko trion N_s=20
        exact_n1_n2_anharmonicity(0.0, 10.0, 0.0, 0.0, Ns_val=2.0),    # Extreme few-electron saturation
    ]
    # Verify perturbative accuracy in weak-coupling regime (< 1%)
    assert mp.mpf(block_checks[0]["rel_diff_exact_vs_pert"]) < mp.mpf("1e-2")
    assert mp.mpf(block_checks[1]["rel_diff_exact_vs_pert"]) < mp.mpf("1e-2")
    # Verify Wang 2026 actual detuning from E_UP=1.666, E_LP=1.631, g=16.8 meV
    spl_w = flint.arb("35.0")
    g_w = flint.arb("16.8")
    delta_w = (spl_w * spl_w - 4 * g_w * g_w).sqrt()
    x_wang = (flint.arb(1) + delta_w / spl_w) / 2  # if delta > 0 (red-detuned exciton)

    # Hopfield optimum table over r = gamma_X / kappa
    r_grid = ["0.1", "0.25", "0.5", "1.0", "2.0", "5.0", "10.0", "20.0", "50.0", "100.0"]
    hopfield_table = []
    for rs in r_grid:
        ra = flint.arb(rs)
        xs = 6 / (5 - ra + (ra * ra + 14 * ra + 1).sqrt())
        f_sat_opt = 2 * (xs**3 * (1 - xs)).sqrt() / (1 + (ra - 1) * xs)
        f_xx_at_xs = xs * xs / (1 + (ra - 1) * xs)
        f_sat_at_half = 2 * flint.arb("0.25") / (1 + (ra - 1) / 2)
        gain = f_sat_opt / f_sat_at_half
        delta_over_omega = (2 * xs - 1) / (4 * xs * (1 - xs)).sqrt()
        hopfield_table.append({
            "r_gammaX_over_kappa": float(rs),
            "x_opt_sat": arb_str(xs, 16),
            "delta_over_OmegaR_at_x_opt": arb_str(delta_over_omega, 14),
            "f_sat_opt": arb_str(f_sat_opt, 16),
            "f_sat_at_x_half": arb_str(f_sat_at_half, 16),
            "gain_over_zero_detuning": arb_str(gain, 12),
            "f_xx_at_x_opt": arb_str(f_xx_at_xs, 16),
        })

    # Assert exact x_opt monotonicity: strictly decreasing in r
    xopts = [flint.arb(row["x_opt_sat"]) for row in hopfield_table]
    assert all(xopts[i] > xopts[i + 1] for i in range(len(xopts) - 1))

    # Reference points for C++17 Jacobi eigensolver cross-check
    cpp_refs = []
    for blk in [block_checks[0], block_checks[2], block_checks[4], block_checks[5]]:
        cpp_refs.append({
            "delta": blk["delta"],
            "g": blk["g"],
            "g_xx": blk["g_xx"],
            "g_s": blk["g_s"],
            "N_s": blk["N_s"] if blk["N_s"] is not None else -1.0,
            "E_lp1": blk["E_lp1"],
            "E_lp2": blk["E_lp2"],
            "anharmonicity_exact": blk["anharmonicity_exact"],
        })

    # Note: verify exact PSF vs Kerr factor at x=0.5 (delta=0): both give 0.25*g_xx vs 0.5*g_s!
    assert sp.simplify(u_xx_proj.subs({X: 1 / sp.sqrt(2), C: 1 / sp.sqrt(2)}) - g_xx / 4) == 0
    assert sp.simplify(u_sat_proj.subs({X: 1 / sp.sqrt(2), C: 1 / sp.sqrt(2)}) - g_s / 2) == 0

    res = {
        "theorem": "T2_kerr_vs_psf_saturation_hopfield_and_eid",
        "symbolic": {
            "U_xx_LP": str(u_xx_proj),
            "U_sat_LP": str(u_sat_proj),
            "f_xx_over_gamma": str(f_xx),
            "f_sat_over_gamma": str(f_sat),
            "d_f_xx_dx": str(df_xx),
            "x_opt_sat_r1": "3/4",
            "max_f_sat_r1": str(max_sat_r1),
            "x_opt_sat_general_r": str(x_star_r),
            "lim_x_opt_r_to_inf": "1/2",
            "lim_x_opt_r_to_0": "1",
            "eid_exceptional_point": "gamma_X - gamma_c = 4*g",
            "d2_Re_ELP_dgammaX2_at_balanced": str(d2_re_lp),
            "d2_Re_EUP_dgammaX2_at_balanced": str(d2_re_up),
        },
        "hopfield_table": hopfield_table,
        "eid_wang2026_g_meV": arb_str(g_w, 12),
        "eid_wang2026_gamma_c_meV": arb_str(gc_w, 12),
        "eid_wang2026_ep_diff_meV": arb_str(ep_diff_w, 12),
        "eid_wang2026_ep_gamma_X_meV": arb_str(ep_gx_w, 12),
        "eid_wang2026_scan": eid_rows,
        "wang2026_inferred_detuning_meV": arb_str(delta_w, 12),
        "wang2026_inferred_x_if_pos_det": arb_str(x_wang, 12),
        "exact_n1_n2_blocks": block_checks,
        "cpp_reference_blocks": cpp_refs,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"T2 OK: x_opt(r=1)=3/4, x_opt(r=10)={hopfield_table[6]['x_opt_sat']}, EID EP diff=4g={arb_str(ep_diff_w, 6)} meV (gamma_X={arb_str(ep_gx_w, 6)} meV at gamma_c={arb_str(gc_w, 6)} meV), N2_strong_anh={block_checks[4]['anharmonicity_exact']}")


if __name__ == "__main__":
    main()

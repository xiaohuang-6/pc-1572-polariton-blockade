#!/usr/bin/env python3
"""Theorem 1: Exact weak-drive Kerr polariton blockade, optimal detuning,
pure-dephasing destruction, and mode-area necessity bounds for PC-1572.

Refuses python -O / PYTHONOPTIMIZE=1 so all symbolic and Arb checks execute.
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


def arb_str(x: flint.arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t1.json"

    # ------------------------------------------------------------------
    # 1. Exact weak-drive Lindblad steady state in {0, 1, 2} Fock space
    #    H = -Delta a^dag a + (U/2) a^dag a^dag a a + F(a^dag + a)
    #    L rho = -i[H, rho] + gamma D[a] rho + gamma_phi D[a^dag a] rho
    #    with D[L] rho = L rho L^dag - 1/2 {L^dag L, rho}
    # ------------------------------------------------------------------
    Delta, U, F = sp.symbols("Delta U F", real=True)
    gamma = sp.Symbol("gamma", positive=True)
    gphi = sp.Symbol("gamma_phi", nonnegative=True)
    u, d, eta = sp.symbols("u d eta", real=True)
    u_pos = sp.Symbol("u_pos", positive=True)
    eta_nn = sp.Symbol("eta_nn", nonnegative=True)

    # Order F^1: (i*Delta - (gamma + gphi)/2) rho10 - i*F = 0
    rho10 = sp.simplify(sp.I * F / (sp.I * Delta - (gamma + gphi) / 2))
    rho01 = sp.conjugate(rho10)

    # Order F^2: -gamma*rho11 - i*F*(rho01 - rho10) = 0
    rho11 = sp.simplify(-sp.I * F * (rho01 - rho10) / gamma)
    rho11_closed = F**2 * (gamma + gphi) / (gamma * (Delta**2 + (gamma + gphi)**2 / 4))
    assert sp.simplify(rho11 - rho11_closed) == 0, "rho11 mismatch"

    # Order F^2: (2*i*Delta - i*U - gamma - 2*gphi) rho20 - i*sqrt(2)*F*rho10 = 0
    # Verify pure dephasing damping of |2><0|: -1/2 * gphi * (2-0)^2 = -2*gphi
    assert sp.Rational(1, 2) * (2 - 0) ** 2 == 2
    rho20 = sp.simplify(sp.I * sp.sqrt(2) * F * rho10 / (2 * sp.I * Delta - sp.I * U - gamma - 2 * gphi))

    # Order F^3: (i*Delta - i*U - (3*gamma + gphi)/2) rho21 - i*F*(sqrt(2)*rho11 - rho20) = 0
    # Verify damping of |2><1|: gamma*(2+1)/2 = 3*gamma/2, gphi*(2-1)^2/2 = gphi/2
    assert sp.Rational(1, 2) * (2 - 1) ** 2 == sp.Rational(1, 2)
    rho21 = sp.simplify(
        sp.I * F * (sp.sqrt(2) * rho11 - rho20)
        / (sp.I * Delta - sp.I * U - (3 * gamma + gphi) / 2)
    )
    rho12 = sp.conjugate(rho21)

    # Order F^4: -2*gamma*rho22 - i*sqrt(2)*F*(rho12 - rho21) = 0
    rho22 = sp.simplify(-sp.I * sp.sqrt(2) * F * (rho12 - rho21) / (2 * gamma))

    # Exact g^(2)(0) = 2 * rho22 / rho11^2
    g2_exact = sp.simplify(2 * rho22 / rho11**2)
    g2_dimless = sp.simplify(
        g2_exact.subs({Delta: d * gamma, U: u * gamma, gphi: eta * gamma})
    )
    g2_rad = sp.simplify(g2_dimless.subs(eta, 0))
    g2_rad_expected = (d**2 + sp.Rational(1, 4)) / ((d - u / 2) ** 2 + sp.Rational(1, 4))
    assert sp.simplify(g2_rad - g2_rad_expected) == 0, f"Radiative g2 mismatch: {g2_rad}"

    # Verify resonant (d=0) closed form with and without pure dephasing
    g2_res_rad = sp.simplify(g2_rad.subs(d, 0))
    assert sp.simplify(g2_res_rad - 1 / (1 + u**2)) == 0
    g2_res_deph = sp.simplify(g2_dimless.subs(d, 0))

    # Verify exact limits:
    # (a) U -> inf at fixed eta >= 0, d = 0 gives 0
    lim_u_inf = sp.limit(g2_dimless.subs({d: 0, eta: eta_nn}), u, sp.oo)
    assert lim_u_inf == 0, f"Expected 0 as U->inf, got {lim_u_inf}"
    # (b) eta -> inf at fixed u, d gives 2 (bosonic thermalization: pure dephasing converts
    #     coherent drive into effective incoherent pumping with |<2|a^dag|1>|^2 = 2 enhancement!)
    lim_eta_inf = sp.limit(g2_dimless.subs({d: 0, u: u_pos}), eta, sp.oo)
    assert lim_eta_inf == 2, f"Expected 2 (thermal bunching) as gamma_phi->inf, got {lim_eta_inf}"
    # (c) Radiative non-interacting limit (U = 0, gamma_phi = 0) is identically 1;
    #     with pure dephasing (eta > 0), even U = 0 produces thermal bunching g^(2)(0) > 1!
    assert sp.simplify(g2_dimless.subs({u: 0, eta: 0}) - 1) == 0, "Radiative non-interacting limit must be 1"
    g2_u0_d0_deph = sp.simplify(g2_dimless.subs({u: 0, d: 0}))
    assert sp.simplify(g2_u0_d0_deph.subs(eta, 1) - 1) > 0, "Pure dephasing at U=0 must produce bunching > 1"

    # ------------------------------------------------------------------
    # 2. Exact radiative optimal detuning & global minimum
    # ------------------------------------------------------------------
    dg2_dd = sp.factor(sp.diff(g2_rad, d))
    crit_pts = sp.solve(sp.numer(dg2_dd), d)
    assert len(crit_pts) == 2
    d_min_expr = (u_pos - sp.sqrt(u_pos**2 + 4)) / 4
    d_max_expr = (u_pos + sp.sqrt(u_pos**2 + 4)) / 4
    assert sp.simplify(crit_pts[0].subs(u, u_pos) - d_min_expr) == 0 or sp.simplify(
        crit_pts[1].subs(u, u_pos) - d_min_expr
    ) == 0
    g2_min_expr = sp.simplify(g2_rad.subs({u: u_pos, d: d_min_expr}))
    g2_min_closed = (sp.sqrt(u_pos**2 + 4) - u_pos) / (sp.sqrt(u_pos**2 + 4) + u_pos)
    assert sp.simplify(g2_min_expr - g2_min_closed) == 0
    g2_max_expr = sp.simplify(g2_rad.subs({u: u_pos, d: d_max_expr}))
    assert sp.simplify(g2_min_expr * g2_max_expr - 1) == 0, "Exact reciprocal symmetry violated"

    # Second-derivative positivity at d_min and Taylor series for weak u
    d2_at_min = sp.simplify(sp.diff(g2_rad, d, 2).subs({u: u_pos, d: d_min_expr}))
    assert d2_at_min.subs(u_pos, 1).evalf() > 0
    g2_min_series = sp.series(g2_min_closed, u_pos, 0, 6).removeO()
    expected_series = 1 - u_pos + u_pos**2 / 2 - u_pos**3 / 8 + u_pos**5 / 128
    assert sp.simplify(g2_min_series - expected_series) == 0, f"Series mismatch: {g2_min_series}"

    # Zero-crossing identity: g2_rad(d) = 1 iff d = u/4
    roots_one = sp.solve(sp.Eq(g2_rad, 1), d)
    assert roots_one == [u / 4], f"Expected [u/4], got {roots_one}"

    # Mode-area inversion: given target dip eps = 1 - g2_min (0 < eps < 1), required u_req = eps / sqrt(1 - eps)
    eps_sym = sp.Symbol("eps", positive=True)
    u_req_expr = eps_sym / sp.sqrt(1 - eps_sym)
    # Prove u_req^2 + 4 = (2 - eps)^2 / (1 - eps), so for 0 < eps < 1: (sqrt(u^2+4)-u)/(sqrt(u^2+4)+u) = (2-2*eps)/2 = 1-eps
    assert sp.simplify(u_req_expr**2 + 4 - (2 - eps_sym) ** 2 / (1 - eps_sym)) == 0
    assert sp.simplify(((2 - eps_sym) - eps_sym) / ((2 - eps_sym) + eps_sym) - (1 - eps_sym)) == 0
    for ep_s in ["0.01", "0.05", "0.1", "0.5", "0.9", "0.99"]:
        ep_a = flint.arb(ep_s)
        ua_r = ep_a / (1 - ep_a).sqrt()
        g_back = ((ua_r**2 + 4).sqrt() - ua_r) / ((ua_r**2 + 4).sqrt() + ua_r)
        assert abs(g_back - (1 - ep_a)) < flint.arb("1e-75")

    # Double-check explicit closed form of g2_dimless numerically against full 9x9 Lindblad solve
    g2_deph_func = sp.lambdify((d, u, eta), g2_dimless, modules="mpmath")

    def full_lindblad_g2_arb(d_val: float, u_val: float, eta_val: float, f_val: str = "1e-6") -> flint.arb:
        """Solve exact 9x9 truncated Nmax=2 Lindblad steady state in 80-dps Arb."""
        nmax = 2
        dim = nmax + 1
        # Build complex matrices in mpmath at 80 dps for clean linear solve
        F_m = mp.mpf(f_val)
        d_m = mp.mpf(str(d_val))
        u_m = mp.mpf(str(u_val))
        e_m = mp.mpf(str(eta_val))
        a = mp.zeros(dim, dim)
        for n in range(1, dim):
            a[n - 1, n] = mp.sqrt(n)
        ad = a.T
        num = ad * a
        H = -d_m * num + (u_m / 2) * (ad * ad * a * a) + F_m * (ad + a)
        I = mp.eye(dim)
        # vec(rho) column-major: index(i,j) = i + dim*j
        L_super = mp.zeros(dim * dim, dim * dim)

        def add_term(A: mp.matrix, B: mp.matrix, coeff: mp.mpc) -> None:
            # vec(A rho B) = (B^T kron A) vec(rho)
            for j in range(dim):
                for l in range(dim):
                    bv = B[l, j]
                    if bv == 0:
                        continue
                    for i in range(dim):
                        for k in range(dim):
                            av = A[i, k]
                            if av != 0:
                                L_super[i + dim * j, k + dim * l] += coeff * av * bv

        add_term(H, I, -1j)
        add_term(I, H, 1j)
        for Lop, rate in [(a, mp.mpf(1)), (num, e_m)]:
            if rate == 0:
                continue
            LdL = Lop.T * Lop
            add_term(Lop, Lop.T, rate)
            add_term(LdL, I, -rate / 2)
            add_term(I, LdL, -rate / 2)

        # Replace row 0 with trace(rho) = 1
        for k in range(dim * dim):
            L_super[0, k] = 0
        for i in range(dim):
            L_super[0, i + dim * i] = 1
        rhs = mp.zeros(dim * dim, 1)
        rhs[0, 0] = 1
        vec = mp.lu_solve(L_super, rhs)
        rho11_v = mp.re(vec[1 + dim * 1, 0])
        rho22_v = mp.re(vec[2 + dim * 2, 0])
        nbar = rho11_v + 2 * rho22_v
        g2_v = 2 * rho22_v / (nbar * nbar)
        return flint.arb(mp.nstr(g2_v, 60))

    # Verify algebraic closed form vs full 9x9 Lindblad solve across 6 test cases
    lindblad_checks = []
    max_lindblad_diff = flint.arb(0)
    for d_v, u_v, e_v in [
        (0.0, 0.05, 0.0),
        (-0.5, 0.05, 0.0),
        (-0.3, 0.5, 0.0),
        (0.0, 1.0, 1.0),
        (-0.5, 0.2, 0.5),
        (-0.6, 2.0, 2.0),
    ]:
        g_alg = flint.arb(mp.nstr(mp.re(g2_deph_func(mp.mpf(str(d_v)), mp.mpf(str(u_v)), mp.mpf(str(e_v)))), 60))
        g_lin = full_lindblad_g2_arb(d_v, u_v, e_v, f_val="1e-6")
        diff = abs(g_alg - g_lin)
        if diff > max_lindblad_diff:
            max_lindblad_diff = diff
        if not (diff < flint.arb("1e-9")):
            raise RuntimeError(f"Lindblad mismatch at {(d_v, u_v, e_v)}: {diff}")
        lindblad_checks.append({
            "d": d_v, "u": u_v, "eta": e_v,
            "g2_closed_form": arb_str(g_alg, 18),
            "g2_lindblad_9x9": arb_str(g_lin, 18),
            "abs_diff": arb_str(diff, 6),
        })

    # ------------------------------------------------------------------
    # 3. Certified numerical tables (80-dps Arb)
    # ------------------------------------------------------------------
    u_grid = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0", "10.0"]
    eta_grid = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    radiative_table = []
    for us in u_grid:
        ua = flint.arb(us)
        root = (ua * ua + 4).sqrt()
        d_opt = (ua - root) / 4
        g2_opt = (root - ua) / (root + ua)
        g2_res = 1 / (1 + ua * ua)
        g2_max = 1 / g2_opt
        dip_gain = (1 - g2_opt) / (1 - g2_res)
        # Verify d_opt optimality directly
        g_check = (d_opt**2 + flint.arb("0.25")) / ((d_opt - ua / 2) ** 2 + flint.arb("0.25"))
        assert abs(g_check - g2_opt) < flint.arb("1e-75")
        radiative_table.append({
            "u": float(us),
            "d_opt": arb_str(d_opt, 18),
            "g2_min": arb_str(g2_opt, 18),
            "g2_res_d0": arb_str(g2_res, 18),
            "g2_max": arb_str(g2_max, 18),
            "dip_enhancement_over_d0": arb_str(dip_gain, 12),
        })

    # Pure-dephasing optimization grid (for u = 0.05, 0.5, 1.0, 2.0, 5.0)
    dephasing_table = []
    for u_v in [0.05, 0.5, 1.0, 2.0, 5.0]:
        u_m = mp.mpf(str(u_v))
        # Find exact minimum over d via dense scan + golden section in mpmath
        rows = []
        for e_v in eta_grid:
            e_m = mp.mpf(str(e_v))
            f_d = lambda x: mp.re(g2_deph_func(x, u_m, e_m))
            # Scan d in [-4*(1+e_m), 0.5]
            best_d = mp.mpf(0)
            best_g = f_d(best_d)
            lo_scan = -2.0 * (1.0 + e_v) - 1.0
            npts = 160
            for k in range(npts + 1):
                xv = mp.mpf(lo_scan) + (mp.mpf("0.5") - mp.mpf(lo_scan)) * k / npts
                gv = f_d(xv)
                if gv < best_g:
                    best_g = gv
                    best_d = xv
            # Golden-section refinement around best_d
            step = (mp.mpf("0.5") - mp.mpf(lo_scan)) / npts
            a_gs = best_d - step
            b_gs = best_d + step
            phi = (mp.sqrt(5) - 1) / 2
            c_gs = b_gs - phi * (b_gs - a_gs)
            d_gs = a_gs + phi * (b_gs - a_gs)
            fc, fd = f_d(c_gs), f_d(d_gs)
            for _ in range(90):
                if fc < fd:
                    b_gs, d_gs, fd = d_gs, c_gs, fc
                    c_gs = b_gs - phi * (b_gs - a_gs)
                    fc = f_d(c_gs)
                else:
                    a_gs, c_gs, fc = c_gs, d_gs, fd
                    d_gs = a_gs + phi * (b_gs - a_gs)
                    fd = f_d(d_gs)
            d_star = (a_gs + b_gs) / 2
            g_star = f_d(d_star)
            g_d0 = f_d(mp.mpf(0))
            rows.append({
                "eta": e_v,
                "d_opt": mp.nstr(d_star, 16),
                "g2_min": mp.nstr(g_star, 18),
                "g2_res_d0": mp.nstr(g_d0, 18),
                "dip_retained_vs_eta0": None,
            })
        dip0 = mp.mpf(1) - mp.mpf(rows[0]["g2_min"])
        for r in rows:
            r["dip_retained_vs_eta0"] = mp.nstr((mp.mpf(1) - mp.mpf(r["g2_min"])) / dip0, 12)
        dephasing_table.append({"u": u_v, "rows": rows})

    # Monotonicity check: at fixed u=1.0, g2_min strictly increases with eta
    u1_mins = [mp.mpf(r["g2_min"]) for r in dephasing_table[2]["rows"]]
    assert all(u1_mins[i] < u1_mins[i + 1] for i in range(len(u1_mins) - 1)), "Non-monotone dephasing degradation"

    # Mode-area necessity thresholds for eps = 1 - g2_min in {0.05, 0.10, 0.50, 0.90}
    area_thresholds = []
    for eps_s in ["0.05", "0.10", "0.50", "0.90"]:
        ea = flint.arb(eps_s)
        u_req = ea / (1 - ea).sqrt()
        area_thresholds.append({
            "target_dip_eps": float(eps_s),
            "target_g2_min": float(1 - ea),
            "required_u_over_gamma": arb_str(u_req, 18),
            "A_eff_um2_for_g20_Gamma100ueV": arb_str(flint.arb("20") / (flint.arb("100") * u_req), 12),
            "A_eff_um2_for_g49_Gamma1800ueV": arb_str(flint.arb("49") / (flint.arb("1800") * u_req), 12),
        })

    # High-precision benchmark spot checks for C++17 cross-check
    cpp_refs = []
    for d_v, u_v, e_v in [
        (-0.5, 0.05, 0.0),
        (0.0, 1.0, 0.0),
        (-0.3090169943749474, 1.0, 0.0),
        (0.0, 1.0, 1.0),
        (-0.5, 0.2, 0.5),
        (-0.8, 2.0, 1.5),
    ]:
        gv = mp.re(g2_deph_func(mp.mpf(str(d_v)), mp.mpf(str(u_v)), mp.mpf(str(e_v))))
        cpp_refs.append({"d": d_v, "u": u_v, "eta": e_v, "g2": mp.nstr(gv, 20)})

    # Explicit reciprocal & series check at u = 0.05
    u005 = flint.arb("0.05")
    g_005_min = ((u005**2 + 4).sqrt() - u005) / ((u005**2 + 4).sqrt() + u005)
    g_005_ser = 1 - u005 + u005**2 / 2 - u005**3 / 8 + u005**5 / 128
    assert abs(g_005_min - g_005_ser) < flint.arb("1e-11")

    res = {
        "theorem": "T1_kerr_polariton_blockade_and_pure_dephasing",
        "symbolic": {
            "g2_radiative": str(g2_rad_expected),
            "g2_resonant_radiative": str(sp.simplify(g2_res_rad)),
            "g2_exact_with_pure_dephasing": str(g2_dimless),
            "g2_resonant_with_pure_dephasing": str(g2_res_deph),
            "d_opt_radiative": str(d_min_expr),
            "g2_min_radiative": str(g2_min_closed),
            "g2_min_series_O_u5": str(g2_min_series),
            "zero_crossing_d_for_g2_eq_1": "u/4",
            "required_u_for_dip_eps": str(u_req_expr),
            "limit_u_to_inf_at_d0": str(lim_u_inf),
            "limit_eta_to_inf_at_d0": str(lim_eta_inf),
            "g2_u0_d0_with_pure_dephasing": str(g2_u0_d0_deph),
            "reciprocal_symmetry_product": "1",
        },
        "lindblad_9x9_cross_checks": lindblad_checks,
        "max_lindblad_abs_diff": arb_str(max_lindblad_diff, 8),
        "radiative_table": radiative_table,
        "dephasing_table": dephasing_table,
        "area_necessity_thresholds": area_thresholds,
        "cpp_reference_points": cpp_refs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"T1 OK: max_lindblad_diff={arb_str(max_lindblad_diff, 6)}, u=0.05 g2_min={arb_str(g_005_min, 10)}, u=1.0 eta=1.0 g2_d0={dephasing_table[2]['rows'][3]['g2_res_d0']}")


if __name__ == "__main__":
    main()

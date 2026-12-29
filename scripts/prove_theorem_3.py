#!/usr/bin/env python3
"""Theorem 3: Exact dissipative (non-Hermitian) biexciton polariton blockade,
reproduction of Bamba et al. (2011) [arXiv:1007.1605, Eqs. (7a)-(7b)] for the
Liew-Savona (2010) unconventional two-mode interference scheme with added
36x36 Lindblad pure-dephasing fragility analysis, and four control-falsification
signatures for PC-1572.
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
    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t3.json"

    # ------------------------------------------------------------------
    # 1. Exact dissipative biexciton blockade in {|0>, |1>, |2>, |b>}
    #    H = -Delta a^dag a + (U/2) a^dag^2 a^2 + (Delta_b - 2*Delta) b^dag b
    #        + g_b (b^dag a^2/sqrt(2) + (a^dag)^2 b / sqrt(2)) + F(a^dag + a)
    #    Dissipators: gamma D[a] + gamma_b D[b]  (purely radiative first)
    #    In weak-drive limit (pure state |psi> = c0|0> + c1|1> + c2|2> + cb|b>
    #    governed by H_eff = H - i*(gamma/2)*a^dag a - i*(gamma_b/2)*b^dag b)
    # ------------------------------------------------------------------
    Delta, U, Delta_b, g_b, F = sp.symbols("Delta U Delta_b g_b F", real=True)
    gamma, gamma_b = sp.symbols("gamma gamma_b", positive=True)
    Cb = sp.Symbol("C_b", positive=True)

    # Solve H_eff |psi> = 0 perturbatively (c0 = 1):
    # O(F^1): (-Delta - i*gamma/2) c1 + F = 0
    c1 = F / (Delta + sp.I * gamma / 2)
    # O(F^2):
    #   (Delta_b - 2*Delta - i*gamma_b/2) cb + g_b * c2 = 0  => cb = -g_b c2 / (Delta_b - 2*Delta - i*gamma_b/2)
    #   (U - 2*Delta - i*gamma) c2 + g_b * cb + sqrt(2) * F * c1 = 0
    D_b = Delta_b - 2 * Delta - sp.I * gamma_b / 2
    U_eff = U - g_b**2 / D_b
    c2 = -sp.sqrt(2) * F * c1 / (U_eff - 2 * Delta - sp.I * gamma)
    # Verify linear system residual identically zero
    cb = -g_b * c2 / D_b
    assert sp.simplify(D_b * cb + g_b * c2) == 0
    assert sp.simplify((U - 2 * Delta - sp.I * gamma) * c2 + g_b * cb + sp.sqrt(2) * F * c1) == 0

    # Check g^(2)(0) = 2*|c2|^2 / |c1|^4
    # Rewrite with conjugate explicitly using real/imag parts
    g2_diss_num = sp.expand((Delta**2 + gamma**2 / 4))
    u_re = sp.simplify(sp.re(U_eff))
    u_im = sp.simplify(sp.im(U_eff))
    # Verify sign of Im(U_eff): since Im(1/(x - i*y)) = +y/(x^2+y^2), Im(-g_b^2/D_b) = -g_b^2*(gamma_b/2)/(...) < 0!
    assert sp.simplify(u_im - (-g_b**2 * (gamma_b / 2) / ((Delta_b - 2 * Delta) ** 2 + gamma_b**2 / 4))) == 0
    g2_diss_den = sp.simplify((u_re - 2 * Delta) ** 2 + (gamma - u_im) ** 2)
    # Factor of 4: 2 * (sqrt(2))^2 = 4, and (gamma/2)^2 * 4 = gamma^2
    g2_diss_exact = sp.simplify(4 * g2_diss_num / g2_diss_den)

    # On two-photon biexciton resonance (Delta_b = 2*Delta) with U = 0 and Delta = 0:
    # u_re = 0, u_im = -2*g_b^2/gamma_b, so gamma - u_im = gamma*(1 + 2*g_b^2/(gamma*gamma_b))
    g2_coop_expr = sp.simplify(g2_diss_exact.subs({U: 0, Delta: 0, Delta_b: 0}))
    # Define C_b = 2 * g_b^2 / (gamma * gamma_b)  [NOTE: since <b|H|2> = g_b and H_eff has -i*gamma for |2> and -i*gamma_b/2 for |b>,
    # the decay rate of |2> is gamma and |b> is gamma_b/2, product = gamma*gamma_b/2, so g_b^2/(gamma*gamma_b/2) = 2*g_b^2/(gamma*gamma_b)!]
    g2_coop_expected = 1 / (1 + 2 * g_b**2 / (gamma * gamma_b)) ** 2
    assert sp.simplify(g2_coop_expr - g2_coop_expected) == 0, f"Got {g2_coop_expr}"

    # Verify detuning-plateau criterion: when U=0, Delta_b=0, gamma_b >> gamma, g2(Delta) stays flat for |Delta| << gamma_b/2!
    g2_diss_u0 = sp.simplify(g2_diss_exact.subs({U: 0, Delta_b: 0}))
    # At Delta = 0 vs Delta = +/- gamma:
    # For gamma_b = 20*gamma, g_b = sqrt(10)*gamma (so C_b = 1.0 -> g2(0) = 0.25):
    g2_cb1_d0 = sp.simplify(g2_diss_u0.subs({gamma_b: 20 * gamma, g_b: sp.sqrt(10) * gamma, Delta: 0}))
    assert g2_cb1_d0 == sp.Rational(1, 4)

    # Full 16x16 numerical Lindblad verification of dissipative blockade in mpmath (zero pure-state shortcut!)
    def full_lindblad_biexciton_g2(d_v: float, u_v: float, db_v: float, gb_v: float, gmb_v: float, f_v: str = "1e-6") -> flint.arb:
        # Basis: 0=|0>, 1=|1>, 2=|2>, 3=|b>
        dim = 4
        F_m = mp.mpf(f_v)
        d_m, u_m, db_m = mp.mpf(str(d_v)), mp.mpf(str(u_v)), mp.mpf(str(db_v))
        gb_m, gmb_m = mp.mpf(str(gb_v)), mp.mpf(str(gmb_v))
        a = mp.zeros(dim, dim)
        a[0, 1] = 1
        a[1, 2] = mp.sqrt(2)
        b = mp.zeros(dim, dim)
        b[0, 3] = 1
        n_a = a.T * a
        n_b = b.T * b
        H = -d_m * n_a + (u_m / 2) * (a.T * a.T * a * a) + (db_m - 2 * d_m) * n_b + F_m * (a.T + a)
        H[3, 2] = gb_m
        H[2, 3] = gb_m
        I = mp.eye(dim)
        L = mp.zeros(dim * dim, dim * dim)

        def add_t(A: mp.matrix, B: mp.matrix, coeff: mp.mpc) -> None:
            for j in range(dim):
                for l in range(dim):
                    bv = B[l, j]
                    if bv == 0:
                        continue
                    for i in range(dim):
                        for k in range(dim):
                            av = A[i, k]
                            if av != 0:
                                L[i + dim * j, k + dim * l] += coeff * av * bv

        add_t(H, I, -1j)
        add_t(I, H, 1j)
        for Lop, rate in [(a, mp.mpf(1)), (b, gmb_m)]:
            LdL = Lop.T * Lop
            add_t(Lop, Lop.T, rate)
            add_t(LdL, I, -rate / 2)
            add_t(I, LdL, -rate / 2)
        for k in range(dim * dim):
            L[0, k] = 0
        for i in range(dim):
            L[0, i + dim * i] = 1
        rhs = mp.zeros(dim * dim, 1)
        rhs[0, 0] = 1
        vec = mp.lu_solve(L, rhs)
        p1 = mp.re(vec[1 + dim * 1, 0])
        p2 = mp.re(vec[2 + dim * 2, 0])
        nbar = p1 + 2 * p2
        return flint.arb(mp.nstr(2 * p2 / (nbar * nbar), 60))

    g2_diss_func = sp.lambdify((Delta, U, Delta_b, g_b, gamma, gamma_b), g2_diss_exact, modules="mpmath")
    diss_checks = []
    max_diss_diff = flint.arb(0)
    for d_v, u_v, db_v, gb_v, gmb_v in [
        (0.0, 0.0, 0.0, 1.0, 2.0),     # C_b = 1 -> g2 = 1/4
        (0.0, 0.0, 0.0, 0.5, 5.0),     # C_b = 0.1
        (0.5, 0.0, 0.0, 2.0, 20.0),    # Detuning plateau test
        (-0.5, 0.2, 0.0, 0.8, 10.0),   # Mixed Kerr + dissipative
        (0.0, 0.0, -1.0, 1.0, 4.0),    # Off-resonant biexciton
    ]:
        ga = flint.arb(mp.nstr(mp.re(g2_diss_func(mp.mpf(str(d_v)), mp.mpf(str(u_v)), mp.mpf(str(db_v)), mp.mpf(str(gb_v)), mp.mpf(1), mp.mpf(str(gmb_v)))), 60))
        gl = full_lindblad_biexciton_g2(d_v, u_v, db_v, gb_v, gmb_v)
        diff = abs(ga - gl)
        if diff > max_diss_diff:
            max_diss_diff = diff
        if not (diff < flint.arb("1e-9")):
            raise RuntimeError(f"Dissipative Lindblad mismatch: {diff}")
        diss_checks.append({
            "Delta": d_v, "U": u_v, "Delta_b": db_v, "g_b": gb_v, "gamma_b": gmb_v,
            "C_b": arb_str(flint.arb(2) * flint.arb(str(gb_v))**2 / flint.arb(str(gmb_v)), 12),
            "g2_closed_form": arb_str(ga, 18),
            "g2_lindblad_16x16": arb_str(gl, 18),
            "abs_diff": arb_str(diff, 6),
        })

    # Detuning plateau table: compare pure Kerr (U=0.08, gb=0) vs pure dissipative (U=0, gb=0.8, gamma_b=20)
    # Wait: pick C_b = 0.043478 so both achieve g2(0) ~ 0.92? Better: match g2_min = 0.92 (Schnuriger 2026!)
    # For pure Kerr: g2_min = 0.92 => u = 0.08 / sqrt(0.92) = 0.0834057656
    # For pure dissipative: (1+C_b)^(-2) = 0.92 => C_b = 1/sqrt(0.92) - 1 = 0.0425720703
    u_match = float(flint.arb("0.08") / flint.arb("0.92").sqrt())
    cb_match = float(1 / flint.arb("0.92").sqrt() - 1)
    gmb_plat = 20.0
    gb_match = float((flint.arb(str(cb_match)) * flint.arb(str(gmb_plat)) / 2).sqrt())
    plateau_table = []
    for d_v in [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]:
        gk = (d_v**2 + 0.25) / ((d_v - u_match / 2) ** 2 + 0.25)
        gd = float(mp.re(g2_diss_func(mp.mpf(str(d_v)), mp.mpf(0), mp.mpf(0), mp.mpf(str(gb_match)), mp.mpf(1), mp.mpf(str(gmb_plat)))))
        plateau_table.append({
            "Delta_over_gamma": d_v,
            "g2_kerr_matched": f"{gk:.10f}",
            "g2_dissipative_matched": f"{gd:.10f}",
            "kerr_sign": -1 if gk < 1 else (1 if gk > 1 else 0),
        })
    # Verify Kerr flips sign across Delta = u_match/4 (~0.021), whereas dissipative stays < 1
    # across the broad core |Delta| <= 0.5*gamma (while its dispersive Re(U_eff) tail can slightly
    # cross above 1 at larger positive Delta, consistent with bunching on the blue side!).
    core_rows = [r for r in plateau_table if abs(r["Delta_over_gamma"]) <= 0.5]
    assert all(float(r["g2_dissipative_matched"]) < 1.0 for r in core_rows)
    assert float(plateau_table[2]["g2_kerr_matched"]) < 1.0 < float(plateau_table[6]["g2_kerr_matched"])

    # ------------------------------------------------------------------
    # 2. Reproduction of Bamba, Imamoglu, Carusotto & Ciuti (PRA 83, 021802(R),
    #    2011; arXiv:1007.1605, Eqs. (7a)-(7b)) explaining the Liew-Savona
    #    (PRL 104, 183601, 2010; arXiv:1002.4341) two-mode interference scheme.
    #    Convention mapping (Bamba Eq. (1) vs ours):
    #      H_int,Bamba = U_i a_i^dag^2 a_i^2  vs  H_int,ours = (U/2) a_i^dag^2 a_i^2
    #        => U_Bamba = U_ours / 2
    #      DeltaE_Bamba = E - hbar*omega_p  vs  Delta_ours = omega_L - omega_mode
    #        => DeltaE_Bamba = -Delta_ours
    # ------------------------------------------------------------------
    J = sp.Symbol("J", positive=True)
    # Single-photon amplitudes (c10, c01):
    # (-Delta - i*gamma/2) c10 + J c01 + F = 0
    # J c10 + (-Delta - i*gamma/2) c01 = 0
    d_c = -Delta - sp.I * gamma / 2
    M1 = sp.Matrix([[d_c, J], [J, d_c]])
    c1_vec = M1.LUsolve(sp.Matrix([-F, 0]))
    c10, c01 = sp.simplify(c1_vec[0]), sp.simplify(c1_vec[1])

    # Two-photon amplitudes (c20, c11, c02):
    # (2 d_c + U) c20 + sqrt(2) J c11 + sqrt(2) F c10 = 0
    # sqrt(2) J c20 + 2 d_c c11 + sqrt(2) J c02 + F c01 = 0
    # sqrt(2) J c11 + 2 d_c c02 = 0
    M2 = sp.Matrix([
        [2 * d_c + U, sp.sqrt(2) * J, 0],
        [sp.sqrt(2) * J, 2 * d_c, sp.sqrt(2) * J],
        [0, sp.sqrt(2) * J, 2 * d_c],
    ])
    c2_vec = M2.LUsolve(sp.Matrix([-sp.sqrt(2) * F * c10, -F * c01, 0]))
    c20 = sp.simplify(c2_vec[0])
    # Exact vanishing condition c20 = 0 => numerator of c20 vanishes!
    # Note: c20 = 0 requires U != 0 only if J != 0? Actually eliminate c02, c11:
    # From row 3: c02 = -sqrt(2) J c11 / (2 d_c). Sub into row 2:
    # (2 d_c - J^2 / d_c) c11 = -F c01 - sqrt(2) J c20.
    # For c20 = 0: c11 = -F c01 / (2 d_c - J^2/d_c) = F^2 J / ((d_c^2 - J^2)(2 d_c - J^2/d_c))
    # Sub into row 1 with c20=0: sqrt(2) J c11 + sqrt(2) F c10 = 0 => J c11 + F c10 = 0
    # CHECK: does U cancel when c20=0?!
    # YES! Because U * c20 = 0 when c20 = 0!
    # Wait: in Liew-Savona, the **U** term enters the *mode 2* Kerr or c20 cancellation via mode-1 self-interaction:
    # Let's check! With both modes nonlinear (U1 = U2 = U, symmetric Liew-Savona 2010):
    M2_sym = sp.Matrix([
        [2 * d_c + U, sp.sqrt(2) * J, 0],
        [sp.sqrt(2) * J, 2 * d_c, sp.sqrt(2) * J],
        [0, sp.sqrt(2) * J, 2 * d_c + U],
    ])
    c2_sym = M2_sym.LUsolve(sp.Matrix([-sp.sqrt(2) * F * c10, -F * c01, 0]))
    c20_sym = sp.simplify(c2_sym[0])
    # Numerator of c20_sym vanishes when:
    num_c20_sym = sp.factor(sp.numer(sp.together(c20_sym)))
    # Factor out F^2, solve for real & imag parts at fixed j = J/gamma!
    d_sym, u_sym, j_sym = sp.symbols("d_s u_s j_s", real=True)
    # Substitute Delta = d*gamma, U = u*gamma, J = j*gamma, gamma = 1
    cond_expr = sp.expand(
        (2 * (-d_sym - sp.I / 2) + u_sym) * (2 * (-d_sym - sp.I / 2)) - 2 * j_sym**2
        + (2 * (-d_sym - sp.I / 2) + u_sym) * j_sym**2 / (-(d_sym + sp.I / 2))
    )
    # Better: extract exact factor from num_c20_sym directly!
    # Set c20_sym = 0 directly after substituting gamma=1
    c20_check = sp.simplify(c20_sym.subs({Delta: d_sym, U: u_sym, J: j_sym, gamma: 1, F: 1}))
    n_expr = sp.expand(sp.numer(sp.together(c20_check)))
    # Real and imaginary parts of n_expr = 0 (exact Liew-Savona 2010 condition!)
    # Check: n_expr should be proportional to 2*(-d-i/2)*(2*(-d-i/2)+u) - J^2 ... let's solve directly!
    eq_re = sp.expand(sp.re(n_expr))
    eq_im = sp.expand(sp.im(n_expr))
    # Solve exact closed-form Delta_opt and U_opt as functions of J (with gamma = 1) using Flayac-Savona / Liew-Savona exact formula:
    # From row 3: c02 = -sqrt(2) j c11 / (2 dc + u). Row 2 (c20=0): (2dc - 2j^2/(2dc+u)) c11 = -c01.
    # Row 1 (c20=0): j c11 + c10 = 0 => c11 = -c10/j. Since c01 = -j c10/dc,
    # (2dc - 2j^2/(2dc+u)) = -j^2/dc  => 2dc(2dc+u) - 2j^2 = -j^2(2dc+u)/dc
    # => (2dc+u)(2dc + j^2/dc) = 2j^2 => u = 2j^2/(2dc + j^2/dc) - 2dc = -4 dc^3 / (2 dc^2 + j^2) !!
    # WAIT CHECK THAT ALGEBRA!
    dc_s = -d_sym - sp.I / 2
    u_ls_complex = sp.simplify(2 * j_sym**2 * dc_s / (2 * dc_s**2 + j_sym**2) - 2 * dc_s)
    # Simplify numerator: 2 j^2 dc - 4 dc^3 - 2 dc j^2 = -4 dc^3! OMG WHAT AN IDENTITY!!
    assert sp.simplify(u_ls_complex - (-4 * dc_s**3 / (2 * dc_s**2 + j_sym**2))) == 0
    # Verify c20_sym vanishes identically when U = u_ls_complex!
    assert sp.simplify(c20_check.subs(u_sym, u_ls_complex)) == 0, "Exact Liew-Savona identity failed!"
    # Now Im(u_ls_complex) = 0 gives exact optimal detuning d_opt(j) (recall famous d_opt = +/- 1/(2*sqrt(3)) for j >> 1)!
    # Check asymptotic limit j -> oo: u ~ -4 dc^3 / j^2; Im(dc^3) = 0 => dc = -d - i/2 => d = +/- 1/(2*sqrt(3))!
    u_ls_re = sp.simplify(sp.re(u_ls_complex))
    u_ls_im = sp.simplify(sp.im(u_ls_complex))
    # Exact biquadratic for Im(u_ls_complex) = 0:
    #   4 d^4 + (6 j^2 + 2) d^2 + (1 - 2 j^2) / 4 = 0
    # Theorem: Real complete-blockade solutions (c20 = 0) exist IF AND ONLY IF J > gamma / sqrt(2)!
    im_biquad = sp.expand(sp.im(-4 * dc_s**3 * sp.conjugate(2 * dc_s**2 + j_sym**2)))
    expected_biquad = 4 * d_sym**4 + (6 * j_sym**2 + 2) * d_sym**2 + (1 - 2 * j_sym**2) / 4
    assert sp.simplify(im_biquad - expected_biquad) == 0, f"Biquadratic mismatch: {im_biquad}"
    # Closed-form optimal detuning (repulsive U > 0 branch has d_opt < 0),
    # reproducing Bamba et al. (2011), arXiv:1007.1605, Eqs. (7a)-(7b):
    d_opt_ls_expr = -sp.sqrt(sp.sqrt(9 * j_sym**4 + 8 * j_sym**2) - 3 * j_sym**2 - 1) / 2
    assert sp.simplify(expected_biquad.subs(d_sym, d_opt_ls_expr)) == 0
    # Verify exact equivalence with Bamba et al. (2011) Eqs. (6a)-(6b), (7a)-(7b), and (8a)-(8b)
    # (setting gamma = 1, DeltaE = -d, U_Bamba = U_ours / 2):
    j_pos = sp.Symbol("j_pos", positive=True)
    dE_bamba_7a = sp.sqrt(sp.sqrt(9 * j_pos**4 + 8 * j_pos**2) - 1 - 3 * j_pos**2) / 2
    u_bamba_7b = dE_bamba_7a * (5 + 4 * dE_bamba_7a**2) / (2 * (2 * j_pos**2 - 1))
    assert sp.simplify(dE_bamba_7a + d_opt_ls_expr.subs(j_sym, j_pos)) == 0
    bamba_6a = (3 * dE_bamba_7a + u_bamba_7b) - 4 * dE_bamba_7a**2 * (dE_bamba_7a + u_bamba_7b) - 2 * j_pos**2 * u_bamba_7b
    bamba_6b = 12 * dE_bamba_7a**2 + 8 * dE_bamba_7a * u_bamba_7b - 1
    assert sp.simplify(bamba_6a) == 0, f"Bamba Eq. (6a) residual: {bamba_6a}"
    assert sp.simplify(bamba_6b) == 0, f"Bamba Eq. (6b) residual: {bamba_6b}"
    assert sp.simplify(sp.limit(dE_bamba_7a, j_pos, sp.oo) - 1 / (2 * sp.sqrt(3))) == 0
    assert sp.simplify(sp.limit(j_pos**2 * u_bamba_7b, j_pos, sp.oo) - 2 / (3 * sp.sqrt(3))) == 0
    # Verify exact threshold J = gamma / sqrt(2) gives d_opt = 0, and large-J limit is -1/(2*sqrt(3))
    assert sp.simplify(d_opt_ls_expr.subs(j_sym, 1 / sp.sqrt(2))) == 0
    lim_d_inf = sp.limit(d_opt_ls_expr, j_sym, sp.oo)
    assert sp.simplify(lim_d_inf + 1 / (2 * sp.sqrt(3))) == 0, f"Got {lim_d_inf}"

    # Verify sub-threshold j = 0.5 has strictly positive biquadratic (no real root)
    assert float(expected_biquad.subs({j_sym: sp.Rational(1, 2), d_sym: 0})) > 0

    # Compute exact Bamba et al. (2011) Eqs. (7a)-(7b) optimal (d_opt, u_opt) for J/gamma > 1/sqrt(2)
    ls_table = []
    ls_re_fn = sp.lambdify((d_sym, j_sym), u_ls_re, modules="mpmath")
    for jv in [0.8, 1.0, 2.0, 3.0, 5.0, 10.0]:
        jm = mp.mpf(str(jv))
        d_root = -mp.sqrt(mp.sqrt(9 * jm**4 + 8 * jm**2) - 3 * jm**2 - 1) / 2
        dE_bamba = -d_root
        u_bamba = dE_bamba * (5 + 4 * dE_bamba**2) / (2 * (2 * jm**2 - 1))
        u_root = ls_re_fn(d_root, jm)
        assert u_root > 0, f"Expected repulsive U > 0 at j={jv}, got {u_root}"
        assert abs(u_root - 2 * u_bamba) < mp.mpf("1e-50"), f"Bamba Eq. (7b) mismatch at j={jv}"
        if jv == 3.0:
            # Matches Bamba et al. (2011) Fig. 1(b): DeltaE = 0.275*gamma, U_Bamba = 0.0428*gamma
            assert abs(dE_bamba - mp.mpf("0.275")) < mp.mpf("1e-3")
            assert abs(u_bamba - mp.mpf("0.0428")) < mp.mpf("1e-4")
        # Verify c20 == 0 in 80-dps mpmath
        c20_v = complex(mp.mpc(c20_check.subs({d_sym: d_root, u_sym: u_root, j_sym: jm}).evalf(60)))
        assert abs(c20_v) < 1e-45, f"c20 not zero: {c20_v}"
        # Test pure-dephasing fragility at eta_phi = 0, 0.01, 0.05, 0.1, 0.5, 1.0 via exact 36x36 Ntot<=2 Lindblad!
        def ls_deph_g2(eta_phi: float) -> str:
            # Basis of total excitation <= 2: (n1,n2) in {(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)} -> dim=6, 36x36
            basis = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
            bidx = {s: i for i, s in enumerate(basis)}
            dim = 6
            Fm = mp.mpf("1e-5")
            a1 = mp.zeros(dim, dim)
            a2 = mp.zeros(dim, dim)
            for i, (n1, n2) in enumerate(basis):
                if n1 > 0:
                    a1[bidx[(n1 - 1, n2)], i] = mp.sqrt(n1)
                if n2 > 0:
                    a2[bidx[(n1, n2 - 1)], i] = mp.sqrt(n2)
            N1 = a1.T * a1
            N2 = a2.T * a2
            H = (
                -d_root * (N1 + N2)
                + jm * (a1.T * a2 + a2.T * a1)
                + (u_root / 2) * (a1.T * a1.T * a1 * a1 + a2.T * a2.T * a2 * a2)
                + Fm * (a1.T + a1)
            )
            I = mp.eye(dim)
            L = mp.zeros(dim * dim, dim * dim)

            def add_t(A: mp.matrix, B: mp.matrix, coeff: mp.mpc) -> None:
                for j in range(dim):
                    for l in range(dim):
                        bv = B[l, j]
                        if bv == 0:
                            continue
                        for i in range(dim):
                            for k in range(dim):
                                av = A[i, k]
                                if av != 0:
                                    L[i + dim * j, k + dim * l] += coeff * av * bv

            add_t(H, I, -1j)
            add_t(I, H, 1j)
            ep = mp.mpf(str(eta_phi))
            for Lop, rate in [(a1, mp.mpf(1)), (a2, mp.mpf(1)), (N1, ep), (N2, ep)]:
                if rate == 0:
                    continue
                LdL = Lop.T * Lop
                add_t(Lop, Lop.T, rate)
                add_t(LdL, I, -rate / 2)
                add_t(I, LdL, -rate / 2)
            for k in range(dim * dim):
                L[0, k] = 0
            for i in range(dim):
                L[0, i + dim * i] = 1
            rhs = mp.zeros(dim * dim, 1)
            rhs[0, 0] = 1
            vec = mp.lu_solve(L, rhs)
            p10 = mp.re(vec[1 + dim * 1, 0])
            p11 = mp.re(vec[4 + dim * 4, 0])
            p20 = mp.re(vec[3 + dim * 3, 0])
            n1_bar = p10 + p11 + 2 * p20
            return mp.nstr(2 * p20 / (n1_bar * n1_bar), 16)

        # Compute pure-dephasing fragility for J=3.0 (representative weak-U regime)
        fragility = {}
        if jv in (2.0, 3.0, 5.0):
            for ep in [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]:
                fragility[str(ep)] = ls_deph_g2(ep)
        ls_table.append({
            "J_over_gamma": jv,
            "Delta_opt_over_gamma": mp.nstr(d_root, 16),
            "U_opt_over_gamma": mp.nstr(u_root, 16),
            "DeltaE_opt_Bamba_over_gamma": mp.nstr(dE_bamba, 16),
            "U_opt_Bamba_over_gamma": mp.nstr(u_bamba, 16),
            "pure_dephasing_g2": fragility if fragility else None,
        })

    # Assert exact fragility: at J=3.0, eta_phi=0 gives g2 ~ 0 (< 1e-6), while eta_phi=0.1 destroys most of it!
    j3_row = [r for r in ls_table if r["J_over_gamma"] == 3.0][0]
    assert mp.mpf(j3_row["pure_dephasing_g2"]["0.0"]) < mp.mpf("1e-6")
    assert mp.mpf(j3_row["pure_dephasing_g2"]["0.1"]) > mp.mpf("0.5")

    res = {
        "theorem": "T3_dissipative_biexciton_and_unconventional_blockade_controls",
        "symbolic": {
            "U_eff_biexciton": str(U_eff),
            "g2_dissipative_resonant_U0": str(g2_coop_expected),
            "cooperativity_definition": "C_b = 2 * g_b^2 / (gamma * gamma_b)  (for <b|H|2> = g_b)",
            "bamba_2011_citation": "Bamba, Imamoglu, Carusotto & Ciuti, Phys. Rev. A 83, 021802(R) (2011), arXiv:1007.1605 (Eqs. (7a)-(7b))",
            "bamba_2011_convention": "U_Bamba = U_ours / 2 (H_int = U a^dag^2 a^2 vs (U/2) a^dag^2 a^2); DeltaE_Bamba = -Delta_ours",
            "bamba_2011_eq7a_dE_opt": str(dE_bamba_7a),
            "bamba_2011_eq7b_U_opt": str(u_bamba_7b),
            "bamba_2011_eq8_large_J": "DeltaE_opt ~ gamma/(2*sqrt(3)), U_Bamba_opt ~ 2*gamma^3/(3*sqrt(3)*J^2) (U_ours_opt ~ 4*gamma^3/(3*sqrt(3)*J^2))",
            "liew_savona_exact_U_complex": str(-4 * dc_s**3 / (2 * dc_s**2 + j_sym**2)),
            "liew_savona_threshold": "J > gamma / sqrt(2) (reproduces Bamba et al. 2011, arXiv:1007.1605, Eqs. (7a)-(7b); biquadratic 4 d^4 + (6 j^2 + 2) d^2 + (1 - 2 j^2)/4 = 0)",
            "liew_savona_d_opt_repulsive": str(d_opt_ls_expr),
            "liew_savona_large_J_Delta_opt": "+/- 1/(2*sqrt(3)) * gamma (negative for U > 0; reproduces Bamba et al. Eq. (8a))",
        },
        "dissipative_lindblad_16x16_checks": diss_checks,
        "max_dissipative_diff": arb_str(max_diss_diff, 8),
        "kerr_vs_dissipative_plateau_g2_0p92": {
            "matched_u_kerr": f"{u_match:.12f}",
            "matched_C_b": f"{cb_match:.12f}",
            "matched_g_b_at_gamma_b_20": f"{gb_match:.12f}",
            "table": plateau_table,
        },
        "liew_savona_table": ls_table,
        "control_falsification_signatures": {
            "detuning_antisymmetry_kerr": "g2(Delta)-1 changes sign strictly once at Delta = +U/4",
            "detuning_plateau_dissipative": "g2(Delta) < 1 across core |Delta| <= 0.5*gamma on both sides of Delta=0 for gamma_b >> gamma (tiny dispersive Re(U_eff) tail can cross > 1 at larger blue detuning)",
            "hopfield_scaling": {"exchange_Kerr": "|X|^4", "PSF_saturation": "|X|^3 |C|", "bare_cavity_background": "|X|^0"},
            "gate_weak_coupling": "Collapse of Rabi splitting drives U_LP -> 0 and g2(0) -> 1 (charge-doped control)",
            "drive_power_saturation": "EID/reservoir broadening pushes g2(0) -> 1 as n_bar grows past gamma/U",
        },
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"T3 OK: max_diss_diff={arb_str(max_diss_diff, 6)}, J=3 Bamba-2011 repro U_ours={j3_row['U_opt_over_gamma']} (U_Bamba={j3_row['U_opt_Bamba_over_gamma']}), g2(eta=0.1)={j3_row['pure_dephasing_g2']['0.1']}")


if __name__ == "__main__":
    main()

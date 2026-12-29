# PC-1572 — Polariton Blockade and Single-Photon Nonlinearity in Monolayer TMD Cavities

**Scope:** **Partial result** toward OpenRSI Physics Commons problem [`PC-1572`](https://openrsi.foundation/openrsi-physics/commons/p/PC-001572/) (`PC-001572`, status: *open*, checked `2026-11-30`, `has_checker: false`, *Needs experiment*). We do **not** claim an experimental observation of $g^{(2)}(0) < 1$ in a monolayer transition-metal dichalcogenide (TMD) cavity.

Instead, this repository provides **five certified analytical and numerical theorems** (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps Arb intervals, 80-dps `mpmath 1.4.1`), an **independent zero-dependency ISO C++17 cross-check** (`g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic`, including full $9\times 9$ and $16\times 16$ Lindblad linear solves, a Jacobi eigensolver, 64-point composite Gauss–Legendre quadrature, and deterministic 500,000-trial HBT Monte Carlo), **32 adversarial tamper tests**, and a **dynamic primary-source audit** spanning 13 calculated checks and 17 manual-reading references (zero hardcoded booleans, zero redistributed PDFs or `.tex` sources).

## Key Results

| Module | Certified Result | Script / Data |
| --- | --- | --- |
| **Theorem 1** | Exact weak-drive Kerr polariton $g^{(2)}(0)$ with full Lindblad pure dephasing $\gamma_\phi$; radiative optimum $d^* = (u - \sqrt{u^2+4})/4$, $g^{(2)}_{\min} = (\sqrt{u^2+4}-u)/(\sqrt{u^2+4}+u)$, $u_{\mathrm{req}} = \varepsilon/\sqrt{1-\varepsilon}$; exact thermal-bunching limit $\lim_{\gamma_\phi\to\infty} g^{(2)}(0) = 2$ and $U=0$ dephasing bunching $(4\eta^2+7\eta+3)/(2\eta^2+7\eta+3) > 1$. | `scripts/prove_theorem_1.py`, `data/results_t1.json` |
| **Theorem 2** | Exact Hopfield projection of exchange ($U_{XX} = g_{XX} X^4$) vs phase-space filling ($U_{\mathrm{sat}} = 2 g_s X^3 C$, factor-of-2 consistent with $g_{12}=g-g_s/2$); closed-form interior optimum $x^*(r) = 6/(5 - r + \sqrt{r^2+14r+1})$ for $r=\gamma_X/\kappa$ ($x^*(1)=3/4$, $x^*(\infty)=1/2$); EID exceptional point $\gamma_X-\gamma_c=4g$ (`67.2 meV` for $g=16.8\;\mathrm{meV}$, i.e. $\gamma_X=68.6\;\mathrm{meV}$ at $\gamma_c=1.4\;\mathrm{meV}$) with opposite-sign LP/UP shift; Wang et al. (2026) inferred $\|\delta_{c-X}\|=9.80\;\mathrm{meV}$ ($x=0.64$); exact $N=1,2$ saturable-trion blocks. | `scripts/prove_theorem_2.py`, `data/results_t2.json` |
| **Theorem 3** | Exact dissipative biexciton blockade $U_{\mathrm{eff}} = U - g_b^2/(\Delta_b - 2\Delta - i\gamma_b/2)$ and cooperativity floor $(1+C_b)^{-2}$ ($C_b=2g_b^2/(\gamma\gamma_b)$); core detuning plateau vs blue-side dispersive tail; reproduction/cross-check of Bamba, Imamoğlu, Carusotto & Ciuti (`arXiv:1007.1605`, *Phys. Rev. A* **83**, 021802(R), 2011, Eqs. (7a)–(7b); $U_{\mathrm{Bamba}}=U_{\mathrm{ours}}/2$) for the Liew–Savona threshold $J > \gamma/\sqrt{2}$ and optimal detuning/$U$, plus added $36\times 36$ Lindblad pure-dephasing fragility analysis ($J=3$: $\gamma_\phi=0.1\gamma$ turns $g^{(2)}(0)=1.21\times 10^{-9}$ into $1.9863$). | `scripts/prove_theorem_3.py`, `data/results_t3.json` |
| **Theorem 4** | Exact weak-drive two-time $g^{(2)}(\tau) = \|1+(c_r-1)e^{(id-1/2)\|\tau\|}\|^2$ (resonant form $1-\frac{u^2}{1+u^2}(2e^{-\|\tau\|/2}-e^{-\|\tau\|})$) verified via QRT ODE (`4.47e-12`); exact closed-form `erfcx` Gaussian HBT jitter convolution (`1.05e-81` vs 80-dps `mpmath.quad`); large-jitter law $3\sqrt{2/\pi}/(\gamma\sigma) \approx 2.3937/(\gamma\sigma)$; Wang 2026 ($1.8\;\mathrm{meV}$, $\tau_p=0.366\;\mathrm{ps}$) retains only `2.92%` at $\sigma_{\mathrm{HBT}}=30\;\mathrm{ps}$ vs `91.61%` for Schnüriger 2026 ($16.7\;\mu\mathrm{eV}$, $\tau_p=39.4\;\mathrm{ps}$). | `scripts/prove_theorem_4.py`, `data/results_t4.json` |
| **Theorem 5** | Exact Poisson-ratio $Z$-sigma threshold $N_\infty \ge Z^2(g_0+g_0^2/M)/(1-g_0)^2$; exact CW jitter-limited weak-Kerr scaling $T_{\mathrm{int}} \propto Z^2 \gamma^2 \sigma / (\eta_{\mathrm{tot}}^2 \bar{n}^2 U^2)$; platform feasibility atlas and $(A_{\mathrm{eff}},\Gamma_{\mathrm{LP}})$ break-even frontier (target `g=49 μeV μm²`, `A=0.15 μm²`, `Γ=100 μeV` reaches `g^(2)_meas = 0.597` at 30 ps, `0.157` at 5 ps). | `scripts/prove_theorem_5.py`, `data/results_t5.json` |
| **Dynamic Audit** | `13` calculated checks (**`11` dynamically flagged**, `0` hardcoded booleans) and `17` manual-reading entries covering all three card sources, 2026 preprints (`arXiv:2603.23002`, `arXiv:2603.28409`, `arXiv:2605.29067`), and foundational polariton-blockade literature (including Bamba et al. 2011, `arXiv:1007.1605`). | `scripts/audit_literature.py`, `data/audit_inputs.json`, `data/audit_report.json` |

## Reproducing

Requires Python 3.10+ (`sympy`, `python-flint`, `mpmath`), `g++` with C++17 support, and `bash`.

```bash
bash verify.sh
```

`verify.sh` enforces:
1. Refusal of `python3 -O` and `PYTHONOPTIMIZE=1`.
2. Execution of `prove_theorem_1.py` through `prove_theorem_5.py` and `audit_literature.py` with `PYTHONDONTWRITEBYTECODE=1`.
3. Zero-warning compilation and execution of `scripts/crosscheck.cpp` (`-std=c++17 -O2 -Wall -Wextra -Werror -pedantic`) and comparison via `scripts/compare_cpp.py`.
4. Execution of `32/32` adversarial tamper tests in `scripts/tamper_tests.py`.
5. SHA-256 verification of all files listed in `manifest.json`.
6. `PYC_COUNT=0` and `LEAK_HITS=0` (and zero `.pdf`/`.tex` files inside the repository).

## Repository Layout

- `proof.md` — full mathematical derivations, numerical tables, audit summary, and honest scope limitations.
- `log.md` — chronological research log documenting genuine catches and fixes.
- `verify.sh` — end-to-end self-verification script.
- `manifest.json` — SHA-256 manifest of all tracked repository files (excluding `manifest.json` itself).
- `scripts/` — five theorem scripts, dynamic audit script, ISO C++17 cross-check, comparator, and 32-test tamper suite.
- `data/` — structured extracted audit inputs (`audit_inputs.json`) and deterministic JSON outputs.
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log of the research tool trajectory.
- `LICENSE` — Apache-2.0 for code; CC BY 4.0 for text and data.

## Primary Sources

- A. Kala et al., *Opportunities and Challenges of Solid-State Quantum Nonlinear Optics*, `arXiv:2411.06630` (card source 1)
- Q. Shang et al., *On-chip photonic crystal dressed Rydberg exciton polaritons with enhanced nonlinearity in monolayer WS₂*, *Nat. Commun.* **16**, 10352 (2025), `doi:10.1038/s41467-025-65305-x`, [PMC12644810](https://pmc.ncbi.nlm.nih.gov/articles/PMC12644810/) (card source 2)
- Z. Wang, B. Kim, B. Zhen, and L. He, *Strongly Nonlinear Nanocavity Exciton Polaritons in Gate-Tunable Monolayer Semiconductors*, *Phys. Rev. Lett.* **136**, 146901 (2026), [doi:10.1103/gc15-qsvf](https://doi.org/10.1103/gc15-qsvf), [arXiv:2411.16635](https://arxiv.org/abs/2411.16635) (card source 3; CC BY 4.0)
- Companion and foundational references: [arXiv:2311.03750](https://arxiv.org/abs/2311.03750), [arXiv:cond-mat/0511336](https://arxiv.org/abs/cond-mat/0511336), [arXiv:1002.4341](https://arxiv.org/abs/1002.4341), [arXiv:1007.1605](https://arxiv.org/abs/1007.1605) (Bamba et al., *Phys. Rev. A* **83**, 021802(R), 2011, `doi:10.1103/PhysRevA.83.021802`), [arXiv:1712.05551](https://arxiv.org/abs/1712.05551), [arXiv:1805.04020](https://arxiv.org/abs/1805.04020), [arXiv:1903.05640](https://arxiv.org/abs/1903.05640), [arXiv:1910.11294](https://arxiv.org/abs/1910.11294), [arXiv:1910.14636](https://arxiv.org/abs/1910.14636), [arXiv:1912.12544](https://arxiv.org/abs/1912.12544), [arXiv:2204.00485](https://arxiv.org/abs/2204.00485), [arXiv:2603.23002](https://arxiv.org/abs/2603.23002), [arXiv:2603.28409](https://arxiv.org/abs/2603.28409), [arXiv:2605.29067](https://arxiv.org/abs/2605.29067).

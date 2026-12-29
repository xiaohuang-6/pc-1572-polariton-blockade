# Certified Theory, Experimental Bottlenecks, and Primary-Source Audit for PC-1572

**Problem:** [PC-1572 · Polariton blockade and single-photon nonlinearity in monolayer transition-metal dichalcogenide cavities](https://openrsi.foundation/openrsi-physics/commons/p/PC-001572/) (`PC-001572`, status: open, last checked `2026-11-30`, *Needs experiment*).

**Status and Honest Scope:** This document establishes a **partial result** toward `PC-1572`. No experimental monolayer TMD cavity has yet reported a statistically significant zero-delay correlation $g^{(2)}(0) < 1$ in the outgoing polariton mode. Recent advances—on-chip $\mathrm{WS}_2$ $2s$ Rydberg polaritons (Shang et al., *Nat. Commun.* **16**, 10352, 2025), gate-tunable $\mathrm{MoSe}_2$/SiN photonic-crystal nanocavity switching at $\sim 4\;\mathrm{fJ}$ (Wang et al., *Phys. Rev. Lett.* **136**, 146901, 2026), microscopic $\mathrm{MoS}_2$ interaction calculations (`arXiv:2603.28409`, Mar 2026), and bare-monolayer $\mathrm{MoSe}_2$ pump–probe Fermi-polaron blockade (`arXiv:2605.29067`, May 2026)—confirm that the cavity $g^{(2)}(0) < 1$ criterion remains strictly **open**. Meanwhile, the non-TMD GaAs fiber-cavity benchmark improved to $g^{(2)}(0) = 0.92(1)$ via dissipative biexciton blockade (`arXiv:2603.23002`, Mar 2026).

Below we prove **five exact theorems** verified symbolically (`SymPy 1.14.0`), in 80-dps certified intervals (`python-flint 0.9.0` Arb and `mpmath 1.4.1`), and against an independent zero-dependency ISO C++17 cross-check (`g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic`), together with a dynamic primary-source numerical audit.

---

## Theorem 1 — Exact Weak-Drive Kerr Polariton Blockade and Pure-Dephasing Thermalization

Consider a single lower-polariton (LP) mode driven coherently at detuning $\Delta = \omega_L - \omega_{\mathrm{LP}}$ with Kerr interaction $U$, energy decay rate $\gamma$ ($\Gamma_{\mathrm{LP}} = \hbar\gamma$), and Markovian pure dephasing rate $\gamma_\phi$ ($\eta = \gamma_\phi/\gamma$, $d = \Delta/\gamma$, $u = U/\gamma$):

$$H = -\Delta \hat{a}^\dagger \hat{a} + \frac{U}{2}\hat{a}^\dagger\hat{a}^\dagger\hat{a}\hat{a} + F(\hat{a}^\dagger + \hat{a}), \qquad \dot{\rho} = -i[H,\rho] + \gamma\mathcal{D}[\hat{a}]\rho + \gamma_\phi\mathcal{D}[\hat{a}^\dagger\hat{a}]\rho,$$

where $\mathcal{D}[\hat{L}]\rho = \hat{L}\rho\hat{L}^\dagger - \tfrac{1}{2}\{\hat{L}^\dagger\hat{L},\rho\}$.

### Derivation

Expanding the steady-state density matrix $\dot{\rho} = 0$ perturbatively in $F \to 0$ on the $\{|0\rangle,|1\rangle,|2\rangle\}$ subspace yields the exact chain:

1. $\left(i\Delta - \tfrac{\gamma+\gamma_\phi}{2}\right)\rho_{10} = iF$, giving $\rho_{11} = \dfrac{F^2(\gamma+\gamma_\phi)}{\gamma\left[\Delta^2 + (\gamma+\gamma_\phi)^2/4\right]}$.
2. $\left(2i\Delta - iU - \gamma - 2\gamma_\phi\right)\rho_{20} = i\sqrt{2}F\rho_{10}$, noting the pure-dephasing coefficient $\tfrac{1}{2}(2-0)^2 = 2$.
3. $\left(i\Delta - iU - \tfrac{3\gamma+\gamma_\phi}{2}\right)\rho_{21} = iF(\sqrt{2}\rho_{11} - \rho_{20})$, noting $\tfrac{1}{2}(2-1)^2 = \tfrac{1}{2}$.
4. $\rho_{22} = \dfrac{-i\sqrt{2}F(\rho_{12}-\rho_{21})}{2\gamma}$, so $g^{(2)}(0) = \lim_{F\to 0}\dfrac{2\rho_{22}}{\rho_{11}^2}$.

`scripts/prove_theorem_1.py` solves this system exactly in SymPy and cross-checks six parameter points against a full $9\times 9$ truncated Fock-space ($N_{\max}=2$) Lindblad linear solve at $F = 10^{-6}\gamma$ (max error $5.953\times 10^{-12}$ in Python/mpmath; $4.44\times 10^{-16}$ closed-form vs C++17 and $2.834\times 10^{-8}$ full $9\times 9$ C++17 Lindblad at $F=10^{-4}\gamma$).

### Certified Identities

- **Radiative limit ($\eta = 0$):**
  $$g^{(2)}(0) = \frac{d^2 + 1/4}{(d - u/2)^2 + 1/4}, \qquad g^{(2)}(0)\big|_{d=0} = \frac{1}{1+u^2}.$$
- **Unique global minimum and reciprocal symmetry ($\eta = 0$, $u > 0$):**
  $$d^* = \frac{u - \sqrt{u^2+4}}{4}, \qquad g^{(2)}_{\min}(0) = \frac{\sqrt{u^2+4}-u}{\sqrt{u^2+4}+u} = 1 - u + \frac{u^2}{2} - \frac{u^3}{8} + \frac{u^5}{128} + \mathcal{O}(u^6),$$
  with $g^{(2)}(d_{\min}) g^{(2)}(d_{\max}) \equiv 1$ and unique zero-crossing $g^{(2)}(0) = 1 \iff d = u/4$. At $u = 0.05$, optimal red detuning $d^* = -0.487656$ gives $g^{(2)}_{\min} = 0.951234$ versus $0.997506$ at $d=0$ (a `19.56x` deeper dip).
- **Necessary interaction/area bound for target dip $\varepsilon = 1 - g^{(2)}_{\min} \in (0,1)$:**
  $$u_{\mathrm{req}} = \frac{\varepsilon}{\sqrt{1-\varepsilon}} \implies A_{\mathrm{eff}} \le \frac{g_{\mathrm{LP}}}{\Gamma_{\mathrm{LP}}}\frac{\sqrt{1-\varepsilon}}{\varepsilon},$$
  since $u_{\mathrm{req}}^2 + 4 = (2-\varepsilon)^2/(1-\varepsilon)$.
- **Pure-dephasing thermalization (exact resonant expression):**
  $$g^{(2)}(0)\big|_{d=0} = \frac{8\eta^4 + 42\eta^3 + (2u^2+67)\eta^2 + (6u^2+42)\eta + 4u^2 + 9}{4\eta^4 + 28\eta^3 + (17u^2+61)\eta^2 + (22u^2+42)\eta + 4u^4 + 13u^2 + 9}.$$
  Taking $\eta \to \infty$ at fixed $u > 0$ yields $\lim_{\eta\to\infty} g^{(2)}(0) = \mathbf{2}$ (thermal bunching, not Poissonian `1`!), because Markovian pure dephasing converts coherent drive into effective incoherent pumping with bosonic enhancement $|\langle 2|\hat{a}^\dagger|1\rangle|^2 = 2$. At $U=0$, $\Delta=0$, pure dephasing alone produces bunching:
  $$g^{(2)}(0)\big|_{u=0,d=0} = \frac{4\eta^2 + 7\eta + 3}{2\eta^2 + 7\eta + 3} > 1 \quad (\eta > 0),$$
  reducing to $1$ only when $\eta = 0$. At $u=1, \eta=1, d=0$, $g^{(2)}(0) = 9/10 = 0.9$ exactly (vs $0.5$ radiative). At $u=0.05$, $\eta=0.1$ leaves only `12.47%` of the radiative dip ($g^{(2)}_{\min} = 0.99392$), and $\eta \ge 0.5$ pushes even the optimal detuning above unity ($g^{(2)}_{\min} = 1.06868$).

---

## Theorem 2 — Exchange vs Phase-Space Filling Saturation, Hopfield Optima, and EID

Consider the two-mode exciton–photon Hamiltonian

$$H = \omega_c \hat{c}^\dagger\hat{c} + \omega_x \hat{x}^\dagger\hat{x} + g(\hat{c}^\dagger\hat{x} + \hat{x}^\dagger\hat{c}) + \frac{g_{XX}}{2}\hat{x}^\dagger\hat{x}^\dagger\hat{x}\hat{x} - \frac{g_s}{2}(\hat{c}^\dagger\hat{x}^\dagger\hat{x}\hat{x} + \hat{x}^\dagger\hat{x}^\dagger\hat{x}\hat{c}),$$

with $\delta = \omega_c - \omega_x$, $\Omega_R = 2g$, and lower-polariton operator $\hat{p} = C\hat{c} - X\hat{x}$ ($C, X > 0$, $x = X^2$, $C^2 = 1-x$).

### Certified Results

1. **Exact Hopfield projection:** Substituting $\hat{c} \to C\hat{p}$ and $\hat{x} \to -X\hat{p}$ gives
   $$U_{XX} = g_{XX} X^4, \qquad U_{\mathrm{sat}} = 2 g_s X^3 C.$$
   In the two-particle basis $\{|2,0\rangle, |1,1\rangle, |0,2\rangle\}$, $\langle 1,1|-\frac{g_s}{2}\hat{c}^\dagger\hat{x}^\dagger\hat{x}\hat{x}|0,2\rangle = -\frac{\sqrt{2}}{2} g_s$, so $g_{12} = g - g_s/2$ (matching $U_{\mathrm{sat}} = 2g_s X^3 C$ to $<0.16\%$ at $g_s/g = 0.005$ in exact block diagonalization). For Kyriienko et al.'s saturable trion-boson model (`arXiv:1910.11294`), $g_{12} = g\sqrt{1 - 1/N_s}$, corresponding to $g_{s,\mathrm{eff}} = 2g(1-\sqrt{1-1/N_s})$.
2. **Exact linewidth-weighted Hopfield optima:** With $\gamma(x) = \kappa[1 + (r-1)x]$ and $r = \gamma_X/\kappa > 0$:
   - For exchange, $\dfrac{d}{dx}\dfrac{x^2}{1+(r-1)x} = \dfrac{x[2+(r-1)x]}{[1+(r-1)x]^2} > 0$ for all $r > 0$, $x\in(0,1)$: exchange nonlinearity increases monotonically toward $x\to 1$ until inhomogeneous broadening or input–output coupling limits transmission.
   - For PSF saturation, $f_{\mathrm{sat}}(x;r) = \dfrac{2x^{3/2}(1-x)^{1/2}}{1+(r-1)x}$ achieves a unique interior optimum determined by $3 + (r-5)x - 2(r-1)x^2 = 0$:
     $$x^*(r) = \frac{6}{5 - r + \sqrt{r^2 + 14r + 1}},$$
     smooth across $r=1$ with $x^*(1) = 3/4$ ($\max f_{\mathrm{sat}} = 3\sqrt{3}/8 \approx 0.64952$, $\delta/\Omega_R = 1/\sqrt{3}$), $x^*(10) = 0.57012$, $\lim_{r\to 0} x^* = 1$, and $\lim_{r\to\infty} x^* = 1/2$.
3. **EID exceptional-point collapse and diagnostic sign theorem:** From the complex coupled-oscillator eigenvalues printed in Wang et al. (`arXiv:2411.16635`),
   $$E_\pm = \frac{E_X + E_c}{2} - \frac{i(\gamma_X + \gamma_c)}{4} \pm \sqrt{g^2 + \frac{1}{4}\left[\delta - i\frac{\gamma_c - \gamma_X}{2}\right]^2},$$
   at $\delta = 0$ the exceptional point occurs at $\gamma_X - \gamma_c = 4g$ (`67.2 meV` for Wang et al.'s $g=16.8\;\mathrm{meV}$, corresponding to $\gamma_X = 68.6\;\mathrm{meV}$ when $\gamma_c=1.4\;\mathrm{meV}$, where the coalesced LP/UP FWHM is $(\gamma_X+\gamma_c)/2 = 35.0\;\mathrm{meV}$). Expanding at balanced damping $\gamma_X = \gamma_c$ gives $\partial^2 \mathrm{Re}(E_{\mathrm{LP}})/\partial\gamma_X^2 = +1/(16g)$ (blueshift) and $\partial^2 \mathrm{Re}(E_{\mathrm{UP}})/\partial\gamma_X^2 = -1/(16g)$ (redshift)—opposite signs, cleanly distinguishing EID/Rabi collapse from a pure repulsive Kerr shift (which blueshifts both branches). Using $E_{\mathrm{UP}} - E_{\mathrm{LP}} = 35.0\;\mathrm{meV}$ and $2g = 33.6\;\mathrm{meV}$, we infer $|\delta_{c-X}| = \sqrt{35.0^2 - 33.6^2} = 9.80\;\mathrm{meV}$ ($x = 0.6400$ for $\delta > 0$).
4. **Exact $N=1,2$ block diagonalization:** Verified against independent ISO C++17 Jacobi diagonalization to `1.09e-14` (`data/results_t2.json`, e.g., strong Kerr $g=10, g_{XX}=2$ gives exact anharmonicity `0.469990244208404047` vs perturbative `0.5`, a `6.00%` correction; saturable trion $N_s=100$ gives `0.0500626567399966683` vs perturbative `0.0501256289338004527`).

---

## Theorem 3 — Dissipative Biexciton Blockade, Bamba et al. (2011) Reproduction, and Controls

### 3.1 Exact Dissipative (Non-Hermitian) Biexciton Blockade

In basis $\{|0\rangle, |1\rangle, |2\rangle, |b\rangle\}$ with two-polariton coupling $g_b$ ($\langle b|H|2\rangle = g_b$), biexciton detuning $\Delta_b$, and biexciton decay $\gamma_b$ (modeling `arXiv:2603.23002`), integrating out $|b\rangle$ in the weak-drive steady state produces an exact complex effective interaction:

$$U_{\mathrm{eff}}(\Delta, \Delta_b) = U - \frac{g_b^2}{\Delta_b - 2\Delta - i\gamma_b/2}, \qquad g^{(2)}(0) = \frac{4(\Delta^2 + \gamma^2/4)}{\left|U_{\mathrm{eff}} - 2\Delta - i\gamma\right|^2}.$$

Verified against full $16\times 16$ Lindblad linear solves in 80-dps `mpmath` (`max_diff = 2.835e-12`) and ISO C++17 (`2.835e-08`). On two-photon resonance ($\Delta_b = 2\Delta = 0$) at $U = 0$:

$$g^{(2)}(0) = \frac{1}{(1 + C_b)^2}, \qquad C_b = \frac{2g_b^2}{\gamma\gamma_b}.$$

Matching the March 2026 GaAs benchmark $g^{(2)}(0) = 0.92$ (`u_Kerr = 0.08341` vs `C_b = 0.04257` at $\gamma_b = 20\gamma$) reveals a crisp **control distinction**: pure Kerr flips sign strictly once at $\Delta = +U/4$ (`0.9201` at $\Delta=-0.5\gamma$ vs `1.0869` at $\Delta=+0.5\gamma$), whereas dissipative biexciton blockade stays strictly below unity across the core $|\Delta| \le 0.5\gamma$ (`0.9626` at both $\pm 0.5\gamma$, `0.9200` at $0$), with only a tiny dispersive $\mathrm{Re}(U_{\mathrm{eff}})$ tail crossing slightly above unity far out (`1.0025` at $\pm 2.0\gamma$).

### 3.2 Reproduction of Bamba et al. (2011) for Liew–Savona Blockade and Pure-Dephasing Fragility

The threshold $J > \gamma/\sqrt{2}$ and closed-form optimal detuning and nonlinearity for the two-mode Liew–Savona (`arXiv:1002.4341`, *Phys. Rev. Lett.* **104**, 183601, 2010) interference blockade scheme are **known results** of **Bamba, Imamoğlu, Carusotto, and Ciuti** (*Phys. Rev. A* **83**, 021802(R), 2011, `doi:10.1103/PhysRevA.83.021802`, `arXiv:1007.1605`, Eqs. (7a)–(7b)). Here we **reproduce and cross-check** their Eqs. (7a)–(7b) in our Hamiltonian convention and add an exact $36\times 36$ Lindblad pure-dephasing fragility analysis.

**Convention mapping:** Bamba et al. Eq. (1) writes $\hat{H}_{\mathrm{int}} = \sum_i U_i \hat{a}_i^\dagger\hat{a}_i^\dagger\hat{a}_i\hat{a}_i$ and detuning $\Delta E_j = E_j - \hbar\omega_p$, whereas we write $\hat{H}_{\mathrm{int}} = \sum_i \frac{U_i}{2}\hat{a}_i^\dagger\hat{a}_i^\dagger\hat{a}_i\hat{a}_i$ and $\Delta = \omega_L - \omega_{\mathrm{mode}}$, so
$$U_{\mathrm{Bamba}} = \frac{U_{\mathrm{ours}}}{2}, \qquad \Delta E_{\mathrm{Bamba}} = -\hbar\Delta_{\mathrm{ours}}.$$

For two modes with tunneling $J$, common decay $\gamma$, mode 1 driven, and symmetric Kerr $U_1 = U_2 = U_{\mathrm{ours}}$ (noting, as in Bamba et al. Eqs. (6a)–(6b), that $U_1$ cancels identically when $c_{20}=0$, so only $U_2$ enters), setting $c_{20} = 0$ yields the exact complex condition (with $d_c = -d - i/2 = \Delta E/\gamma - i/2$, $j = J/\gamma$):

$$u_{\mathbb{C}} = -\frac{4 d_c^3}{2 d_c^2 + j^2}.$$

Setting $\mathrm{Im}(u_{\mathbb{C}}) = 0$ gives the biquadratic:

$$4d^4 + (6j^2 + 2)d^2 + \frac{1 - 2j^2}{4} = 0,$$

recovering the condition of Bamba et al. (`arXiv:1007.1605`) that complete destructive interference $c_{20} = 0$ exists **if and only if $J > \gamma/\sqrt{2}$**. On the repulsive ($U > 0$) branch, our closed-form detuning and nonlinearity **reproduce Bamba et al. Eqs. (7a) and (7b)** identically (verified symbolically via Eqs. (6a)–(6b) and numerically to $<10^{-50}$ in `scripts/prove_theorem_3.py`):

$$\Delta E_{\mathrm{opt}} = \pm\frac{1}{2}\sqrt{\sqrt{9J^4 + 8\gamma^2 J^2} - \gamma^2 - 3J^2}, \qquad U_{\mathrm{Bamba,opt}} = \frac{\Delta E_{\mathrm{opt}}(5\gamma^2 + 4\Delta E_{\mathrm{opt}}^2)}{2(2J^2 - \gamma^2)},$$

equivalently $d_{\mathrm{opt}}(j) = -\Delta E_{\mathrm{opt}}/\gamma = -\frac{1}{2}\sqrt{\sqrt{9j^4 + 8j^2} - 3j^2 - 1}$ and $U_{\mathrm{ours,opt}} = 2 U_{\mathrm{Bamba,opt}}$. In the large-$J$ limit ($J \gg \gamma$), this reproduces Bamba et al. Eqs. (8a)–(8b): $\Delta E_{\mathrm{opt}} \simeq \gamma/(2\sqrt{3}) \approx 0.288675\gamma$ ($d_{\mathrm{opt}} \to -1/(2\sqrt{3})$) and $U_{\mathrm{Bamba,opt}} \simeq \frac{2}{3\sqrt{3}}\gamma^3/J^2$ ($U_{\mathrm{ours,opt}} \simeq \frac{4}{3\sqrt{3}}\gamma^3/J^2$). At $J/\gamma = 3$, we obtain $d_{\mathrm{opt}} = -0.27475$ ($\Delta E_{\mathrm{opt}} = +0.27475\gamma$) and $U_{\mathrm{ours,opt}} = 0.08569\gamma$, so $U_{\mathrm{Bamba,opt}} = U_{\mathrm{ours,opt}}/2 = 0.04284\gamma$, matching Bamba et al. Fig. 1(b) ($\Delta E = 0.275\gamma$, $U = 0.0428\gamma$).

**Added pure-dephasing fragility analysis:** Exact $36\times 36$ Lindblad solves ($N_{\mathrm{tot}}\le 2$) quantify the scheme's extreme fragility to pure dephasing: at $J/\gamma = 3$ ($d_{\mathrm{opt}} = -0.27475$, $U_{\mathrm{ours,opt}} = 0.08569\gamma$, $U_{\mathrm{Bamba,opt}} = 0.04284\gamma$), $\eta_\phi = 0$ gives $g^{(2)}(0) = 1.21\times 10^{-9}$, $\eta_\phi = 0.01$ jumps to `0.5688`, $\eta_\phi = 0.05$ bunches to `1.5846`, and $\eta_\phi = 0.1$ reaches **`1.9863`** (peaking at `2.2505` near $\eta_\phi = 0.5$). Thus unconventional blockade cannot rescue a dephasing-broadened TMD cavity.

### 3.3 Four Control-Falsification Signatures for PC-1572

1. **Detuning scan:** Kerr antisymmetry with zero-crossing at $\Delta = +U/4$ vs symmetric core dip for dissipative biexciton blockade.
2. **Hopfield detuning scan:** $|X|^4$ (exchange) vs $|X|^3|C|$ (PSF saturation) vs $|X|^0$ (spurious cavity background).
3. **Electrostatic gating:** Tuning into the doped weak-coupling regime collapses $\Omega_R$ and forces $g^{(2)}(0) \to 1$ (as in `arXiv:2411.16635`).
4. **Drive-power scan:** Increasing $\bar{n}$ past $\gamma/U$ (or EID onset) drives $g^{(2)}(0) \to 1$.

---

## Theorem 4 — Exact Two-Time $g^{(2)}(\tau)$ and Detector Timing-Jitter Bottleneck

From the conditional state $|\psi_c(\tau)\rangle = e^{-iH_{\mathrm{eff}}\tau}\hat{a}|\psi_{\mathrm{ss}}\rangle$ in the weak-drive radiative Kerr model ($\tau$ in units of $1/\gamma = \tau_p = \hbar/\Gamma_{\mathrm{LP}}$), SymPy proves:

$$g^{(2)}(\tau) = \left|1 + (c_r - 1)e^{(id - 1/2)|\tau|}\right|^2, \qquad c_r = \frac{d + i/2}{d - u/2 + i/2}.$$

Crucially, at resonance ($d = 0$) the correlation envelope is **not** a single exponential $e^{-|\tau|}$:

$$g^{(2)}(\tau)\big|_{d=0} = 1 - \frac{u^2}{1+u^2}\left(2e^{-|\tau|/2} - e^{-|\tau|}\right).$$

Cross-checked against direct RK4 quantum-regression ODE integration (`max_diff = 4.468e-12`). Convolving with a Gaussian HBT start–stop timing jitter ($\mathrm{FWHM}_{\mathrm{IRF}} = 2\sqrt{2\ln 2}\,\sigma_{\mathrm{HBT}}$, $s = \gamma\sigma_{\mathrm{HBT}}$) gives the exact closed form:

$$g^{(2)}_{\mathrm{meas}}(0) = 1 + 2\operatorname{Re}\!\left[A\,\operatorname{erfcx}\!\left(\frac{\lambda s}{\sqrt{2}}\right)\right] + |A|^2 \operatorname{erfcx}\!\left(\frac{s}{\sqrt{2}}\right), \qquad A = c_r - 1,\; \lambda = \frac{1}{2} - id.$$

Verified to **`1.054e-81`** against 80-dps `mpmath.quad` and **`6.66e-15`** against 64-point composite Gauss–Legendre quadrature in ISO C++17. For $d = 0$ and $s \gg 1$, visibility decays as:

$$\frac{1 - g^{(2)}_{\mathrm{meas}}(0)}{1 - g^{(2)}(0)} \sim \frac{3\sqrt{2/\pi}}{\gamma\sigma_{\mathrm{HBT}}} \approx \frac{2.39365}{\gamma\sigma_{\mathrm{HBT}}}.$$

No sign reversal to bunching occurred along $d = d^*(u)$ across $u\in\{0.05,0.5,1.0\}$, $s\in[0,80]$ (`sign_reversal_observed_at_d_opt: false`).

| Platform (Source) | $\Gamma_{\mathrm{LP}}$ ($\mu\mathrm{eV}$) | $\tau_p$ (ps) | $\gamma\sigma$ ($\sigma=30\;\mathrm{ps}$) | Retained dip ($d=0$, 30 ps) | Retained dip ($d=0$, 5 ps) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GaAs fiber cavity (`arXiv:2603.23002`) | `16.7` | `39.41` | `0.761` | **`91.61%`** | `99.64%` |
| GaAs fiber cavity (`arXiv:1805.04020`, nom.) | `60.0` | `10.97` | `2.735` | `61.10%` | `96.31%` |
| $\mathrm{MoSe}_2$ bare cavity (`arXiv:1910.14636`) | `400` | `1.646` | `18.23` | `12.94%` | `57.58%` |
| $\mathrm{MoSe}_2$ SiN PhC LP (`arXiv:2411.16635`) | `1800` | `0.366` | `82.04` | **`2.92%`** | `17.07%` |
| $\mathrm{WS}_2$ 2s bare exciton (`PMC12644810`, 4 K) | `6500` | `0.101` | `296.3` | `0.81%` | `4.84%` |

*(Full 4-jitter grid, including `u = 0.05` and `u = 0.0834` benchmark values at `d = 0` and `d = d^*`, is recorded in `data/results_t4.json`.)*

---

## Theorem 5 — HBT Statistical Power, Integration-Time Scaling, and TMD Feasibility Frontier

For zero-delay coincidences $N_0 \sim \mathrm{Poisson}(g_0 N_\infty)$ and $M$ uncorrelated side bins $N_{\mathrm{side}} \sim \mathrm{Poisson}(M N_\infty)$, achieving $Z$-sigma separation from $g^{(2)} = 1$ requires:

$$N_\infty \ge Z^2 \frac{g_0 + g_0^2/M}{(1-g_0)^2}, \qquad T_{\mathrm{int}}(Z) = \frac{N_\infty}{\eta_{\mathrm{tot}}^2 \gamma^2 \bar{n}^2 \Delta t}.$$

In the jitter-limited weak-Kerr regime ($\Delta t = \sigma_{\mathrm{HBT}}$, $1-g_0 = c\,U/(\gamma^2\sigma_{\mathrm{HBT}})$), SymPy proves the exact scaling law:

$$T_{\mathrm{int}} \propto \frac{Z^2\,\gamma^2\,\sigma_{\mathrm{HBT}}}{\eta_{\mathrm{tot}}^2\,\bar{n}^2\,U^2}$$

(logarithmic exponents $+2, +1, -2, -2, -2$ verified symbolically). Narrowing $\Gamma_{\mathrm{LP}}$ by $10\times$ cuts integration time by **$100\times$** even at fixed jitter; shrinking $A_{\mathrm{eff}}$ by $10\times$ also cuts it by **$100\times$**.

Evaluated at parametric benchmark $\eta_{\mathrm{tot}} = 10^{-3}$, $\bar{n} = 0.01$, $M = 20$, $Z = 5$ (explicitly separated from experimental claims; quantum-noise lower bounds ignoring dark counts, systematic drift, and SNSPD dead-time saturation):

| Scenario (`g_basis`, `A_eff`, $\Gamma_{\mathrm{LP}}$) | $U/\Gamma$ | $g^{(2)}_{\mathrm{true,min}}$ | $g^{(2)}_{\mathrm{meas}}$ (30 ps, $d^*$) | $g^{(2)}_{\mathrm{meas}}$ (5 ps, $d^*$) | Single-arm rate | $T_{\mathrm{int}}(5\sigma, 30\;\mathrm{ps})$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GaAs-2026 (`10`, `3.7 μm²`, `16.7 μeV`) | `0.1618` | `0.8507` | `0.8648` | `0.8513` | `0.254 MHz` | `0.178 h` |
| GaAs-2019 (`39`, `3.0 μm²`, `60 μeV`) | `0.2167` | `0.8055` | `0.8950` | `0.8133` | `0.912 MHz` | `0.024 h` |
| $\mathrm{WS}_2$ 2s Dev.1 (`49`, `1.0 μm²`, `6.5 meV`) | `0.00754` | `0.9925` | `0.999959` | `0.999757` | `98.8 MHz`* | `15.2 h` |
| $\mathrm{WS}_2$ 2s Dev.1 actual PhC (`49`, `1.0 μm²`, `12.75 meV`) | `0.00384` | `0.9962` | `0.999989` | `0.999937` | `193.7 MHz`* | `58.3 h` |
| $\mathrm{MoSe}_2$ trion (`37`, `1.0 μm²`, `4.0 meV`) | `0.00925` | `0.9908` | `0.999919` | `0.999515` | `60.8 MHz`* | `10.1 h` |
| $\mathrm{MoSe}_2$ polaron (`0.5`, `1.0 μm²`, `1.0 meV`) | `0.00050` | `0.9995` | `0.999982` | `0.999895` | `15.2 MHz`* | `3437 h` |
| $\mathrm{MoSe}_2$ PhC + $g=49$ (`49`, `0.15 μm²`, `1.8 meV`) | `0.1815` | `0.8342` | `0.99663` | `0.97981` | `27.3 MHz`* | `0.029 h` |
| **Target TMD design** (`49`, `0.15 μm²`, `100 μeV`) | **`3.267`** | **`0.0794`** | **`0.5969`** ($d=0$) | **`0.1573`** | `1.52 MHz` | **`0.00038 h` (1.37 s)** |

*\*Exceeds typical single-SNSPD linear count rate ($\sim 10\;\mathrm{MHz}$); dip amplitudes below $10^{-3}$ are also vulnerable to systematic laser/dark-count drift.*

Independent deterministic 500,000-trial ISO C++17 Monte Carlo at $(g_0 = 0.90, N_\infty = 2500, M = 20)$ matches analytics with mean error `4.22e-06`, variance relative error `1.75e-03`, and $Z$-score relative error `8.30e-04` (`5.1515` vs `5.1557`).

---

## Dynamic Primary-Source Audit Summary

`scripts/audit_literature.py` evaluates `13` `checked_by_calculation` entries directly from `data/audit_inputs.json` with zero hardcoded `verified`/`confirmed` booleans (**`11` dynamically flagged**, `2` unflagged: `AUD-02` `14.33` / `13.86` vs `14.4 ± 6.8`, `AUD-12` `0.5/0.01 = 50.0` exact), plus `17` `manual_reading_only` entries (including `MAN-17`, Bamba et al. 2011 `arXiv:1007.1605`). Key flags:

- `AUD-01` (Shang 2025): `dev1 = 10.00 ± 2.94`, `dev2 = 5.88 ± 1.04`, unweighted mean `7.94 ± 1.56` vs reported `8.0 ± 2.3` (`32.1%` error-bar difference; inverse-variance weighted mean `6.34 ± 0.98`).
- `AUD-03` (Shang 2025): strong-coupling margins `RT_1s = 4.10 meV (2.05σ)` and `4K_2s = 3.95 meV (2.63σ)`—both below `3σ` above $(\gamma_{\mathrm{exc}}+\gamma_{\mathrm{cav}})/2$.
- `AUD-04` (Wang 2026): `4 fJ` at `1.629 eV` is `15,326` photons (`1.533x` printed `~10^4`).
- `AUD-05` (Wang 2026): $\hbar/1.8\;\mathrm{meV} = 0.3657\;\mathrm{ps}$ (field $2\hbar/\Gamma = 0.7313\;\mathrm{ps}$) vs reported `~1 ps` (`2.735x`).
- `AUD-06` (Wang 2026): $E_{\mathrm{UP}} - E_{\mathrm{LP}} = 35.0\;\mathrm{meV}$ vs $2g = 33.6\;\mathrm{meV}$ implies $|\delta_{c-X}| = 9.80\;\mathrm{meV}$ exact Pythagorean triple.
- `AUD-07` (Gu 2021): $(25.1/5.8)^2 = 18.73 \pm 9.28$ vs reported `~16` (`17.05%` higher).
- `AUD-08` (Peterson 2026): ratio `11.83 ± 2.01 > 10` verified (area `140.0x`, `336.1x` at $E_F=9\;\mathrm{meV}$), flagged as bare-monolayer pump–probe absorption blockade rather than cavity $g^{(2)}(0)$.
- `AUD-09` (Delteil 2019): `0.95 ± 0.02` is `2.50σ` below unity (`p = 0.00621`); $U_{pp}A = 39 \pm 18$ vs `40 μeV μm²`.
- `AUD-10` (Schnüriger 2026): GaAs benchmark improved to `0.92(1)` (`8.00σ` below unity; `1.34σ` below 2019) via dissipative biexciton blockade; `PC-1572` (TMD) remains open.
- `AUD-11` (Emmanuele 2020): $\hbar/0.4\;\mathrm{meV} = 1.646\;\mathrm{ps}$ (field `3.291 ps`) vs reported `~4 ps`.
- `AUD-13` (Muñoz-Matutano 2019): single-slice `0.97 ± 0.04` is `0.75σ` below unity (`p = 0.227`).

## Honest Limitations

1. This is strictly a theoretical and numerical **partial result**; closing `PC-1572` requires a real monolayer TMD cavity experiment achieving statistically significant $g^{(2)}(0) < 1$ with the controls in Theorem 3.3.
2. Integration times in Theorem 5 are quantum-noise lower bounds for a single CW resonant mode, omitting detector dark counts, laser amplitude/phase noise, SNSPD dead-time saturation above $\sim 10\;\mathrm{MHz}$, and multi-photon drive saturation.
3. No PDFs, `.tex` sources, or copyrighted text are redistributed; all numeric inputs are recorded with exact provenance in `data/audit_inputs.json`.

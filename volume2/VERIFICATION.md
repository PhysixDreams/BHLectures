# Verification protocol and log

## Protocol (every chapter)
1. **Symbolic check** of every boxed formula and every non-trivial step by an independent computation (SageMath/SageManifolds when available, SymPy otherwise); scripts in `sage/<chapter>_*.{ipynb,py}`, listed in Appendix E.
2. **Numerical check** against published values where they exist (QNM tables, amplification factors, fluxes, emission rates).
3. **Second derivation** by a different route for key results.
4. **Limits**: a → 0, ℓ → ∞, Newtonian, extremal; dimensional analysis.
5. **Independent review** of the finished chapter (proofs, hypotheses, cross-references to Vol. 1) by a reviewer that has not seen the drafting.
6. **Build**: full LaTeX compilation without undefined reference; every `\Iref` resolved.
7. **Bibliography**: no entry enters `ref2.tex` without its DOI/arXiv identifier having been checked online.

## Log
| Date | Chapter | Item | Check | Result |
|---|---|---|---|---|
| 2026-12-14 | infrastructure | cross-volume references | Vol. 1 compiled in draft mode at commit bd51ed0 (2509 labels); `\IProp{p:sta:xi_tangent_H}` → 5.2, `\IEq{e:evo:Hawking_temp}` → (16.62) | OK |
| 2026-12-14 | 1 (npf) | commutators (1.37), Weyl components (1.44), 18 NP field equations (1.53), 8 Bianchi identities (1.54, incl. matter terms), Weyl-scalar transformation laws, invariance of I, J, discriminant = 256(I³ − 27J²) | `sage/npf_abstract.py`: formal derivation from R^a_{bcd}(Γ) with spin coefficients as symbols, no metric | OK (all hand-written standard forms matched at first run) |
| 2026-12-14 | 1 (npf) | derivative table of tetrad vectors, prime operation, Goldberg–Sachs algebra (−10Ψ₁² = 0), Sachs ⇒ Raychaudhuri of Vol. 1 | `sage/npf_extra.py` | OK |
| 2026-12-14 | 1 (npf) | end-to-end numerical test (40 digits): non-vacuum metric without symmetry + generic tetrad: commutators, 18 NP eqs, 8 Bianchi eqs, class I/III laws of spin coefficients, div ℓ, C² = 16 Re I | `sage/npf_concrete.py` part A–C | OK, residuals < 1e-35 |
| 2026-12-14 | 1 (npf) | Kerr/Kinnersley: 12 spin coefficients, Ψ₂ = −m/(r − ia cosθ)³, type-D relations, Killing tensor, link with ℓ, k of Vol. 1, Carter tetrad, Schwarzschild limit | `sage/npf_concrete.py` part D | OK |
| 2026-12-14 | 1 (npf) | LaTeX of Eqs. (1.53)–(1.54) generated from the checked expressions | `sage/npf_texgen.py` | OK |
| 2026-12-14 | 1 (npf) | Kerr/Kinnersley quantities as symbolic identities in (r, θ, m, a): null tetrad, 12 spin coefficients, Ricci-flatness, Ψ₀…Ψ₄, Killing equation for K, Carter tetrad | `sage/npf_kerr_symbolic.py` (25 s) | OK |
| 2026-12-14 | 1 (npf) | Kerr in a class I+II rotated tetrad (all Ψₙ ≠ 0): 8 vacuum Bianchi identities as printed + 18 field equations | `sage/npf_concrete.py` part D | OK, residual 2e-40 |
| 2026-12-14 | 1 (npf) | independent review of the whole chapter by a separate reviewer (no access to the drafting): 16 findings (1 false literature claim, 1 overstated corollary, 4 gaps, 10 minor), no error found in any formula or proof step | review report | all 16 addressed (see below) |
| 2026-12-14 | 1 (npf) | bibliography: 15 new entries checked against Crossref (DOI, authors, title, journal, volume, page); 7 entries copied verbatim from Vol. 1 | Crossref API | OK; not checked online: original (non-DOI) citations of Petrov 1954 (Uch. Zapiski Kazan) and Goldberg–Sachs 1962 (Acta Phys. Polon.) — quoted from memory alongside their verified GRG republications |
| 2026-12-14 | 2 (lin) | δΓ, d²Γ/dε², δRiem, δRic (two forms), δR, δG, δRic[£_ξ g] = £_ξ Ric, V′ = V + □ξ + Ric·ξ, R⁽²⁾ (compact form) on a generic non-vacuum metric; δG on Ricci-flat background, linearized Bianchi identity, ∇·w = (h₂·δG[h₁] − h₁·δG[h₂])/16π and w = δ₁θ(h₂) − δ₂θ(h₁) on Schwarzschild | `sage/lin_check.py` (mpmath, 40 digits) | OK, residuals < 1e-38 |
| 2026-12-14 | 2 (lin) | NP Maxwell equations with sources (as −½ (div ± cyclic) combinations), tetrad components of F and T | `sage/lin_maxwell_np.py` (formal, spin coefficients as symbols) | OK |
| 2026-12-14 | 2 (lin) | second-order gauge transformation, TT reduction, Ψ₀…Ψ₄ of a plane wave, rotation law, ⟨R⁽²⁾⟩ and T^GW for plane waves | `sage/lin_flat.py` (symbolic) | OK |
| 2026-12-14 | 2 (lin) | independent review by a separate reviewer with its own code (Taylor-series curvature code, NP Maxwell on a generic tetrad, Isaacson general-gauge formula on plane waves): no wrong formula, sign or factor; 17 findings (1 wording error, 8 gaps, 8 minor) | review report | all addressed (see below) |
| 2026-12-14 | 2 (lin) | bibliography: 9 new entries checked against Crossref; 4 copied verbatim from Vol. 1 | Crossref API | OK |
| 2026-12-15 | A (swh) | dyad connection, two forms of ð̊, ð̊′, ð̊′ð̊ and ð̊ð̊′ formulas, commutator (generic η, generic s); covariant expressions (s = ±1, ±2); all ₛY_ℓm with ℓ ≤ 3 built from the definition: ladder relations, eigenvalue equation, conjugation, parity, orthonormality (quadrature), sum rule, Rodrigues-type formulas, closed-form sum, table; vector/tensor harmonics vs ₛY_ℓm, traces, divergences | `sage/swh_check.py` (SymPy + mpmath, 40 digits) | OK |
| 2026-12-15 | A (swh) | independent review by a separate reviewer with its own code (incl. closed-form sum for all |s| ≤ ℓ ≤ 4, all 16 table entries): no wrong formula; 15 findings (4 gaps, 11 minor) | review report | all addressed (see below) |
| 2026-12-15 | A (swh) | bibliography: 5 new entries checked against Crossref (+ arXiv number of Martel–Poisson via arXiv API) | Crossref / arXiv API | OK |
| 2026-12-15 | 3 (psc, part 1) | scalar master equation; Maxwell equations for the potential (both parities, generic ℓ, 𝗆 = 0); gauge laws via £_ξ g; δRic from scratch for RW-gauge perturbations (generic ℓ, 𝗆 = 0): structure, 𝒫_t, 𝒫_r, 𝒫, 𝒟, ℬ_t, ℬ_r, 𝒜_tr, 𝒜_tt, 𝒜_rr, 𝒞; RW equation, CPM identities, reconstruction, odd Bianchi relation; Zerilli identity, K and H₁ identities, reconstruction and converse (exact rational evaluation on jets); V^Z, V^RW = W² ± dW/dr_* + κ; explicit Y²² check of all components | `sage/psc_check.py` (SymPy) | OK |
| 2026-12-16 | 3 (psc, part 1) | independent review by a separate reviewer with its own code (δRic from δΓ as a tensor, 𝗆 ≠ 0 cases (2,1), (2,2), (3,−2), (3,1), (4,3), (1,1); all identities; figure data): no wrong formula; 19 findings (2 minor errors, 8 gaps, 9 minor) | review report | all addressed (see below) |
| 2026-12-15 | 3 (psc, part 1) | bibliography: 9 new entries checked against Crossref | Crossref API | OK |
| 2026-12-16 | 3 (psc, part 2) | Chandrasekhar transformation (potential identities, intertwining, 𝖢_∓𝖢_±, algebraically special solutions and vanishing of δΨ₄/δΨ₀ on them); ℓ = 0 equations and mass-shift solution; ℓ = 1 odd equations, solution, comparison with linearized Kerr; ℓ = 1 even equations (incl. 𝒜_rr), resolution steps, pure-gauge identification; δR_{αβμν} (indices down) from scratch: δΨ₄, δΨ₀ for both parities | `sage/psc_check.py` Secs. 8–10 | OK |
| 2026-12-16 | 3 (psc, part 2) | independent review with own code (δRiem from δΓ; harmonics (2,0), (2,1), (2,2), (3,−2); ℓ ≤ 1 contributions to δΨ₄, δΨ₀; comparison of waveform and flux with Martel–Poisson Eqs. (6.14)–(6.15)): no wrong formula; 16 findings (8 gaps, 8 minor) | review report | all addressed (see below) |
| 2026-12-16 | 3 (psc, part 2) | bibliography: 3 new entries checked against Crossref | Crossref API | OK |
| 2026-12-16 | B (ode) | Jost solutions: Volterra equation solved by quadrature vs Frobenius series at the horizon (Regge–Wheeler, real ω and −0.2 ≤ Im ω ≤ 0.2), bounds on φ − 1 and φ′; change ζ = 1/z; exponents of the RW equation at r = 0, 2m, ∞; coefficient a₁; Frobenius series solves the ODE (18 digits, also for Im ω < −1/(4m)); irregular point: λ, μ, equation for g and recurrence for R^up; A^in, A^out: flux identity, integral formulas, inequalities, high-frequency expansion (several (ℓ, s)); Riemann equation and reduction to the hypergeometric one (symbolic); static RW solutions; hypergeometric bases, Euler integral, Gauss, Pfaff, Euler, both connection formulas (8 random complex parameter sets, 30 digits); Pincherle (constant coefficients incl. closed forms, Bessel), Leaver-type form; Liouville transformation, LG error bounds (2 examples), control integrand expansion, WKB connection formula on the Airy function | `sage/ode_check.py` (40 s) | OK |
| 2026-12-16 | B (ode) | independent review with own code (sympy/mpmath: all displayed formulas; Volterra vs Frobenius down to Im ω = −0.245; 25 random hypergeometric parameter sets; Airy check of the WKB formula): no wrong displayed formula; 30 findings (3 false statements in the prose, 15 gaps/missing hypotheses, 12 minor) | review report | all addressed (see below) |
| 2026-12-16 | B (ode) | bibliography: 6 new articles checked against Crossref (Gautschi 1967, Leaver 1985, Deift–Trubowitz 1979, Bonelli et al. 2023, Aminov–Grassi–Hatsuda 2022; + DLMF URL); 4 books (Coddington–Levinson, Olver, Bender–Orszag, Ronveaux) cited from memory | Crossref API | OK |
| 2026-12-17 | 4 (qnm, part 1) | Wronskian identity for the Chandrasekhar transformation; Pöschl–Teller: reduction to the hypergeometric equation, mode functions, A^in/A^out (flux identity, asymptotics); Leaver: equation for y(u), recurrence coefficients, formal asymptotics of a_k, numerical behaviour of a dominant and of the minimal solution, normalization (2me)^ρ against the Frobenius series; 36 quasinormal frequencies (continued fraction with n inversions), 18 compared with literature values (10⁻⁶ on 2mω); zeros of Wr[R^in, R^up] computed independently (Frobenius series at the horizon + integration of R^up along r = 3m + iy): agreement 2·10⁻⁷ for 6 modes; parabolic barrier (n ≤ 3); Schutz–Will values and errors; eikonal limit (ℓ = 20, 40; n ≤ 2; s = 0, 2), photon-sphere quantities; numbers quoted in the text | `sage/qnm_check.py` (106 s) | OK |
| 2026-12-17 | 4 (qnm, part 1) | independent review with own code: Leaver ODE re-derived for general m; all 36 table entries recomputed (max deviation 5·10⁻⁷, rounding); overtone labels confirmed by grid search for 4 (s, ℓ); Pöschl–Teller A^in vs direct integration (also complex ω); 𝒲_RW = 𝒲_Z at complex frequencies (10⁻¹²) and zeros of both vs Leaver (10⁻¹³, incl. Re ω < 0); coefficient asymptotics up to k = 5·10⁴; Schutz–Will column; eikonal error O(1/L). No wrong formula or number; 23 findings (3 inaccurate statements, 10 gaps, 10 minor) | review report | all addressed (see below) |
| 2026-12-17 | 4 (qnm, part 1) | bibliography: 13 new entries checked against Crossref | Crossref API | OK |
| 2026-12-20 | 4 (qnm, part 2) | overtones n ≤ 7 (ℓ = s = 2); cut function K(σ) from its definition (R^{up+} along a complex-r ray) for 4 values of (s, ℓ): exponent 2ℓ+2, sign, coefficient k_{sℓ}; leading coefficient c_{sℓ} of the static solutions (ℓ ≤ 4); time-domain evolutions (second-order scheme): fitted ringdown frequency (10⁻⁵), n = 0 term of the residue formula vs evolution (0.24 %), excitation factor B₀ (matches the literature value to 2·10⁻⁶), tail exponents and amplitudes (s = ℓ = 2: −7.02, 1.6 %; scalar ℓ = 0, 1: −3.02, −5.01, 1 %, 0.5 %) | `sage/qnm_time.py` (29 s) | OK |
| 2026-12-20 | 4 (qnm, part 2) | independent review with own code (mpmath, 30–45 digits; own evolutions): table of overtones, K(σ) for 6 values of (s, ℓ) down to σ = 6·10⁻⁴ (ratio to the stated law → 1), tail amplitudes and signs incl. the t⁻⁴ law for ψ₁ = 0, B₀ and the n = 0 term, hyperboloidal wave equation. 18 findings: 1 wrong example (static solution for s = 0, ℓ = 1, which spoiled one quoted comparison), 1 labelling inconsistency in the asymptotic formula, 4 inaccurate statements, 4 gaps, 8 minor | review report | all addressed (see below) |
| 2026-12-20 | 4 (qnm, part 2) | bibliography: 22 new entries checked against Crossref | Crossref API | OK |

## Review findings on Chapter 1 and their resolution (14 Dec 2026)
1. Killing tensor "general feature of type D vacuum spacetimes" — false as stated (Walker–Penrose give a *conformal* Killing tensor in general). **Fixed**: statement restricted to what Walker–Penrose prove.
2. Corollary of Goldberg–Sachs stronger than the theorem. **Fixed**: restricted to open sets with C ≠ 0 and constant Petrov type, local statement.
3. Deformation rate/shear tensor imported from Vol. 1 without the existence of cross-sections. **Fixed**: Θ defined pointwise by q q ∇ℓ (Vol. 1 Eq. for Θ), link with cross-sections stated conditionally; "shear-free" defined.
4. Kerr NP quantities only checked numerically at one point. **Fixed**: fully symbolic script `npf_kerr_symbolic.py`.
5. Two facts on tetrad changes used but not proved. **Fixed**: new Property "general change of null tetrad" with proof.
6. Link with Vol. 1's "doubly degenerate principal null direction" not established. **Fixed**: new remark with proof of the equivalence with Ψ₀ = Ψ₁ = 0.
7–16. Minor points (bookkeeping of where Ricci-flatness is used, sign of Im part in the cube root of −m/Ψ₂, axis excluded from the tetrad domain, notation clashes ω/σ_ab/m^θ, counting sentence, future-directedness and m ↔ m̄ in Goldberg–Sachs, class-I invariance wording, figure caption, Debever–Penrose terminology, description of the numerical tests). **All fixed.**

## Review findings on Chapter 2 and their resolution (14 Dec 2026)
1. Proof of the symplectic-current property: spurious factor "16π" in a sentence. **Fixed.**
2. Identity ω = w·ε only "checked by computer" (and unproved in Vol. 1). **Fixed**: full hand derivation added (variation of √−g H^α, cancellation of the connection terms, identification of the five terms of P).
3. ∇·T^GW ≃ 0 derived from rule (R1), which is too weak at the relevant accuracy. **Fixed**: now derived from the exact identity ∇·t = 0 and a new admitted rule (R3) (averaging commutes with ∇).
4. ∇·t = 0 attributed to the linearized Bianchi identity (would require existence of a second-order solution). **Fixed**: proved from the Bianchi identity of g + εh at order ε²; gauge non-invariance of R⁽²⁾ made explicit.
5. Flows of non-complete vector fields used as global diffeomorphisms. **Fixed**: generators with compact support; Stewart–Walker equivalence argued by locality of the Lie derivative.
6. NP Maxwell equations delegated to computer algebra. **Flagged** explicitly as computer-assisted in the proof.
7. Remark on the gauge ∇·h = 0, h = 0 on a curved background: hidden constraint on the initial data of ξ, wrong MTW section. **Fixed**: restricted to vacuum perturbations, result explicitly admitted (ref. Isaacson I).
8. Integration of the tidal equation: missing initial condition. **Fixed.**
9. □V = 0 asserted in a remark. **Fixed**: two-line proof added.
10. n ≥ 2 → n ≥ 3. **Fixed.**
11–17. Minor: symbol clashes (small tensor k → γ, pure-gauge generator vs Killing vector, current j vs δ²g noted), definition of ζ by second derivative, extension of the TT reduction to arbitrary profiles without Fourier transform, Im φ₁, orientation of Σ, Cartesian vs spherical Minkowski tetrad, history (Hilbert/De Donder/Lanczos, Sachs, Pirani date). **All fixed**; remaining tolerated clashes: ζ^i (coordinate separation) vs ζ (second-order generator), P^α vs P^{αβγδμν}, n^i/n vs dimension n, φ_ε/ψ_ε vs Maxwell scalars — all local and unambiguous in context.

## Review findings on Appendix A and their resolution (15 Dec 2026)
1. Complex dyads defined only through the standard dyad (nothing defined at the poles, domain undefined). **Fixed**: intrinsic definition on an open set (m·m = 0, m·m̄ = 1, iε̊(m, m̄) = 1), relation m′ = e^{iχ}m off the poles, existence of dyads regular at a pole.
2. Smoothness of products of smooth spin-weighted functions used but not established. **Fixed** (component of T_η ⊗ T_ζ).
3. Completeness: sense of convergence not stated; admitted analytic point resting on an unproved growth claim. **Fixed**: uniform convergence stated and justified; the proof now goes through the scalar series G with η̃ = ð̊^s G, the only admitted input being the (recalled) convergence properties of ordinary spherical-harmonic expansions, including the converse statement, now listed explicitly.
4–5. Closed-form sum: range of validity in s, `\stated` tag, and (−1)^m factor with respect to Eq. (3.1) of Goldberg et al. **Fixed.**
6–9. Overstated/inaccurate statements (normalization "universally adopted", "restriction of ð", sign in the Leibniz comment, priority of Newman–Penrose). **Fixed.**
10–15. Minor: hypotheses (real/complex fields, differentiability), vanishing of tensor harmonics for ℓ ≤ 1, notation (x vs Cartesian X, η′ → ζ, u → τ, bold Y/X for vectors and tensors, m), cross-reference to Vol. 1, wording of the computer-check section, CONVENTIONS/PLAN updates. **All fixed.**

## Review findings on Chapter 3 (part 1) and their resolution (16 Dec 2026)
1. Complex version of the conservation law of W_V misstated. **Fixed** (right-hand side ∂_{r*} Re(conj(ψ̇) ∂_{r*}ψ)).
2. Gauge laws for G and h₂ stated for all ℓ although these coefficients do not exist for ℓ = 1. **Fixed** (ranges of validity stated; hats instead of primes for gauge-transformed quantities).
3. Term-by-term differentiation of harmonic series in (t, r) not justified. **Fixed**: paragraph in Sec. 3.2.3 (coefficients as integrals, differentiation under the integral sign).
4. Mode-by-mode reduction not stated in the electromagnetic proof. **Fixed.**
5. "F = dA excludes only the magnetic monopole" relied on de Rham cohomology without flag. **Fixed**: precise statement, tagged `\stated`.
6. Ladder relation L_± Y quoted without flag; complex-linear extension implicit; non-uniqueness of the m = 0 writing. **Fixed** (tag `\stated`, explicit sentences).
7. Lemma said to be applied to four operators but used only for δRic. **Fixed.**
8. Uniqueness of the maximum of V^(2), root location for V^(0). **Fixed** (proofs added); V^Z maximum declared numerical.
9. Bianchi dependence asserted, not shown. **Fixed** for the odd sector (explicit identity, verified in the script); for the even sector the text now says the explicit relations are not needed.
10. Decoupling statement restricted to ℓ ≥ 2. **Fixed.**
11–19. Minor: `\stated` tags, Vol. 1 section for the tortoise coordinate, sign conventions in the comment on radial fields, which energy is positive definite, reality conditions in the φ₁ remark, scope of the Y²² check (script extended to all components), notation clashes (operator 𝒪 vs coefficient 𝒟, θ-derivative, N₁/N₂ in Appendix A), introduction, historical note. **All fixed**, except the tolerated overlaps listed in PROGRESS.md.

## Review findings on Chapter 3 (part 2) and their resolution (16 Dec 2026)
1. ℓ ≤ 1 contributions to δΨ₄, δΨ₀ not shown to vanish. **Fixed** (argument added to the proof).
2–3. Even dipole: 𝒜_rr used but not displayed; premature "general solution" claim. **Fixed** (expression added and checked in the script; logic reworded).
4. Odd dipole for 𝗆 = ±1 asserted. **Fixed** (rotation-covariant form h_tA = −(2/r) ε̊_A^B D̊_B(δJ·n)).
5–6. Remark on algebraically special solutions inaccurate/incomplete. **Fixed**: closed forms (λ_ℓ + 6m/r) e^{−β_ℓ v}, (λ_ℓ + 6m/r) e^{β_ℓ u}, proof that they solve the RW equation, δΨ₄ = 0 / δΨ₀ = 0 on them (checked in the script), correct statement of their behaviour; "counterpart" claim restricted.
7. R^up coefficients: wrong argument. **Fixed** (Wronskian of R^in and R^up; independence proved).
8. Role of gauge invariance in the comparison with TT-gauge plane waves. **Fixed** (explicit, admitted existence of an asymptotically TT gauge tagged `\stated`).
9–16. Minor: `\stated` tags, meaning of ∼ for two-term asymptotics, reality conditions, notation (p, q, k₁, k₂; Wr for the Wronskian; m̊ for the unit-sphere dyad; notation box for 𝖶_ℓ, 𝖢_±, β_ℓ, R, 𝔇_±), definition of V in the scattering section, introduction, Bardeen–Press chronology, pointer from Chap. 2. **All fixed.**

## Review findings on Appendix B and their resolution (16 Dec 2026)
False statements (prose):
1. "not smooth unless 4imω ∈ ℕ" included ω = 0. **Fixed** ({1, 2, …}; logarithmic case at ω = 0 mentioned; exceptional points ω = −iN/(4m) excluded from the characterization of R^in; smoothness = C^∞).
2. "any solution independent of F behaves as z^{1−c}" false for Re c < 1. **Fixed** (argument on η₁F + η₂w₂).
3. Going further: relation between Aminov–Grassi–Hatsuda and Bonelli et al. inverted. **Fixed** (neutral statement of each result).

Gaps:
4. Circular justification that P_{N+1}, Q_{N+1} do not vanish together. **Fixed** (bijectivity of (y₀, y₁) ↦ (y_N, y_{N+1}) since b_n ≠ 0).
5–6. Γ(n+x)/Γ(n+y) ~ n^{x−y} unproved; "locally uniformly" unproved; "iff" wrong for polynomial cases. **Fixed** (Stirling consequence tagged `\stated`, explicit bound C n^{Re(a+b−c)−1}, "if").
7–8. Analytic continuation in several complex variables. **Fixed**: one parameter at a time in Gauss' theorem, Pfaff's transformation (first for z ∈ (−1, 1/2), then in z) and the connection formula (variable c in ℂ minus a discrete set).
9. Continuation of F to ℂ∖[1, ∞) through the singular point 0. **Fixed** (continuation on ℂ∖((−∞,0]∪[1,∞)) glued with the unit disc).
10. Connection formulas: degenerate cases, 1/Γ convention, domains. **Fixed** (remark; static RW case flagged as degenerate and deferred to Chap. 9).
11–12. Parameter dependence of the Frobenius solution was only a remark. **Fixed**: Lemma B.x (`p:ode:Frobenius_param`) with proof; explicit use in the RW example.
13. Removable-singularity step. **Fixed.**
14. Status of the expansion of R^up and of the divergence claim. **Fixed** (formal series; asymptotic character and behaviour of the recurrence tagged `\stated`).
15–16. Missing `\stated` tags (basic ODE theorems, confluent Heun reduction, Teukolsky), non-existence claim softened, example of a recurrence without minimal solution, hypotheses for the ω⁻³ estimate. **Fixed.**
17–18. Shifted recurrence; Perron's theorem and minimality of y⁽¹⁾. **Fixed.**

Minor (19–30): labelling of exponents in Riemann's equation; notation clashes (initial data (c₀, c₁); kernel argument τ; χ; η; sans-serif Heun parameters; note on Leaver's α_n, β_n, γ_n); dominated-convergence wording; branch of (1 − zt)^{−a}; domains for multivalued functions; definition of rank one and of Fuchsian equations; computer-check section rewritten to match exactly what `ode_check.py` does, and the script extended (second Jost bound, Im ω = −0.2, exact ODE residual, inequalities on A^in/A^out, 8 random parameter sets, closed forms, Airy check, control-integrand expansion); historical note (Jeffreys, Gauss 1812 memoir); use of "∼". Added on the reviewer's suggestion: definition A^in_ω := Wr[R^in, R^up]/(2iω) for Im ω ≥ 0, its holomorphy and the symmetry A^in_{−ω̄} = conj(A^in_ω). **All fixed.**

Numerical lesson (script): computing f = 1 − 2m/r near the horizon from r(r_*) loses all accuracy for r_* ≲ −60m; with the growing kernel for Im ω < 0 this produced a spurious 6·10⁻⁴ discrepancy at Im ω = −0.2. f is now computed as W/(1+W) (Lambert W).

## Review findings on Chapter 4 (part 1) and their resolution (17 Dec 2026)
Inaccurate statements:
1. The branch cut was attributed to the mere irregularity of the singular point at infinity (false: no cut for m = 0). **Fixed** (the two continuations pass on different sides of r = 0, 2m; multivaluedness around these points and infinity; m = 0 counter-example mentioned).
2. Computer-check section: wrong count of compared values, loose tolerance, provenance. **Fixed** (17 table entries + ω₂₂₃, tolerance tightened to 10⁻⁶ on 2mω; the reference values were entered from memory — see open points).
3. "independently of any series expansion" → "independently of Leaver's series". **Fixed.**

Gaps:
4. Continuation of R^in for the Zerilli potential not covered by App. B. **Fixed** (paragraph in Sec. 4.2.4: same exponents at r = 2m, other singular points at distance ≥ 2m).
5. Existence/labelling of the sequence of overtones. **Fixed** (presented as a numerical fact, `\stated`; caveat on the labelling convention when the algebraically special frequency is counted).
6. Asymptotic behaviour of the continued R^up added to the stated property. **Fixed.**
7. Simple poles assumed; "poles among the zeros"; `\stated` on the prompt-response item. **Fixed.**
8–9. Leaver's criterion restricted to Im ω ≤ 0 (γ₁ vanishes at ω = i/(4m) for s = 2); hypothesis for the inversions. **Fixed.**
10–11. WKB section restricted to Regge–Wheeler potentials, non-degeneracy V₀'' < 0 assumed and checked numerically; eikonal limit: shift of the maximum O(ℓ̃⁻²), status `\stated`, "ℓ → ∞ at fixed n", error O(1/ℓ) quoted from the numerics. **Fixed.**
12. Pöschl–Teller: ranges of validity, general definition of quasinormal frequencies, absence of cut now derived from the explicit meromorphic continuation (the claim about the absence of tail removed). **Fixed.**
13. Derivation of the power k^{ρ−3/4}. **Fixed.**

Minor (14–23): β_ℓ > 0 and the case ω = iβ_ℓ; ρ ∉ (−∞, 0]; sign of Re ω in the Schutz–Will formula; attribution of the tail to Price and of the higher-order WKB to Iyer–Will; Jaffé mentioned; reference for the double-root asymptotics; figure caption; notation (notation box for x, 𝒲; ℓ̃ := ℓ + 1/2 instead of L; ε instead of E for the parabolic barrier; geodesic equations written with the impact parameter only); Liouville–Green functions used formally for complex Q; wording of the eikonal picture and of the spectroscopy sentence. **All fixed.** Script extended: normalization of Leaver's series, behaviour of the coefficients (forward recursion for a dominant solution, Miller's backward recursion for the minimal one), eikonal check for n ≤ 2 and s = 0, 2, quoted numbers, V₀'' < 0.

## Review findings on Chapter 4 (part 2) and their resolution (20 Dec 2026)
1. **Wrong static solution for s = 0, ℓ = 1** (I had written (r/2m)(3r/2m − 2), which is not a solution; correct: (r/2m)(r/m − 1), c₀₁ = 2). It was used in `qnm_time.py`, giving a spurious 8 % discrepancy that the text explained away. **Fixed** in text and script (agreement now 0.5 %); general formula c_{sℓ} = (2ℓ)!/[(ℓ+s)!(ℓ−s)!] added and checked for ℓ ≤ 4. Lesson: a loose tolerance (12 %) had hidden the error; tolerances tightened to 2–3 %.
2. Asymptotic formula for the highly damped modes off by one unit in n with the chapter's labelling (algebraically special frequency not counted). **Fixed** (convention stated with the formula; bullet on Leaver's root near −2i/m reworded, reference to Maassen van den Brink).
3. "K proportional to m" false (it is the discontinuity K R^in R^in at fixed r, r′). **Fixed.**
4. Attribution of the rigorous results on Price's law overstated. **Fixed** (upper bounds: Donninger–Schlag–Soffer, Tataru; sharp asymptotics: Angelopoulos–Aretakis–Gajic for ℓ = 0, Hintz for all ℓ).
5. Factor "−i/(2π)" in the sentence before the tail integral should read −1/(2π) (final formula correct). **Fixed.**
6. Coefficient of the t^{−(2ℓ+4)} law valid only for ψ₁ = 0. **Fixed.**
7–8. Contour argument (small circle, exceptional values of σ, convergence) and proof of the cut property (derivatives, origin of the limits, single hypothesis 𝒲₊ ≠ 0). **Fixed** (assumptions listed and tagged; proof completed).
9–10. Hyperboloidal section: height function now required to satisfy H ± x → constants; properties of 𝓛 tagged `\stated`; analyticity assumption; exception at ω = −iN/(4m); attribution corrected (Warnick for AdS, Gajic–Warnick for the asymptotically flat setting, new reference). **Fixed.**
11–18. Minor: wording on the spacing and on the convergence; large-distance form of Price's law; ℓ = 0 case of the long-range correction; universality of the tail tagged; computer-check section and script aligned (ratios and sign asserted for the 4 cases, B₀ compared with the reference value, mirror term mentioned); convention dependence of B_n (shift of x, Zerilli); wording about GW150914; Motl 2002–2003; norm in the pseudospectrum. **All fixed.**

## Chapter 5 (part 1): script and review (20 Dec 2026)

Script `sage/stb_check.py` (7 s, ALL CHECKS PASSED): multiplier identities (symbolic); weight w, polynomials p_0, p_1, p_2 and their minima, numerical positivity of w for ℓ ≤ 40; red-shift identity and its k-th order version (k ≤ 4); inequalities m²f/r² ≤ 1/27 and V ≥ 2f/r²; Lemma on static solutions checked on the explicit solutions (2,2), (0,1) (R_dec'' = V R_dec, Wronskian −1, bounds); time evolutions for (s,ℓ) = (2,2), (0,1): energy conservation (1e-4), ∫ψ² ≤ 𝒩² (ratio 0.86, 0.79), sup bound, Morawetz identity (bulk 1.2406 vs boundary 1.2410), |B| ≤ 3E/2, red-shift bound, local energy decay.

Independent review (separate agent, own scripts): all displayed formulas of the proved part recomputed and found correct. 38 findings, all addressed:
- Factual errors in stated parts, corrected: Kay–Wald credited with derivative bounds (they prove |Φ| bounded; derivatives → red-shift estimates); Morawetz 1968 cited for the obstacle problem (wording removed); nonlinear stability statement overstated (KS and DHRT prove convergence to Schwarzschild for restricted data; rewritten); AdS instability stated as a theorem (now "conjectured, numerical evidence"); strong cosmic censorship claim not supported by the reference (rewritten; Dafermos–Luk added; vacuum inextendibility flagged as conjectural); Vishveshwara's singular perturbations located at the bifurcation sphere.
- Gaps closed: equation for the higher transverse derivatives displayed (and checked by the script); Taylor-formula argument for bounded S' in the mode-stability proof; constant 1/27; hypotheses of the static-solution lemma.
- Minor: (1+t)^{1/2} attribution to the proof of the lemma of Chap. 4; ℓ-dependence wording; red-shift vector field sign/citation; one-way light signal; "loss of derivatives"; Zerilli decay not claimed; notation clashes (cutoff χ → η, half-width L → b, f', y → z, Λ_0 → Λ_init, ∂_v|_u); English.
- Not changed: hyphens in compound names (Vol. 1 style); symbols g (multiplier) and 𝒩 kept, being local to their sections.

## Chapter 5 (stage 2): scripts and reviews (20 Dec 2026)

Scripts: `sage/stb_check2.py` (7 s): identity (square), ŵ and its discriminant, s = ℓ = 0 evolution (bulk 1.1772 vs boundary 1.1780), bound on 𝒩² for five potentials, Zerilli ODE and representation at three x (rel. error 9e-4), r^p identity and sign of Π for r ≥ 20m, evolutions with data non-vanishing at the bifurcation sphere for (2,2), (0,1), (0,0) (compact bound, near-horizon bootstrap with q = 0.115, 0.293, 0.391, r^p inequality on four cones), series of the Sobolev lemma. `sage/stb_gl.py` (48 s): 5D linearized Ricci tensor, reduction to the K equation, converse, limits at the horizon, extra C(r) dt dr term, scan of 158 wave numbers, k_c m = 0.4380802.

Review 1 (new sections; reviewer's own SymPy/NumPy scripts): no wrong formula, constant, sign or inequality. Findings and resolutions:
- GAP finite speed of propagation / uniqueness on t ≥ 0 was only quoted → Lemma `p:stb:dod` added with a complete energy proof.
- GAP "solutions of the preceding sections are regular at the horizon" unproved → restated with the argument (regular equation + uniqueness), existence marked as stated.
- GAP scope: decay claimed beyond what was proved → Property `p:stb:decay_regular` added (local decay for regular RW solutions); sentences on Zerilli restricted to compactly supported data.
- Minor: symbol clashes (r₁, v₂, script D, φ in the remark), I₀ = J, compactness wording, forward reference after `p:stb:N_bound`, citations in the Sobolev lemma (e:swh:Ylm_complete; Green identity on the sphere now displayed), units remark, "Computer checks" wording (observed vs asserted tolerances, what is not covered), `static_chi` for ℓ = 0 (Neumann condition; value 81.52).
- Not changed: several local symbol reuses listed by the reviewer (𝓔_I vs 𝓔[Φ], C_J vs C_u, F, hats), judged harmless.

Review 2 (Gregory–Laflamme subsection; independent derivation via δΓ and independent numerics with a 40-term Frobenius series and two-sided shooting): all relations, the ODE, the converse, the 4D form and k_c m = 0.4380802 confirmed. Findings and resolutions:
- ERROR asymptotics at infinity: e^{±kr} r^{-1±km}, not e^{±kr}/r → corrected.
- GAPs: uniqueness of the sign change (scan added, range stated); generality of the ansatz (h_tr term treated and checked by script, ĥ_zA = 0 stated as a gauge choice); pure-gauge question (remark with proof added); r = 3m in the equivalence (continuity argument added).
- Minor: positivity for r ≥ 2m, exact factor of δR_rz, scalar character of K, past horizon, attribution to Reall (reference added), unproved sentence on positivity replaced by a stated claim, "Computer checks" wording.

## Chapter 5 (stage 3): script and review (20 Dec 2026)

Script `sage/stb_check3.py` (3 s): fluxes of the energy and Morawetz currents through null lines (symbolic), algebra of the red-shift inequality, (rV)' + V/2 = r^{-1/2}(r^{3/2}V)'; evolutions for (2,2), (0,1), (0,0) with data non-vanishing at the bifurcation sphere: 𝔼_T non-increasing, integrated red-shift inequality, r^p inequalities (p = 3/2; cone part of the integrated energy with 40/9), 𝔼(1+τ)^{3/2} bounded (max at τ ≤ 21m); fitted late-time exponents of sup|ψ| on r ≤ 20m: −3.1 (ℓ = 0), −5.1 (ℓ = 1) (Price: −3, −5). The margins of the inequality tests are large (they test signs and structure, not constants); (E2) and the pointwise bounds are not tested numerically.

Independent review (own SymPy scripts): all identities, flux orientations and constants (4, 16, 20, 9p/20, 40/9, exponents 3/2, 1/2, 3/4, 1/8) confirmed; no error. 20 findings addressed: decay "at fixed r" restricted to r ≤ 20m with the remark on r₂; p → 2 claim made precise (Hölder interpolation) ; statements on 𝔼_T and on the ℓ-dependence of C reworded; Price's law marked as stated for generic compactly supported data; truncation wording; |a| ≤ Ce in the cutoff step; horizon bound in terms of v; Zerilli proof simplified to a single global argument for φ_x (removing the need for φ_tt); "Computer checks" paragraph and script docstring corrected; script now uses data non-vanishing at the bifurcation sphere. Not changed: reuse of the letters C, 𝒟/𝔇, N/𝒩 (explained locally).

## Chapter 6 (cst): script and review (20 Dec 2026)

Script `sage/cst_check.py` (43 s): symplectic current on Schwarzschild for RW-gauge perturbations with arbitrary angular functions (odd–odd formula, even–even and odd–even factorizations); even parity: r²w^t − [λ(λ+2)/64π](Ψ_b∂_tΨ_a − Ψ_a∂_tΨ_b)/f is an exact r-derivative (four Euler–Lagrange expressions vanish, symbolic m and λ); Schwarzschild–AdS: Ric = −(3/L²)g, κ, master equation, conformal mass, F/r², red-shift identity; numerical evolution for L = 10m, ℓ = 1…5 (Dirichlet at infinity): fractions of energy left in the well at t = 3000m: 3.7e-6, 0.48, 0.70, 0.86, 0.89.

Independent review (own scripts; literature checked by web for Hollands–Wald, Holzegel–Smulevici, Gannot): e:cst:w_odd confirmed with a full six-index contraction; e:cst:even_exact confirmed by exact integration against compactly supported test functions for three (m, ℓ); factors 1/64π, 1/32π and the factor 2 with the radiated power confirmed; SAdS properties and table reproduced with an independent tortoise coordinate. 28 findings addressed (see PROGRESS, session 13). Not changed: minor symbol reuses (μ vs μ_s, 𝒬, 𝓔), judged harmless.

## Chapter 7 (teu), part 1: script and reviews (20 Dec 2026)

Script `sage/teu_check.py` (≈ 230 s): A. commutators e:npf:commutators and type D relations for Ψ₂ with the Kinnersley tetrad; B. commutator lemma e:teu:commutator and its primed version, symbolic p, q; C. 2ρ²𝒪₀ = 𝒯₂, 2ρ²ϱ⁻⁴𝒪₄ϱ⁴ = 𝒯₋₂, ρ²□ = −𝒯₀ (inverse metric built from the tetrad), formulas of the hand proof (e:teu:comm_K, K_Q, tetrad_ops, spin_zeta, radial/angular blocks first and last forms, vanishing bracket, O0_reduced, O4_reduced, DD_plus, LL_plus, K2_Q2, identity_r, DD_minus), negative controls, separation formula for s ∈ {0, ±1, ±2} with symbolic λ; D. a = 0: radial parts of δΨ₀ and r⁴δΨ₄ of Chap. 3 (both parities) obey the s = ±2 equations, (m, ℓ) ∈ {(1,2), (3/2,3), (1,5)}. Test of operator identities: applied to e^{−iωt+ikφ}R(r)S(θ) with all of ω, k, r, m, a, R⁽ⁿ⁾, S⁽ⁿ⁾ symbolic; cos θ → x, sin θ → y; each coefficient of R⁽ⁱ⁾S⁽ʲ⁾ reduced modulo x² + y² − 1 (exact); homogeneity in the exponential factor asserted.

Review 1 (own exact SymPy code with generic f; Teukolsky 1973 read on a scan): 16 findings. ERROR: Ψ₁⁽¹⁾ changes under class II (not class I) rotations — corrected, both classes now described. GAPs: Wald's theorem hypotheses (restated: smooth incl. axis, regular at horizon and infinity; NUT, C-metric, algebraically special modes mentioned; reference to the paper for the precise formulation); identities e:teu:O_T were only spot-checked at 2 numerical points → **hand proof written (new Sec. 7.4.2) and test made exact**; point 3 of p:teu:invariance (smoothness in ε, use of point 1, citation of e:npf:Kerr_Weyl) completed. MINOR, all applied: "independent verification" restricted to the non-rotating limit; prime operation and complex conjugation; hypotheses actually used (Ψ₁ = 0; only ℓ repeated matters); list of Weyl components; integer s for 𝗆 ∈ ℤ; energy paragraph; values of A; npf.tex promise moved to Chap. 10; notation box (ε vs ϵ, λ); script print; typography. Not changed: clashes of K, A, R with earlier chapters (local, standard notation); hard-coded forward reference 7.7 (to recheck).

Review 2 (new subsection and revised passages; own code, generic ψ, rational parametrization of θ): every displayed equality and intermediate line of Sec. 7.4.2 confirmed, no mathematical error; 14 findings (overclaims, wording, script robustness), all applied: "main intermediate formulas" + missing asserts added to the script; Chandrasekhar correspondence hedged (dictionary is convention dependent; from memory); non-existence of a conserved energy no longer asserted; ℓ ∈ {2,3,5} stated; Goldberg–Sachs wording; background equations in the list of hypotheses; pointwise smoothness; real zeroth-order term; λ = A at aω = 0; symbol y for sin θ; is_zero now asserts homogeneity in the exponential factor; dead code removed.

Wald (1973) read in full on 20 Dec 2026 (PDF provided by the author): the statement in Sec. 7.3 now follows the paper (definition of well-behaved, Secs. 4–6 of the paper); Wald's Eq. (4.7), ω = ±i(ℓ+2)(ℓ+1)ℓ(ℓ−1)/12M, agrees with β_ℓ of Chap. 3. The earlier wording ("smooth incl. axis, regular at horizon and infinity"; NUT/C-metric "singular on the axis") was the reviewers' reading; the paper excludes NUT and C-metric through Carter's theorem. Not verified against primary sources: Chandrasekhar's Chap. 8 conventions; Carter's theorem and the Press–Teukolsky proof are quoted through Wald only.

## Chapter 7 (teu), part 2: script and review (20 Dec 2026)

Script `sage/teu_check2.py` (≈ 120 s): A. angular equation in x, three symmetries, exponents at x = ±1, Leaver's transformed equation for the four sign cases of (𝗆+s, 𝗆−s), recurrence (three parameter sets); B. Jacobi form of the c = 0 eigenfunctions (symbolic), ⟨x⟩ = −s𝗆/(ℓ(ℓ+1)), virial identity and dA/dc at c ≠ 0, symmetries of A, slope at c = 0, eigenvalues by Galerkin matrix vs Leaver continued fraction (max difference 1.1e-12; also complex c), table and figure data; C. Kinnersley tetrad in advanced Kerr coordinates, r_*, r_♯, indicial data at r₊ (exact rational parameters m = 1, a = 3/5), q = k/(2κ), coefficients and exponents at infinity, identities s → −s, (ω,𝗆) → (−ω,−𝗆), complex conjugation (numerical point), Wronskian, Schrödinger form (symbolic identity) and limits of V; D. numerical integration of R^in for (s,ℓ,𝗆,a,ω) = (0,2,2,0.7,0.5), (−2,2,2,0.7,0.5), (2,2,1,0.5,0.8), (−2,3,−1,0.9,0.6): Wronskian constant, dominant asymptotic form fitted (both forms only for s = 0).

Independent review (own Galerkin and continued-fraction codes, sYlm built from ð as in App. A, own symbolic checks): all 28 table entries reproduced (s = 0 rows also against scipy obl_cv); both signs of e:teu:sym_S confirmed at c = 0 and c ≠ 0; Leaver's derivation confirmed line by line for 35 (s,𝗆); virial identity, dA/dc, slope (= f₁ of Berti–Cardoso–Casals), HH tetrad and direction of the class III transformation, exponents, Schrödinger form (symbolic, s = −2…2) confirmed. Findings (13): 1 ERROR (R^up "no ambiguity" false for s < 0) — fixed by defining R^{∞,in/out} through their full asymptotic expansions (unique for real ω) and R^up := R^{∞,out}; GAPs: Ṡ of the form (1−x)^{k₊}(1+x)^{k₋}h unsupported → derivation of dA/dc replaced by a finite-difference Green identity; Poincaré–Perron with a zero root → hypothesis made explicit in ode.tex; regularity condition necessary only → said so; references for the stated spectral theory completed (HartlW74, Stewa75); script checks weaker than described → strengthened or described accurately. MINOR items all applied (h(±1) ≠ 0, axis wording, labelling by ℓ, massless, notation B, Υ, b₁, b₂, QNM sentence). Not changed: remaining letter clashes (k, q, h, Y, C^up) — standard notation, listed in CONVENTIONS.

## Discrepancies with the literature
- Goldberg et al. (1967), Eq. (3.1): our closed-form sum (A.x) has an extra factor (−1)^m (Condon–Shortley phase included in Y_ℓm here).
- (Chapter 1: none — the 18 field equations, 8 Bianchi identities and 4 commutators coincide with the standard forms of Newman–Penrose/Chandrasekhar once κ → ϰ, ρ → ϱ, Δ → △, n → k, Λ → R/24)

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

## Discrepancies with the literature
- Goldberg et al. (1967), Eq. (3.1): our closed-form sum (A.x) has an extra factor (−1)^m (Condon–Shortley phase included in Y_ℓm here).
- (Chapter 1: none — the 18 field equations, 8 Bianchi identities and 4 commutators coincide with the standard forms of Newman–Penrose/Chandrasekhar once κ → ϰ, ρ → ϱ, Δ → △, n → k, Λ → R/24)

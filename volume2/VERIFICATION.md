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

## Review findings on Chapter 1 and their resolution (14 Dec 2026)
1. Killing tensor "general feature of type D vacuum spacetimes" — false as stated (Walker–Penrose give a *conformal* Killing tensor in general). **Fixed**: statement restricted to what Walker–Penrose prove.
2. Corollary of Goldberg–Sachs stronger than the theorem. **Fixed**: restricted to open sets with C ≠ 0 and constant Petrov type, local statement.
3. Deformation rate/shear tensor imported from Vol. 1 without the existence of cross-sections. **Fixed**: Θ defined pointwise by q q ∇ℓ (Vol. 1 Eq. for Θ), link with cross-sections stated conditionally; "shear-free" defined.
4. Kerr NP quantities only checked numerically at one point. **Fixed**: fully symbolic script `npf_kerr_symbolic.py`.
5. Two facts on tetrad changes used but not proved. **Fixed**: new Property "general change of null tetrad" with proof.
6. Link with Vol. 1's "doubly degenerate principal null direction" not established. **Fixed**: new remark with proof of the equivalence with Ψ₀ = Ψ₁ = 0.
7–16. Minor points (bookkeeping of where Ricci-flatness is used, sign of Im part in the cube root of −m/Ψ₂, axis excluded from the tetrad domain, notation clashes ω/σ_ab/m^θ, counting sentence, future-directedness and m ↔ m̄ in Goldberg–Sachs, class-I invariance wording, figure caption, Debever–Penrose terminology, description of the numerical tests). **All fixed.**

## Discrepancies with the literature
(none: the 18 field equations, 8 Bianchi identities and 4 commutators coincide with the standard forms of Newman–Penrose/Chandrasekhar once κ → ϰ, ρ → ϱ, Δ → △, n → k, Λ → R/24)

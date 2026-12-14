# Progress log

## Decisions (14 Dec 2026, validated by F. Philippe)
1. Structure: 6 parts, 20 chapters, 6 appendices as in `PLAN-volume2.md`.
2. Proof policy: everything derived step by step, except major theorems beyond textbook scope, which are stated with hypotheses, proof outline and references (tag `\stated`).
3. Signature (−,+,+,+) everywhere, including Newman–Penrose; comparison table with Chandrasekhar's signs.
4. Author: Franck Philippe; Éric Gourgoulhon credited as author of Volume 1; same licence (CC BY-NC-SA 4.0); warning paragraph (title page + preface) stating the use of Claude Fable and that É. Gourgoulhon bears no responsibility; personal use for now.
5. Repository: https://github.com/PhysixDreams/BHLectures (copy of the Volume 1 repository at commit `bd51ed0`, default branch `master`). Volume 2 lives in `volume2/`, on branch `volume2`; every session ends with a commit and a push on that branch.

## Done
- **Session 0–1 (14 Dec 2026)**: analysis of Volume 1; bibliography pass; detailed plan; project skeleton: `preamble.tex` (adapted from Vol. 1), `bholes2.tex` (title page, parts, chapter list), `pre2.tex` (preface + warning), `ref2.tex`, `_template.tex`, cross-volume references via `xr-hyper` (tested), `CONVENTIONS.md`, `VERIFICATION.md`.

- **Session 2 (14 Dec 2026)**: **Chapter 1 (`npf.tex`) written, verified and reviewed** — 8 sections, ≈ 20 000 LaTeX words, 39 pages, 2 figures, 2 tables, 23 references. Contents: null tetrads and their Lorentz transformations (classes I, II, III), spin coefficients and their geometrical meaning (link with expansion/shear/non-affinity of Vol. 1), commutators, Riemann tensor in a frame, Weyl and Ricci scalars, 18 NP field equations, vacuum Bianchi identities, transformation laws, GHP weights and operators þ, ð, Petrov classification (principal null directions, multiplicity, canonical forms, invariants I, J), Sachs equations, Goldberg–Sachs theorem (full proof), type D vacuum relations, Kerr in Kinnersley and Carter tetrads, hidden symmetry. NP sign conventions frozen in `CONVENTIONS.md`. Scripts: `sage/npf_abstract.py`, `npf_extra.py`, `npf_concrete.py`, `npf_kerr_symbolic.py`, `npf_texgen.py` (all pass). Independent review done, 16 findings all addressed (`VERIFICATION.md`).

## Environment notes
- Fonts: the LaTeX package `libertine` is NOT installed in the cloud workspace, but the Linux Libertine TrueType files (provided by F. Philippe on 14 Dec 2026) work with **xelatex**: copy the four `LinLibertine_R*ah.ttf` files into `Notes2/fonts/` (git-ignored; they must be re-provided if the workspace has expired) and compile with `xelatex` — the preamble is engine-aware (`iftex`). Without them, pdflatex falls back to Latin Modern. The reference PDF is the xelatex/Libertine one; overfull boxes must be checked with that build. Vol. 1 itself must be compiled with pdflatex without `libertine`/`microtype` to regenerate `vol1-aux/`.
- Python 3 with numpy, scipy, matplotlib, sympy, mpmath. SageMath not installed; Chapter 1 was verified with SymPy + mpmath only (own tensor code in `sage/npf_*.py`, reusable: `Geometry` class of `npf_concrete.py` computes spin coefficients and curvature scalars of any metric/tetrad). DOIs are checked through the Crossref REST API (`api.crossref.org` is reachable; `doi.org` is not).

## Next
- **Session 3**: Chapter 2 (`lin`) — linear perturbations of spacetimes: one-parameter families, gauge freedom, Stewart–Walker lemma, linearized Einstein equation, Lichnerowicz operator, Lorenz gauge, test fields (scalar, Maxwell), symplectic current and canonical energy (link with Vol. 1 Chap. 17), Isaacson effective stress-energy, linearized gravity on Minkowski, structure of second-order equations. Then Appendix A (`swh`, spin-weighted harmonics; fixes the normalization left open in `CONVENTIONS.md`).
- Forward references used in Chap. 1 via `\fwdref{label}{number}`: `s:teu` (Chap. 6), `s:ini` (Chap. 12), `s:swh` (App. A) — they resolve automatically once these chapters exist with these labels.

## Open points
- Chapter 1 is 20k words for a 17k target: acceptable, but the global budget (≈ 310k) must be watched.
- The Kerr spin coefficients are proved by computer algebra, as Vol. 1 does with SageMath notebooks; a hand derivation could be added later if wished.
- Original (pre-DOI) citations of Petrov 1954 and Goldberg–Sachs 1962 are quoted from memory next to their verified republications in GRG.

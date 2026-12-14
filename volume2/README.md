# Lectures on black hole theory — Volume 2

*Perturbations, interactions and quantum aspects* — author: Franck Philippe, written with the assistance of the AI model Claude Fable (Anthropic).

Sequel to **Volume 1** by Éric Gourgoulhon (https://relativite.obspm.fr/blackholes, sources https://github.com/egourgoulhon/BHLectures). Éric Gourgoulhon has taken no part in this volume and bears no responsibility for it. Draft for the author's personal use.

License: CC BY-NC-SA 4.0 (same as Volume 1, from which the LaTeX preamble and style are adapted) — see `LICENSE.txt` at the root of the repository.

This directory lives in a copy of the Volume 1 repository (Volume 1 sources in `../Notes`, at commit `bd51ed0`); all the paths below are relative to `volume2/`.

| Path | Content |
|---|---|
| `PLAN-volume2.md` | detailed plan (validated 14 Dec 2026) |
| `PROGRESS.md` | state of the work, decisions, next steps — **read first at each session** |
| `CONVENTIONS.md` | notation and sign conventions |
| `VERIFICATION.md` | verification protocol and log |
| `Notes2/` | LaTeX sources (`bholes2.tex` is the main file) |
| `Notes2/vol1-aux/` | `.aux` files of Volume 1 (commit `bd51ed0`) for cross-volume references |
| `sage/` | SageMath / Python notebooks and scripts backing each chapter |

Build (two possibilities):

- **pdflatex** (as Volume 1): `cd Notes2 && pdflatex bholes2 && pdflatex bholes2 && makeindex bholes2 && pdflatex bholes2`. The Linux Libertine fonts are used if the LaTeX package `libertine` is installed (plus `zi4` for the monospace font); otherwise Latin Modern.
- **xelatex** with the TrueType fonts: copy `LinLibertine_Rah.ttf`, `LinLibertine_RIah.ttf`, `LinLibertine_RBah.ttf` and `LinLibertine_RBIah.ttf` (Linux Libertine 5.3.0, archive `LinLibertineTTF_5.3.0_2012_07_02.tgz`) into `Notes2/fonts/` (directory ignored by git) and run the same commands with `xelatex` instead of `pdflatex`. This is how the PDF of this repository is produced.

In both cases the mathematical fonts are Computer Modern, as in Volume 1.

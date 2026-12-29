# Lectures on black hole theory — Volume 2 : plan détaillé (proposition v0)

*14 décembre 2026 — établi à partir du dépôt `egourgoulhon/BHLectures`, commit `bd51ed0` (version du 13 décembre 2026).*

Titre de travail : **Lectures on black hole theory. Volume 2: Perturbations, interactions and quantum aspects**

> **Décision de l'auteur (29 déc. 2026) : les parties V (aspects quantiques) et VI (environnement astrophysique) sont séparées du présent volume et seront étendues sous la forme d'un autre volume (« Volume 3 »), étant largement indépendantes des parties I à IV.** Le volume 2 comprend donc les parties I à IV (chap. 1–15 dans la numérotation actuelle : 1–10 rédigés ou en cours, 11–15 = partie IV) et les annexes A, B (l'annexe D, outils d'algèbres d'opérateurs, suit la partie V dans le volume 3). Conséquences déjà appliquées dans les sources : sous-titre provisoire de la page de titre « Perturbations and interactions » (à confirmer par l'auteur) ; préface ; macro `\VolIII` ; les dix renvois en avant vers les chapitres `qft`, `haw`, `ele` sont devenus des renvois à `\VolIII`. Le plan détaillé des parties V et VI ci-dessous est conservé comme point de départ du plan du volume 3, à étendre.

---

## 1. Ce que contient le volume 1 (et ce qu'il laisse de côté)

**Gabarit mesuré sur les sources** : 18 chapitres en 4 parties + 6 annexes, ≈ 326 000 « mots » LaTeX bruts (`wc -w`), 227 figures, 563 références, ≈ 290 énoncés encadrés (`tprop`). Taille des chapitres : de 4 000 (`fra`) à 29 000 mots (`sta`, `gek`), médiane ≈ 14 000.

| Partie | Chapitres |
|---|---|
| I Foundations | cadre général, définition d'un trou noir, hypersurfaces nulles, horizons non-expansifs et de Killing, trous noirs stationnaires |
| II Schwarzschild | solution, géodésiques, images, extension maximale |
| III Kerr | solution, géodésiques temps/nulles, images, Kerr extrémal et NHEK |
| IV Dynamical black holes | Lemaître–Tolman/Oppenheimer–Snyder, Vaidya, lois de la dynamique et thermodynamique, thermodynamique au-delà de la RG (Wald, espace des phases covariant), approche quasi-locale (ébauche) |
| Annexes | géométrie différentielle, géodésiques, métriques de Kerr–Schild, SageMath, Gyoto, web |

**Explicitement absent** (préface) : la théorie des perturbations (« would deserve an entire volume by its own ») et les aspects quantiques (le rayonnement de Hawking est *énoncé* sans démonstration dans `evo`).
**Absent de fait** (vérifié par recherche dans les sources) : formalisme de Newman–Penrose, classification de Petrov (1 mention), modes quasi-normaux (0), équation de Teukolsky (citée seulement), Bondi–Sachs / masse de Bondi (0), données initiales et formalisme 3+1 général, systèmes à plusieurs trous noirs (Majumdar–Papapetrou seulement évoqué dans `sta`), Blandford–Znajek (2 mentions), accrétion (traitée uniquement comme source d'images et pour l'efficacité radiative), superradiance (évoquée), instabilité de l'horizon de Cauchy (1 mention), BTZ et holographie (0).

**Conventions à reprendre telles quelles** : signature (−,+,+,+), unités G = c = 1, tenseurs en gras (`\w{}`) et notation sans indices doublée de la notation indicielle, dimension *n* générale quand c'est possible, environnements `tprop`/`tlemma`/`tdef`/`texample`/`remark`/`hist`/`notation`, formules importantes encadrées (`\encadre`), `minitoc` par chapitre, sections « Introduction » et « Going further », notes historiques, double index, étiquettes `s:xxx:`, `e:xxx:`, `p:xxx:`, `f:xxx:` avec un trigramme par fichier, bibliographie manuelle `thebibliography` avec clés `AuteuAnnée` et DOI/arXiv, notebooks SageMath en annexe.

---

## 2. Principes de rédaction du volume 2

1. **Même gabarit** : 20 chapitres en 6 parties + 6 annexes, cible ≈ 310 000 mots LaTeX bruts, ≈ 200 figures.

> **Mise à jour du 20 déc. 2026 (décision de l'auteur).** Un chapitre supplémentaire, **6 — Canonical energy and anti-de Sitter black holes** (`cst`), a été inséré à la fin de la partie II. Les chapitres 6 à 20 de ce plan deviennent donc les chapitres **7 à 21** du volume (les étiquettes `teu`, `sup`, … sont inchangées ; les numéros écrits dans les `\fwdref` des sources ont été décalés). L'annexe C (`grf`) a été supprimée. Le chapitre 5 (`stb`) a été porté à ≈ 21k mots (au lieu de 14k) à la demande de l'auteur.

2. **Prérequis** : niveau *undergraduate* + volume 1. Tout le reste est construit dans le texte ou en annexe : tétrades nulles et NP/GHP, harmoniques à poids de spin, fonctions de Green et distributions, équations de Heun, formalisme 3+1, théorie de Bondi–Sachs, ondes gravitationnelles linéarisées, quantification d'un champ libre (à partir de l'oscillateur harmonique), entropie de von Neumann, MHD relativiste.
3. **Renvois au volume 1** par étiquettes réelles (paquet `xr-hyper` sur le `.aux` du volume 1 figé au commit `bd51ed0`), p. ex. « Property 5.12 of Vol. 1 ». Les résultats du volume 1 sont utilisés sans redémonstration.
4. **Politique de démonstration** (calquée sur le volume 1, qui énonce sans preuve les théorèmes d'unicité, de rigidité, etc.) :
   - **[D]** *démontré intégralement*, pas à pas : tout ce qui est calcul ou argument de longueur raisonnable (c'est la très grande majorité du contenu) ;
   - **[E]** *énoncé précisément avec hypothèses, idée de preuve et références* : les théorèmes dont la preuve dépasse le cadre d'un livre (stabilité non linéaire de Kerr ≈ 2 100 pages, estimations de décroissance, existence d'états de Hadamard, comptage de Strominger–Vafa…) ;
   - **[N]** *résultat numérique* reproduit par un code fourni (fréquences quasi-normales, facteurs de corps gris, flux), et confronté aux tables publiées.
   Chaque résultat du plan ci-dessous porte implicitement l'une de ces trois étiquettes ; les **[E]** sont signalés.
5. **Protocole de vérification** (voir § 5) : chaque formule encadrée est contrôlée par calcul formel indépendant ; chaque chapitre subit une relecture contradictoire avant d'être déclaré terminé.
6. **Généralité** : *n* = 4 par défaut dans les parties II–IV et VI (Kerr), avec remarques sur *n* quelconque (Kodama–Ishibashi, Tangherlini, Myers–Perry) ; *n* général dans la partie V quand c'est gratuit. On signale, comme au volume 1, ce qui dépend de l'équation d'Einstein.

---

## 3. Plan détaillé

Entre parenthèses : trigramme du fichier, taille cible en milliers de mots LaTeX bruts.

### Part I — Tools for perturbation theory

**Ch. 1 — Null tetrads, spin coefficients and algebraically special spacetimes** (`npf`, 17k)
1. Introduction
2. Null tetrads in the (−,+,+,+) signature: complex null tetrad, tetrad transformations (classes I, II, III), link with the null normals ℓ, *k* of Vol. 1 (Chap. 3)
3. Newman–Penrose formalism: spin coefficients, directional derivatives, commutators; Weyl and Ricci scalars; the full set of NP equations (Ricci identities, Bianchi identities) derived from Cartan's structure equations — *conventions de signe fixées une fois pour toutes et tabulées face à Newman–Penrose 1962, Chandrasekhar 1983, Pound–Wardell 2021*
4. Spin and boost weights: GHP formalism, operators þ, þ′, ð, ð′
5. Petrov classification: principal null directions, types I–N, invariants *I*, *J*; the Goldberg–Sachs theorem (proof in vacuum)
6. Type D vacuum spacetimes: Kinnersley tetrad for Kerr, Carter tetrad (cf. Vol. 1 Sec. 10.7), Killing–Yano tensor and the Walker–Penrose constant revisited, Killing spinor
7. Optical scalars and the Sachs equations; link with the Raychaudhuri equation of Vol. 1
8. Going further (spinors, Kerr–Newman, Kerr–NUT–(A)dS)

**Ch. 2 — Linear perturbations of spacetimes: general theory** (`lin`, 14k)
1. Introduction
2. One-parameter families of spacetimes; first- and second-order perturbations
3. Gauge freedom; identification maps; Stewart–Walker lemma; gauge-invariant quantities
4. Linearized Einstein equation: perturbed connection, Riemann, Ricci; Lichnerowicz operator; Lorenz (de Donder) gauge; residual gauge
5. Test fields on a fixed background: scalar, Maxwell (and remarks on Dirac/massive fields)
6. Conserved currents: symplectic current, canonical energy (link with Vol. 1 Chap. 17), energy–momentum of perturbations, effective stress-energy of short waves (Isaacson)
7. Linearized gravity on Minkowski: plane waves, TT gauge, helicity — baseline for all later chapters
8. Second-order perturbation equations: structure of the source

### Part II — Perturbations of Schwarzschild black holes

**Ch. 3 — Fields and gravitational perturbations on Schwarzschild spacetime** (`psc`, 24k)
1. Introduction
2. Scalar field: separation, tortoise coordinate, Regge–Wheeler-type equation, properties of the potential
3. Electromagnetic field: even/odd decomposition, master equation
4. Tensor spherical harmonics; 2+2 covariant decomposition of the metric perturbation (Gerlach–Sengupta, Martel–Poisson)
5. Odd-parity (axial) sector: Regge–Wheeler gauge, Regge–Wheeler equation, Cunningham–Price–Moncrief master function
6. Even-parity (polar) sector: Zerilli equation, Zerilli–Moncrief master function
7. Low multipoles ℓ = 0, 1: mass and angular-momentum shifts, linearized Kerr, a perturbative Birkhoff theorem
8. Chandrasekhar transformation, superpotential, isospectrality; Bardeen–Press equation
9. Scattering: reflection/transmission coefficients, Wronskians, low- and high-frequency limits, absorption cross-section (and its link with the shadow, Vol. 1 Chap. 8)
10. Energy and angular momentum radiated to 𝓘⁺ and through 𝓗; radial infall of a particle (Davis–Ruffini–Press–Price) [N]
11. Remarks on Reissner–Nordström, Schwarzschild–(A)dS and higher dimensions (Kodama–Ishibashi)

**Ch. 4 — Quasinormal modes and late-time tails** (`qnm`, 20k)
1. Introduction: the three stages of the response (prompt, ringdown, tail)
2. Cauchy problem via Laplace transform; Green function; analytic structure in the complex frequency plane
3. Quasinormal modes: definition, boundary conditions, non-normalizability on *t* = const slices; exact toy model (Pöschl–Teller)
4. Computing QNMs: Leaver's continued fraction (Frobenius analysis of the confluent Heun equation, three-term recurrence, convergence); WKB (Schutz–Will, Iyer–Will); tables [N]
5. Eikonal limit: QNMs and the photon sphere (Lyapunov exponent of the circular photon orbit of Vol. 1 Chap. 8)
6. Highly damped modes; asymptotic spacing
7. Late-time tails: branch cut, Price's law (derivation), tails at 𝓘⁺ and on 𝓗
8. Excitation factors and coefficients; (in)completeness
9. Hyperboloidal slicings: regular eigenfunctions, QNMs as eigenvalues of a non-selfadjoint operator
10. Spectral instability and pseudospectrum; what it means for black-hole spectroscopy
11. Going further

**Ch. 5 — Stability of the Schwarzschild black hole** (`stb`, 14k)
1. Introduction: notions of stability (mode, linear, nonlinear; orbital, asymptotic)
2. Mode stability: positivity of the Regge–Wheeler potential; the Zerilli case via the Chandrasekhar transformation
3. Uniform boundedness: conserved energy, the Kay–Wald argument, difficulty at the bifurcation sphere
4. The redshift effect and the redshift vector field (Dafermos–Rodnianski); link with surface gravity (Vol. 1 Chap. 4)
5. Trapping at *r* = 3*m* and integrated local energy decay (Morawetz estimate for the scalar field, full proof for each ℓ; statement in general)
6. Decay rates and the *r*^p method [E]
7. Linear stability of Schwarzschild in the full gravitational setting (Dafermos–Holzegel–Rodnianski) [E] and nonlinear stability (Klainerman–Szeftel; Dafermos–Holzegel–Rodnianski–Taylor) [E]
8. Instabilities for comparison: Schwarzschild–AdS (reflecting boundary), Gregory–Laflamme for black strings (derivation of the threshold mode), Reissner–Nordström Cauchy horizon (preview of Ch. 9)

### Part III — Perturbations of Kerr black holes

**Ch. 6 — The Teukolsky equation** (`teu`, 20k)
1. Introduction
2. Derivation from the NP equations: decoupled equations for Ψ₀ and Ψ₄ (and φ₀, φ₂, scalar field) — every step
3. Gauge and tetrad invariance of Ψ₀, Ψ₄; what they do not see (δ*M*, δ*a*, Wald's theorem)
4. The master equation in Boyer–Lindquist and in Kerr (horizon-penetrating) coordinates
5. Separation of variables: spin-weighted spheroidal harmonics (existence, eigenvalues, small-*aω* expansion); radial equation
6. Asymptotic behaviour at the horizon and at infinity; physical boundary conditions; regular tetrads on 𝓗 (Hartle–Hawking tetrad)
7. Teukolsky–Starobinsky identities (proof) and the Starobinsky constant
8. Chandrasekhar–Detweiler and Sasaki–Nakamura transformations
9. Energy and angular-momentum fluxes at infinity and through the horizon
10. Why separability? The Carter operator and hidden symmetry (link with Vol. 1 Sec. 11.2)

**Ch. 7 — Superradiance and stability of Kerr black holes** (`sup`, 17k)
1. Introduction
2. Superradiant scattering: Wronskian identity, condition 0 < ω < *m*Ω_H, link with the area theorem and the Penrose process (Vol. 1 Chaps. 11, 16)
3. Amplification factors: low-frequency analytic formula (Starobinsky; matched asymptotics), numerical values [N]; no superradiance for fermions
4. Mode stability of Kerr: the problem posed by the ergoregion; Whiting's transformation (full proof); real-axis mode stability (Shlapentokh-Rothman; Andersson–Ma–Paganini–Whiting) [E]
5. Massive fields: quasi-bound states, hydrogenic limit, superradiant instability rate (Detweiler), the black-hole bomb, gravitational atoms
6. Ergoregion instability of horizonless objects (Friedman)
7. Linear and nonlinear stability of Kerr: state of the art [E] — Teukolsky decay for |*a*| ≪ *M* and |*a*| < *M*, linear stability in the full subextremal range, nonlinear stability for |*a*| ≪ *M*
8. Extremal Kerr: Aretakis instability (derivation of the conserved charges on the horizon; link with Vol. 1 Chap. 13)

> **Mise à jour du 21 déc. 2026 (décision de l'auteur).** La taille allouée au chapitre `sup` (chapitre 8 du volume) est **doublée : ≈ 34k mots** au lieu de 17k, « avec toujours priorité au détail des calculs et à la rigueur des démonstrations ». Plan détaillé retenu (tailles indicatives en milliers de mots) :
> 1. Introduction (0,8)
> 2. Extraction of energy by waves: the mechanism (5) — métrique inverse en coordonnées de Kerr, flux à travers l'horizon et condition d'énergie nulle, condition de superradiance (symétrie hélicoïdale), comparaison avec le processus de Penrose et le théorème de l'aire, modèle unidimensionnel
> 3. Superradiant scattering of the scalar field (4) — potentiel réel, facteur d'amplification Z, symétries et bornes, paquets d'ondes et bilan d'énergie dans le domaine temporel
> 4. Amplification factors at low frequency (6) — développements asymptotiques raccordés pour s quelconque (formule de Starobinsky), dérivation complète, domaine de validité
> 5. Numerical amplification factors (2) [N] — tables et figures pour s = 0, ±1, ±2 ; valeurs maximales
> 6. Mode stability (8) — position du problème, échec de l'argument d'énergie, transformation de Whiting (preuve complète), axe réel (Shlapentokh-Rothman ; Andersson–Ma–Paganini–Whiting) [E]
> 7. Massive fields and the black-hole bomb (5) — états quasi-liés, limite hydrogénoïde, taux d'instabilité (Detweiler), miroir, atomes gravitationnels [E]
> 8. Ergoregion instability of horizonless objects (1,5) — Friedman [E]
> 9. Linear and nonlinear stability of Kerr: state of the art (2) [E]
> 10. Extremal Kerr: Aretakis instability (3)
> 11. Computer checks; Going further; historical note (1)
>
> **État au 23 déc. 2026 : chapitre terminé.** Taille finale ≈ 63 500 mots de source LaTeX (116 pages, pp. 295–410), 12 sections (8.11 Computer algebra checks, 8.12 Going further avec la note historique) ; conformément à la décision du 23 déc. 2026, les tailles du plan sont des minima.

> **Mise à jour du 23 déc. 2026 (décision de l'auteur).** « Il ne faut pas hésiter à augmenter le nombre de pages, qui n'est qu'une indication basse » : toutes les tailles de ce plan (chapitres et sections) sont désormais des **minima indicatifs** ; le détail des calculs et la rigueur des démonstrations priment. État du chapitre 8 au 23 déc. : ≈ 46k mots après la section 8.8 (budget initial doublé : 34k).

**Ch. 8 — Kerr quasinormal modes and black-hole spectroscopy** (`rin`, 15k)
1. Introduction
2. Leaver's method for Kerr: coupled angular and radial continued fractions; spectrum as a function of *a* [N]
3. Eikonal limit: QNMs from spherical photon orbits (Vol. 1 Chap. 12): orbital frequency, precession frequency, Lyapunov exponent
4. Near-extremal Kerr: zero-damped modes and the NHEK geometry
5. Mode content of a merger ringdown: excitation, overtones, mirror modes, mode mixing spherical/spheroidal
6. Second-order effects: quadratic QNMs, absorption-induced mode excitation, nonlinear tails
7. Black-hole spectroscopy as a test of the no-hair theorem (Vol. 1 Sec. 5.6): principle, Fisher estimates, observational status (GW150914, GW190521, GW250114)
8. Going further (Kerr–Newman, Kerr–de Sitter, strong cosmic censorship and QNMs)

> **Mise à jour du 23 déc. 2026 (décision de l'auteur).** La taille allouée au chapitre `rin` (chapitre 9 du volume) est **doublée : ≈ 30k mots** au lieu de 15k, ce chiffre restant un minimum indicatif (« le chiffre actuel me semble insuffisant pour un contenu aussi ambitieux »). Plan détaillé retenu (tailles indicatives en milliers de mots ; [N] = résultats numériques propres, [E] = théorèmes énoncés) :
> 1. Introduction (1)
> 2. Definition and general properties (8) — solution sortante pour ω complexe construite comme solution récessive le long de demi-droites complexes (preuve complète : existence, unicité, développement asymptotique, holomorphie ; démontre au passage les propriétés admises aux chap. 4 et 7), régularité sur l'horizon et fréquences exceptionnelles, définition des modes quasi-normaux de Kerr, localisation, symétrie miroir, s ↔ −s par Teukolsky–Starobinsky, limite de Schwarzschild, décomposition « Zeeman » à rotation lente [N]
> 3. Leaver's method for Kerr (6) — série radiale et récurrence à trois termes (dérivation complète), comportement des coefficients, critère de Leaver (démontré dans les deux sens sous la forme « d_n = O(n^b) » ; seule l'existence des solutions asymptotiques de la récurrence est admise [E]) — **rédigé le 23 déc. 2026 (≈ 9,4k mots)**, fractions continues couplées, algorithme, tables et figures du spectre pour s = 0, ±1, ±2 [N], harmoniques supérieurs et comportements singuliers (modes amortis / à amortissement nul, point exceptionnel) ; les ajustements (f, τ) ↔ (M, a) sont reportés à la section 8
> 4. Eikonal limit (5) — WKB couplé angulaire/radial, orbites sphériques de photons (Vol. 1, chap. 12), fréquences orbitale et de précession, exposant de Lyapunov, comparaison numérique [N] — **rédigé le 23 déc. 2026 (≈ 10,4k mots)** : dictionnaire (E, L, 𝒦) = (ω, 𝗆, λ), condition de Bohr–Sommerfeld (admise [E], testée numériquement), lemme sur l'action latitudinale (« première loi », monotonie de L/(J_θ+|L|) démontrée), ω ≃ ℓ̃Ω_θ + 𝗆Ω_prec − i(n+½)γ_L, formules elliptiques, limites (rotation lente, orbites circulaires, polaire, extrémale : μ_c = 0,74398)
> 5. Near-extremal Kerr (4) — modes à amortissement nul par développements raccordés, lien avec δ² du chap. 8 et avec NHEK, modes amortis, comparaison numérique [N] — **rédigé le 23 déc. 2026 (≈ 8,4k mots)** : équations proche et lointaine, solution hypergéométrique, fonction de Tricomi (lemme démontré), condition de raccordement (argument formel [E], testé numériquement), pôles q_n et première correction, ω_n ≃ 𝗆/2m − κ[δ + i(n+½)], oscillation log-périodique pour δ² > 0, comparaison avec Leaver jusqu'à 1 − a/m = 10⁻⁹
> 6. Excitation and content of a ringdown (6) — fonction de Green de Kerr, facteurs d'excitation, forme bilinéaire, mélange sphérique/sphéroïdal, modes miroirs, harmoniques supérieurs (débat sur les « overtones »), expérience numérique [N] — **rédigé le 24 déc. 2026 (≈ 13,1k mots)** : transformée de Laplace de l'équation de Teukolsky, forme bilinéaire angulaire et développements sphéroïdaux pour c complexe (complétude admise), fonction de Green, facteurs et coefficients d'excitation, **facteur d'excitation = i/norme régularisée du mode** (démontré), projection et orthogonalité, table des facteurs gravitationnels et comparaison à la littérature (conventions sur r_*), modes miroirs, mélange sphérique/sphéroïdal au premier ordre, expérience numérique (champ scalaire 𝗆 = 2, a = 0,9 m, amplitudes prédites), ajustements et débat sur les harmoniques supérieurs
> 7. Nonlinear effects (3) — modes quadratiques, excitation par absorption, queues non linéaires [E] — **rédigé le 24 déc. 2026 (≈ 14,1k mots)** : hiérarchie perturbative et équation de Teukolsky au second ordre [E] ; modèle scalaire □Φ = 𝔤Φ² sur Kerr ; définition et construction des modes quadratiques (fonction de Green régularisée, démontré), logarithme à l'infini ; expérience numérique au second ordre (a = 0 et a = 0,9 m) [N] ; état de l'art gravitationnel [E] ; énergie absorbée par le trou noir (démontré pour le champ scalaire), effet séculaire du troisième ordre, excitation induite par absorption [E] ; queues non linéaires : fonction de Green multipolaire en espace plat et loi t^{−ℓ−β} (démontré), queue t^{−5} du modèle confirmée numériquement [N], résultats gravitationnels [E]
> 8. Black-hole spectroscopy (4) — principe, inversion (f, τ) → (M, a), estimations de Fisher, état observationnel (GW150914, GW190521, GW250114) — **rédigé le 24 déc. 2026 (≈ 16,9k mots, 30 pages)** : invariance d'échelle et fonctions F(ā), Q(ā) ; inversion (f, τ) → (m, ā) et propagation d'erreurs ; test par un second mode et rigidité du spectre ; moindres carrés et matrice de Fisher (un mode : σ_f/f = 1/(Qϱ), σ_τ/τ = 2/ϱ) ; plusieurs modes [N] ; harmoniques supérieurs : déterminant de Cauchy, facteurs d'amplification, matrice de Hilbert, biais, transitoire initial, temps de départ ; expérience numérique avec bruit [N] ; état observationnel [E]
> 9. Computer algebra checks ; Going further ; note historique (2) — **rédigé le 24 déc. 2026.** Changement de structure par rapport au plan : les sujets prévus pour « Going further » (Kerr–Newman, Kerr–de Sitter, censure cosmique forte, spectres au-delà de la relativité générale, échos) font l'objet d'une section à part entière, **9.9 *Beyond the Kerr spectrum*** (≈ 11,3k mots, 20 pages, avec démonstrations et vérifications numériques : modes de de Sitter, lemme sur l'horizon de Cauchy, formule de déplacement des fréquences, fonction de transfert des échos) ; 9.10 *Computer algebra checks* ; 9.11 *Going further* (courte : revues, sujets laissés de côté, liens avec les chapitres suivants) et note historique.
>
> **État au 24 déc. 2026 : chapitre terminé.** Taille finale ≈ 104 600 mots de source LaTeX (193 pages, pp. 409–601), 11 sections ; conformément aux décisions des 20 et 23 déc. 2026, le détail des démonstrations a primé sur le volume indicatif (30k mots).

**Ch. 9 — Sourced perturbations, metric reconstruction and tidal response** (`rec`, 20k)
1. Introduction
2. Wald's adjoint method; Hertz potentials; ingoing and outgoing radiation gauges (Chrzanowski–Cohen–Kegeles)
3. Completion (ℓ = 0, 1 pieces) and the problem of sources: string singularities; the Green–Hollands–Zimmerman corrector
4. Point-particle source: Teukolsky source term, mode-sum solution, fluxes for circular equatorial orbits [N]; Sasaki–Tagoshi post-Newtonian expansion (first terms derived)
5. Geometry of a perturbed horizon: perturbed generators, shear, the Hawking–Hartle formula; teleological nature of the horizon (link with Vol. 1 Chaps. 3–4, 16)
6. Tidally deformed black holes: tidal moments, static perturbations, vanishing of the Love numbers of Schwarzschild (proof) and Kerr; ladder/hidden symmetries
7. Tidal heating and tidal torquing; tidal locking analogy; superradiance as tidal acceleration
8. Black-hole interiors under perturbation: blueshift at the Cauchy horizon, mass inflation in the Poisson–Israel model (derivation), strong cosmic censorship [E]

> **Mise à jour du 24 déc. 2026 (décision de l'auteur).** La taille allouée au chapitre `rec` (chapitre 10 du volume) est **doublée d'emblée : 40k mots minimum** (« il est préférable de commencer par un plan et de doubler d'emblée le volume alloué »). Plan détaillé proposé le 24 déc. 2026 et **validé le même jour avec la décision : « ajoute la démonstration à la main du cas gravitationnel pour Kerr »** — l'identité 𝒮ℰ = 𝒪𝒯 est donc démontrée à la main en 10.2 (dérivation complète des équations avec sources à partir des équations de Newman–Penrose avec termes de Ricci, sur tout fond du vide de type D), et la reconstruction h = Re 𝒮†Ψ_H en 10.4 (calcul à la main des adjoints) ; le calcul formel ne sert plus que de contrôle indépendant. La section 10.12 (inflation de masse) est conservée. Tailles indicatives en milliers de mots, toutes à lire comme des planchers ; total indicatif ≈ 66k ([E] = énoncé avec hypothèses et références, [N] = résultat numérique reproduit par un script fourni, [CA] = démonstration assistée par calcul formel, signalée comme telle) :
> 1. Introduction (1)
> 2. The Teukolsky equations with sources (8) — **rédigé le 24 déc. 2026 (≈ 10k mots, p. 602–617, script `rec_check1.py`, relecture indépendante : 0 majeure)** — équations de Newman–Penrose avec termes de Ricci (promesse du chap. 1) ; linéarisation avec un tenseur énergie-impulsion ; termes de source des équations pour Ψ₀ et Ψ₄ (promesse du chap. 7), opérateurs 𝒮₀, 𝒮₄ ; identité de Wald 𝒮ℰ = 𝒪𝒯 **démontrée à la main** (contrôle par calcul formel sur Kerr) ; cas électromagnétique (s = ±1, courant) entièrement à la main ; rôle de ∇·T = 0.
> 3. Solving the sourced equation (4) — **rédigé le 24 déc. 2026 (≈ 13,4k mots, p. 617–641, script `rec_check2.py`, relecture indépendante : 1 majeure dans un commentaire, corrigée)** — séparation de la source ; fonction de Green radiale (Wronskien des chap. 7 et 9) ; amplitudes Z^∞, Z^ℋ ; solution retardée ; sources non compactes et conditions de convergence ; lien avec la forme de Sasaki–Nakamura.
> 4. Adjoint operators and Hertz potentials (9) — **rédigé le 27 déc. 2026 (≈ 11,6k mots, p. 641–661, scripts `rec_check3.py` + `kerr_np.py`, relecture indépendante : aucune formule fausse, 2 majeures hors formules — une phrase sur les potentiels de Debye, un contrôle négatif du script — corrigées)** — adjoints formels ; théorème de Wald (1978) avec démonstration ; auto-adjonction de l'opérateur d'Einstein linéarisé (courant symplectique du chap. 2) ; cas électromagnétique complet à la main (potentiel de Hertz/Debye, limite de l'espace plat) ; cas gravitationnel : h = Re 𝒮†Ψ_H, formules explicites en jauge de radiation entrante et sortante, **adjoints calculés à la main** (contrôle par calcul formel) ; adjoint de 𝒪_s = 𝒪_{−s} à des facteurs près (démontré).
> 5. Radiation gauges: existence, residual freedom, completeness (5) — **première partie (existence) rédigée le 27 déc. 2026 (≈ 8,2k mots, p. 661–675, script `rec_check4.py`, relecture indépendante : aucune formule fausse, 2 remarques fausses corrigées) : jauge h·ℓ = 0 toujours accessible, équation de la trace = équation de Sachs linéarisée, obstruction T_ℓℓ ≠ 0, théorème d'existence démontré sur Kerr (hors axe, de l'horizon à l'infini), jauge sortante par réflexion** ; **seconde partie rédigée le 27 déc. 2026 (≈ 6,4k mots, p. 675–686, script `rec_check5.py`, deux relectures indépendantes : aucune erreur mathématique) : perturbations de masse et de moment cinétique mises explicitement en jauge de radiation entrante (forme de Kerr–Schild ; h_kk = 2r/ρ² ; h_J), lemme du noyau, h_M n'est pas de la forme Re 𝒮₀†ψ, h_J ne l'est qu'avec des potentiels singuliers sur l'axe (tout a, sans hypothèse de symétrie), décomposition conditionnelle « Hertz + δm + δa + jauge » et sa non-unicité, exemple de régularité aux horizons, lien avec le chap. 8 ; la démonstration explicite dans le cas de Schwarzschild est reportée à la section 10.6 (elle exige l'inversion)** — conditions de jauge (promesse du chap. 2) ; théorème d'existence de Price–Shankar–Whiting dans le vide de type D (démonstration locale, obstruction T_ℓℓ ≠ 0) ; jauge résiduelle ; perturbations non radiatives (théorème de Wald 1973 : δM, δJ, C-métrique, NUT) et « complétion » ; démonstration explicite dans le cas de Schwarzschild à partir du chap. 3 ; régularité à l'horizon et à l'infini selon la jauge ; lien avec le théorème de stabilité linéaire en jauge de radiation sortante (chap. 8) [E].
> 6. From the Weyl scalars to the Hertz potential (5) — **première partie rédigée le 27 déc. 2026 (≈ 7,7k mots, p. 686–699, script `rec_check6.py`, relecture indépendante sur Kerr et sur une métrique de Plebański–Demiański : aucune formule fausse) : forme tétradique de 𝒫₀ et 𝒫₄ démontrée à la main (lemme de commutation à quatre poids, jauge h·ℓ = 0), Ψ₀⁽¹⁾ = ⅛(𝒟₀⁺)⁴ψ̄, partie antilinéaire de Ψ₄⁽¹⁾, inversion mode par mode à partir de Ψ₀⁽¹⁾ avec la constante de Starobinsky ; deuxième partie rédigée le 27 déc. 2026 (≈ 5,9k mots, p. 699–709, script `rec_check7.py`, relecture indépendante avec tenseur de Riemann linéarisé en coordonnées : aucune erreur majeure) : identité d'opérateurs ϱ⁻⁴𝒫₄(𝒮₀†ψ) = −(3/4)m∂_tψ + termes en 𝒯₋₂ψ démontrée à la main, d'où ϱ⁻⁴Ψ₄⁽¹⁾ = (1/32)[ℒ⁻⁴ψ̄ − 12m∂_tψ] ; relation de Teukolsky–Starobinsky entre Ψ₀⁽¹⁾ et Ψ₄⁽¹⁾ d'une même perturbation, modes d'une perturbation réelle, inversion algébrique à partir de Ψ₄⁽¹⁾, constantes de Starobinsky complexes 𝔇 ± 12imω, parité ; troisième partie rédigée le 27 déc. 2026 (≈ 6,5k mots, p. 709–721, module `kerr_series.py` et script `rec_check8.py`, deux relectures indépendantes : aucune erreur majeure) : jauge sortante par la réflexion (t, φ) ↦ (−t, −φ) (Ψ₀⁽¹⁾ = (1/32)[ℒ⁺⁴ψ̄′ + 12m∂_tψ′], ϱ⁻⁴Ψ₄⁽¹⁾ = (1/128)Δ²(𝒟₀⁻)⁴[Δ²ψ̄′]), identités de Teukolsky–Starobinsky pour les fonctions de quatre variables, les deux relations entre Ψ₀⁽¹⁾ et Ψ₄⁽¹⁾ dans les deux jauges, modes et inversions en jauge sortante, « une perturbation, deux potentiels » ; vérification numérique sur modes réguliers [N] (six jeux de paramètres, métrique en coordonnées → tenseur de Riemann linéarisé → scalaires de Weyl, table 10.2) ; quatrième partie à écrire : Schwarzschild (comparaison avec le chap. 3, complétude explicite)** — Ψ₀ et Ψ₄ de la métrique reconstruite : opérateurs du quatrième ordre = opérateurs de Teukolsky–Starobinsky ; inversion mode par mode ; **normalisation relative de Ψ₀ et ϱ⁻⁴Ψ₄ pour une même perturbation réelle** (promesses du chap. 7), mélange des modes (ω, 𝗆) et (−ω̄, −𝗆) ; vérification numérique [N] ; comparaison avec la reconstruction Regge–Wheeler/Zerilli du chap. 3 sur un exemple. ; **quatrième et dernière partie rédigée les 27–28 déc. 2026 (≈ 16,7k mots, p. 720–744, script `rec_check9.py` : 268 contrôles, deux relectures indépendantes : 1 formule fausse pour 𝗆 = 0 et 2 énoncés en prose faux corrigés) : Schwarzschild — fonctions maîtresses de la perturbation engendrée par un potentiel de Hertz (opérateurs factorisés 𝖩, 𝖰), applications entre solutions de Bardeen–Press, Regge–Wheeler et Zerilli, factorisation de la transformation de Chandrasekhar, identité de Teukolsky–Starobinsky à la main pour a = 0, vecteur de jauge explicite vers la jauge de Regge–Wheeler, complétude explicite (nombre fini de multipôles), jauge sortante et égalité des deux reconstructions à une jauge près. Section 10.6 terminée.**
> 7. Sources: the obstruction and its cures (4) — échec de la jauge de radiation en présence de sources ; singularités en corde d'une particule ponctuelle (Barack–Ori ; Pound–Merlin–Barack) ; pièces de complétion δM, δJ (démonstration pour une orbite circulaire de Schwarzschild via les multipôles ℓ = 0, 1 du chap. 3 ; Kerr [E]) ; tenseur correcteur de Green–Hollands–Zimmerman (structure des équations de transport dérivée, détails [E]) ; reconstructions en jauge de Lorenz et sans potentiel de Hertz [E]. — **première partie rédigée le 28 déc. 2026 (≈ 9,0k mots, p. 745–757, script `rec_check10.py` : 94 contrôles, deux relectures indépendantes) : plan de la section en six sous-sections ; Sec. 10.7.1 : adjoints 𝒫₀†, 𝒫₄† calculés à la main, source effective d'un potentiel de Hertz hors couche ℰ(𝒮₀†ψ) = 𝒫₀†(𝒪₀†ψ) et ses formes réduites sur Kerr, tenseurs 𝒫₀†ϑ à divergence nulle (dual de l'invariance de jauge), conditions d'énergie, exemples (poussière nulle engendrée hors couche, Vaidya sortant) ; Sec. 10.7.2 : équation de la trace avec source intégrée sur Kerr (fonction de Green, focalisation, « ombre » de la source), exemple entièrement explicite d'une coquille de poussière nulle tombant dans un trou noir de Schwarzschild (discontinuité de jauge). ** — **deuxième partie rédigée le 28 déc. 2026 (Sec. 10.7.3, ≈ 7,3k mots, p. 758–768, script `rec_check11.py` : 55 contrôles, deux relectures indépendantes) : particule au repos en espace de Minkowski traitée entièrement en forme close — solutions à demi-corde 𝐡^± (composantes, singularité en 1/θ² sur la corde, trace distributionnelle portée par la corde, accord avec la fonction de Green de 10.7.2), comportement à l'infini, impossibilité de supprimer la corde (équation de la trace au sens des distributions), cordes complètes, solution sans corde : vecteur de jauge recollé, identité 𝐡^NS = 𝐡^NS_reg + terme porté par la sphère démontrée sur tout l'espace-temps, la simple juxtaposition des deux moitiés régulières n'est pas solution ; résultats de Barack–Ori et Pound–Merlin–Barack énoncés [E]. ** — **troisième partie rédigée le 28 déc. 2026 (Sec. 10.7.4, ≈ 7,6k mots, p. 768–781, script `rec_check12.py` : 37 contrôles, deux relectures indépendantes) : superpotentiel d'un vecteur de Killing (∇_αU^{μα} = δG^{μν}K_ν, démontré à la main), charges et loi de Gauss, invariance de jauge, **les perturbations engendrées par des potentiels de Hertz réguliers sur l'axe n'ont aucune charge** (preuve par coupure et « allumage » de la source effective), lien avec les intégrales de Komar et charges de la famille de Kerr (δm, δJ), théorème de complétion pour Schwarzschild entièrement démontré (sauts δm⁺ − δm⁻ = E, δJ⁺ − δJ⁻ = L, y compris pour une particule ponctuelle), cas de Kerr énoncé avec deux résultats admis [E]. ** — **quatrième partie rédigée le 28 déc. 2026 (Sec. 10.7.5, ≈ 5,2k mots, p. 781–789, script `rec_check13.py` : 37 contrôles, deux relectures indépendantes) : théorème de Green–Hollands–Zimmerman énoncé [E] après vérification sur l'article (𝐡 = 𝐱 + Re 𝒮₀†ψ + ℒ_ξ𝐠 ; système triangulaire d'équations de transport ; source résiduelle Re 𝒫₀†ϑ) ; la première équation de transport est l'équation de trace de la Sec. 10.7.2 (démontré) ; **cas à symétrie sphérique sur Schwarzschild entièrement démontré à la main** (le correcteur est toute la solution ; la troisième équation est la loi de Gauss pour la fonction de masse 𝔐 = charge de la Sec. 10.7.4 ; derrière la source 𝐱 = 𝔐 𝐡_M + jauge) ; les trois équations pour a = 0 sans symétrie (calcul formel uniquement) ; la coquille de poussière nulle retrouvée comme correcteur ; particule ponctuelle [E]. ** — **cinquième et dernière partie rédigée le 28 déc. 2026 (Sec. 10.7.6, ≈ 7,3k mots, p. 789–801, script `rec_check14.py` : 48 contrôles, deux relectures indépendantes) : jauge de Lorenz — lemme (équation de trace, gradients, homothétie 2𝐠 = m∂_m𝐠 + a∂_a𝐠 + ℒ_N𝐠) ; **perturbation de masse de Schwarzschild en jauge de Lorenz entièrement démontrée à la main** (famille à cinq paramètres = toutes les perturbations statiques à symétrie sphérique ; régularité sur l'horizon ⇔ α = δm/m ; alors h_tt → −2δm/m à l'infini) ; saut de α à travers une source, valeur de Barack–Lousto/Sago–Barack–Detweiler retrouvée, solution de Berndtson ; résultats cités [E] : Kerr en jauge de Lorenz (Dolan, Kavanagh, Wardell et al.), reconstructions sans potentiel (équations de transport, identité d'Aksteiner–Andersson–Bäckdahl), développements de la méthode du correcteur ; tableau comparatif. **La Sec. 10.7 est terminée (six sous-sections, ≈ 36,7k mots notations comprises, p. 745–801).**
> 8. A particle in circular orbit: radiation and fluxes (7) — tenseur énergie-impulsion d'une particule ; orbites circulaires équatoriales (vol. 1, chap. 11) ; source de Teukolsky pour s = −2 et amplitudes Z^∞_{ℓ𝗆}, Z^ℋ_{ℓ𝗆} (calcul pas à pas) ; flux d'énergie et de moment cinétique à l'infini et à travers l'horizon ; bilan et inspiral adiabatique (lien avec le chap. 12) ; résultats numériques [N] (Schwarzschild jusqu'à l'ISCO, Kerr ; comparaison avec la littérature ; changement de signe du flux d'horizon à Ω = Ω_ℋ, promesse du chap. 8) ; limite post-newtonienne : formule du quadrupôle retrouvée analytiquement, premières corrections (dérivées autant que possible, sinon [E] et comparées au numérique). — **plan détaillé établi le 29 déc. 2026 (Session 52, voir PROGRESS.md) : huit sous-sections, ≈ 30k mots ; prototype numérique `particle_flux_proto.py` validé à 15 chiffres sur la littérature.** **Secs. 10.8.1–10.8.2 rédigées le 29 déc. 2026 (Session 53 : source, géodésique, orbites circulaires, amplitudes Z^∞, Z^ℋ en forme close, fonction radiale distributionnelle ; ≈ 12,5k mots, p. 803–821 ; module `particle_circ.py`, script `rec_check15.py`). **Secs. 10.8.3–10.8.4 rédigées le 29 déc. 2026 (Session 54 : forme d'onde, Ė_∞, L̇_∞ ; modes de Ψ₀, Ė_ℋ, signe et superradiance, frottement de marée ; ≈ 7,1k mots, p. 822–834 ; script `rec_check16.py`) ; **Sec. 10.8.5 rédigée le 29 déc. 2026 (Session 55 : résultats numériques, table et quatre figures ; ≈ 2,8k mots, p. 834–840 ; `particle_fluxes.py`, `rec_figures.py`, `rec_check17.py`) ; restent 10.8.6–10.8.8.**
> 9. Geometry of a perturbed horizon (5) — générateurs perturbés, expansion, cisaillement ; équations de Raychaudhuri et des marées sur l'horizon ; lien cisaillement ↔ Ψ₀ dans la tétrade de Hartle–Hawking ; **formule de Hawking–Hartle** (promesse du chap. 8), condition aux limites téléologique ; **flux d'horizon pour s = ±2** (point laissé en attente au chap. 7) et cohérence avec les relations de conservation de la Sec. 7.10 ; forme de l'horizon déformé (Hartle 1974) [E + exemple].
> 10. Static tidal fields and Love numbers (7) — théorie newtonienne des marées ; moments de marée relativistes [E pour le cadre de Thorne–Hartle] ; perturbations statiques de Schwarzschild (solutions exactes des équations de Regge–Wheeler et de Zerilli statiques ; promesses de l'annexe B) ; **théorème : annulation des nombres de Love électriques et magnétiques de Schwarzschild pour tout ℓ** (démonstration complète), champs scalaire et électromagnétique ; ambiguïtés de la définition (prolongement analytique en ℓ, jauge) discutées précisément ; Kerr : solutions statiques de l'équation radiale (Sec. 7.12), fonction de réponse, partie conservative nulle et partie dissipative ∝ 𝗆Ω_ℋ (démonstration au niveau du scalaire de Teukolsky ; énoncé métrique [E]) ; opérateurs d'échelle (Hui et al., démonstration pour le champ scalaire) et symétrie « Love » [E, générateurs vérifiés par calcul formel] ; nombres de Love dynamiques, non linéaires, autres objets, contraintes observationnelles [E].
> 11. Tidal heating and tidal torquing (5) — champ de marée lentement variable : Ṁ et J̇ en fonction des moments de marée (coefficient de Schwarzschild démontré à partir du développement à basse fréquence du flux d'horizon ; couple de Kerr à l'ordre dominant dérivé, expression complète [E]) ; particule en orbite circulaire : Ė^ℋ/Ė^∞ à l'ordre dominant comparé au numérique de la Sec. 8 [N] ; analogie avec la friction de marée d'un corps visqueux, verrouillage Ω_ℋ = Ω, **superradiance comme accélération de marée** (promesse du chap. 8) ; observabilité (EMRI, contraintes LVK) [E].
> 12. The interior under perturbation: mass inflation (5) — rappel du décalage vers le bleu (chap. 5 et Sec. 9.9.3) ; Vaidya chargé ; relation de Dray–'t Hooft–Redmount (démontrée) ; **modèle de Poisson–Israel** et modèle d'Ori (dérivation de l'inflation de masse, intégration numérique [N]) ; caractère faible de la singularité ; Kerr et théorèmes (Dafermos, Luk–Oh, Dafermos–Luk) [E].
> 13. Computer algebra checks (2)
> 14. Going further ; note historique (2)
>
> Promesses des chapitres précédents couvertes par ce plan (`\fwdref{s:rec}`) : lin.tex (jauges de radiation) ; npf.tex (équations NP avec matière) ; ode.tex ×2 (perturbations statiques) ; teu.tex ×7 (sources, reconstruction, relation Ψ₀–Ψ₄, champs de marée statiques) ; sup.tex ×4 (Hawking–Hartle, partie non décroissante, jauge de radiation sortante, chauffage et couple de marée) ; rin.tex ×3 (reconstruction, réponse de marée statique).
>
> Bibliographie vérifiée le 24 déc. 2026 (Crossref, 60 références ; liste et DOI dans `volume2/biblio_rec_crossref.txt`, à reporter dans ref2.tex au fil de la rédaction) : Wald 1978 ; Cohen–Kegeles 1974 ; Kegeles–Cohen 1979 ; Chrzanowski 1975 ; Stewart 1979 ; Price–Shankar–Whiting 2007 ; Ori 2003 ; Lousto–Whiting 2002 ; Barack–Ori 2001 ; Keidl et al. 2007, 2010 ; Pound–Merlin–Barack 2014 ; Merlin et al. 2016 ; van de Meent 2017 ; Green–Hollands–Zimmerman 2020 (titre exact : *Teukolsky formalism for nonlinear Kerr perturbations*) ; Toomani et al. 2021 ; Hollands–Toomani 2020 ; Dolan–Kavanagh–Wardell 2022 ; Dolan et al. 2024 ; Wardell–Kavanagh–Dolan 2025 ; Aksteiner–Andersson–Bäckdahl 2019 ; Loutrel et al. 2021 ; Detweiler 1978 ; Poisson 1993 ; Cutler–Kennefick–Poisson 1994 ; Tagoshi–Sasaki 1994 ; Mano–Suzuki–Takasugi 1996 ; Tagoshi–Mano–Takasugi 1997 ; Fujita 2012 ; Finn–Thorne 2000 ; Gal'tsov 1982 ; Shah–Friedman–Keidl 2012 ; Hartle 1973, 1974 ; Poisson 2004, 2009 ; Poisson–Vlasov 2010 ; Vega–Poisson–Massey 2011 ; O'Sullivan–Hughes 2014 ; Taylor–Poisson 2008 ; Chatziioannou–Poisson–Yunes 2013 ; Thorne–Hartle 1985 ; Zhang 1986 ; Geroch 1970 ; Hansen 1974 ; Hinderer 2008 ; Damour–Nagar 2009 ; Binnington–Poisson 2009 ; Fang–Lovelace 2005 ; Kol–Smolkin 2012 ; Gürlebeck 2015 ; Landry–Poisson 2015 ; Pani et al. 2015 ; Cardoso et al. 2017 ; Le Tiec–Casals 2021 ; Le Tiec–Casals–Franzin 2021 ; Chia 2021 ; Charalambous–Dubovsky–Ivanov 2021 (×2) ; Hui et al. 2021, 2022 ; Poisson 2021 ; Ivanov–Zhou 2023 ; Ori 1991 ; Dafermos 2005. Repérés par recherche web, à vérifier au moment de les citer : Hollands–Toomani, *Metric reconstruction in Kerr spacetime* (arXiv:2405.18604) ; Casals–Hollands–Pound–Toomani (arXiv:2402.15468) ; Berens–Gravely–Lupsasca (arXiv:2403.20311, 2510.07712) ; Li–Yunes (arXiv:2605.11080) ; Gounis–Kehagias–Riotto (JCAP 2025) ; Bhatt–Chakraborty–Bose (PRD 111, L041504) ; Chakraborty–Saketh–Hinderer–Steinhoff (PRD 2026) ; Perry–Rodriguez (arXiv:2310.03660) ; Chia–Zhou–Ivanov (PRD 111, 063002).

### Part IV — Black holes in interaction

**Ch. 10 — Gravitational radiation and null infinity** (`bon`, 15k)
1. Introduction
2. Quadrupole formula (derivation from Ch. 2); energy, angular and linear momentum fluxes
3. Bondi–Sachs coordinates; asymptotic expansion of the vacuum Einstein equations; link with the conformal completion of Vol. 1 Chap. 2
4. Bondi mass and news; the mass-loss formula (proof); comparison with ADM and Komar masses (Vol. 1 Chap. 5)
5. BMS group, supertranslations, angular-momentum ambiguity
6. Gravitational-wave memory (linear and nonlinear)
7. Peeling and Ψ₄ as the outgoing radiation field; extraction of waveforms

**Ch. 11 — Motion of a small black hole: geodesics, self-force and extreme-mass-ratio inspirals** (`gsf`, 18k)
1. Introduction; matched asymptotic expansions and the point-particle limit
2. Geodesic motion at leading order (derivation from the Einstein equation; Gralla–Wald)
3. Scalar and electromagnetic self-force in curved spacetime: Hadamard Green function, tail term, DeWitt–Brehme–Hobbs
4. Gravitational self-force: MiSaTaQuWa equation; Detweiler–Whiting singular/regular decomposition; motion as a geodesic of the effective metric
5. Regularization in practice: mode-sum and puncture schemes
6. Orbital dynamics in Kerr with action-angle variables (builds on Vol. 1 Chap. 11): adiabatic inspiral, flux balance for *E*, *L_z* and the Carter constant, resonances
7. Two-timescale expansion, post-adiabatic orders and second-order self-force (overview)
8. Conservative effects: ISCO shift, redshift invariant, first law of binary mechanics
9. EMRIs as probes of the Kerr geometry

**Ch. 12 — Initial data and exact multi-black-hole configurations** (`ini`, 17k)
1. Introduction
2. 3+1 decomposition: Gauss–Codazzi, constraint and evolution equations (generalizing the 𝒩+1 decomposition of Vol. 1 Sec. 5.3)
3. Conformal method; time-symmetric data: Brill–Lindquist and Misner solutions; topology and Einstein–Rosen bridges (Vol. 1 Chap. 9)
4. Bowen–York extrinsic curvature; punctures; conformal thin-sandwich and quasi-equilibrium data (helical Killing vector)
5. Apparent horizons and MOTS in initial data: common-horizon formation in Brill–Lindquist data [N]; Penrose inequality [E for the proof]; link with Vol. 1 Chap. 18
6. Exact static solutions: Majumdar–Papapetrou; Weyl class and the Bach–Weyl double Schwarzschild with strut (conical singularity derived); double Kerr (overview)
7. Exact dynamical solutions: Kastor–Traschen (merging black holes in de Sitter); the C-metric (accelerating black holes)
8. Interaction energy, binding energy and the area theorem bounds on radiated energy (Hawking)

**Ch. 13 — Binary black holes: inspiral** (`bin`, 16k)
1. Introduction: the three approximation schemes and their domains
2. Newtonian binary with quadrupole radiation: chirp, Peters' equations, circularization
3. Post-Newtonian expansion: 1PN equations of motion (Einstein–Infeld–Hoffmann, derived), periastron advance; structure of higher orders [E]
4. Spin effects: spin–orbit and spin–spin couplings, precession, effective spin
5. Skeletonization of black holes: point particles, multipole moments of Kerr, effacement, finite-size effects and the role of vanishing Love numbers (Ch. 9)
6. Effective-one-body formalism: principle, 2PN map (derived), link with the test-particle limit (Vol. 1 Chaps. 7, 11)
7. Post-Minkowskian scattering: 1PM/2PM scattering angle (derived), state of the art [E]
8. Comparing PN, self-force and numerical relativity

**Ch. 14 — Black-hole mergers** (`mer`, 18k)
1. Introduction
2. Event horizon of a merger: pair of pants, caustics and crossover set, topology (toroidal phases), null generators entering the horizon (Vol. 1 Sec. 2.6)
3. An exactly solvable merger: the extreme-mass-ratio limit (Emparan–Martínez) from null geodesics of Schwarzschild/Kerr
4. Quasi-local description: evolution of MOTS, stability operator, dynamical horizons, area balance law (completing Vol. 1 Chap. 18)
5. Solving the Einstein equation numerically: hyperbolic formulations (generalized harmonic, BSSN), gauge conditions, excision and moving punctures (principles) [E]
6. Head-on collision and the close-limit approximation (Price–Pullin; computed with the Zerilli equation of Ch. 3) [N]
7. Anatomy of a quasi-circular merger: waveform, radiated energy, final mass and spin (simple analytic estimates vs. fits)
8. Gravitational recoil (derivation of the leading-order kick; superkicks)
9. High-energy collisions, cosmic censorship and the hoop conjecture
10. Observational confrontation: tests of the area theorem and of the Kerr nature of the remnant

### Part V — Quantum aspects   *(→ Volume 3, décision du 29 déc. 2026)*

**Ch. 15 — Quantum fields in curved spacetime and the Unruh effect** (`qft`, 22k)
1. Introduction
2. From the harmonic oscillator to a free field in Minkowski spacetime: canonical quantization, Fock space
3. Klein–Gordon field on a globally hyperbolic spacetime: symplectic structure, Klein–Gordon product, choice of complex structure
4. Bogoliubov transformations; particle creation (worked example: sudden expansion; moving mirror)
5. Ambiguity of the particle notion; algebraic formulation: Weyl algebra, states, GNS
6. Two-point functions; Hadamard states; point-splitting renormalization of the stress-energy tensor; Wald's axioms; trace anomaly (2D derivation; 4D [E])
7. Rindler spacetime (as a Killing horizon, Vol. 1 Chap. 4): Rindler modes, Unruh modes, derivation of the Unruh temperature
8. Thermal states: KMS condition; Bisognano–Wichmann theorem [E]; Unruh–DeWitt detectors
9. Euclidean viewpoint: periodicity in imaginary time and absence of conical singularity
10. Spin 1/2, spin 1 and linearized gravity (what changes)

**Ch. 16 — Hawking radiation** (`haw`, 20k)
1. Introduction
2. Quantum field on a collapse spacetime (Oppenheimer–Snyder and Vaidya backgrounds of Vol. 1 Chaps. 14–15): geometric optics near the horizon, the exponential redshift relation
3. Hawking's derivation: Bogoliubov coefficients, Planck spectrum at *T*_H = κ/2π — proof of Property 16.x of Vol. 1; independence from the details of collapse
4. Thermal character: density matrix of the outgoing modes, correlations with interior partners
5. Eternal black holes: Boulware, Hartle–Hawking and Unruh states; regularity on the horizons; uniqueness of the Hartle–Hawking state (Kay–Wald) [E]
6. Rotating and charged black holes: chemical potentials, spontaneous superradiant emission (Starobinsky–Unruh), non-existence of a Hartle–Hawking state on Kerr [E]
7. Greybody factors (from Chs. 3 and 6); emission rates and spectra; Page's results [N]; spin-down and evaporation law; lifetimes; primordial black holes
8. The stress-energy tensor: 2D models (Davies–Fulling–Unruh; Christensen–Fulling), 4D results [E]; negative energy flux through the horizon
9. Back-reaction: semiclassical Einstein equation, evaporating Vaidya models, limits of validity
10. Robustness and the trans-Planckian question; analogue black holes
11. Quantum effects in the interior: stress tensor at the Cauchy horizon [E]

**Ch. 17 — Black-hole entropy: from thermodynamics to statistical mechanics** (`ent`, 20k)
1. Introduction (continuing Vol. 1 Chaps. 16–17)
2. Euclidean gravitational path integral: Gibbons–Hawking–York boundary term, on-shell action of Schwarzschild and Kerr–Newman (computed), *S* = *A*/4; Hawking–Page transition
3. Entropy toolkit: von Neumann entropy, relative entropy and its monotonicity, entanglement entropy of a region, area-law divergence
4. Generalized entropy and the generalized second law: Bekenstein's argument, the Unruh–Wald buoyancy resolution, Wall's proof for free fields (detailed in the Rindler/Killing-horizon setting)
5. Entropy bounds: Bekenstein bound (Casini's formulation), covariant (Bousso) bound, holographic principle
6. The BTZ black hole: geometry, thermodynamics, Brown–Henneaux asymptotic symmetries (central charge derived), Cardy formula and microscopic entropy
7. Extremal and near-extremal black holes: AdS₂ throats (Vol. 1 Chap. 13), Kerr/CFT (central charge derived), Strominger–Vafa [E]
8. Quantum corrections: logarithmic corrections; Jackiw–Teitelboim gravity and the Schwarzian; density of states of near-extremal black holes
9. Other approaches (loop quantum gravity, induced gravity, fuzzballs): brief guide

**Ch. 18 — The information problem** (`inf`, 16k)
1. Introduction
2. Hawking's argument: pure-to-mixed evolution; the Penrose diagram of an evaporating black hole (cf. Vol. 1 Chaps. 14–15)
3. Page's theorem (proof) and the Page curve; Hayden–Preskill
4. The sharpened paradox: nice slices, strong subadditivity and firewalls (AMPS); complementarity
5. Options: information loss (Unruh–Wald), remnants, unitarity; soft hair
6. Fine-grained gravitational entropy: Ryu–Takayanagi/HRT, quantum extremal surfaces
7. The island formula and the Page curve: a fully worked 2D example (eternal black hole in JT gravity coupled to a bath)
8. Replica wormholes: derivation of the island rule from the gravitational path integral (structure of the argument) [E in part]
9. What is and is not resolved; algebraic viewpoint (type III → type II, entropy as generalized entropy)
10. Black holes as decoherers (Danielson–Satishchandran–Wald), derived for a Killing horizon

### Part VI — Black holes in their astrophysical environment   *(→ Volume 3, décision du 29 déc. 2026)*

**Ch. 19 — Black-hole electrodynamics** (`ele`, 18k)
1. Introduction; orders of magnitude (why astrophysical black holes are uncharged but magnetized)
2. Maxwell fields on Kerr: Wald's solution from Killing vectors (proof), Wald charge, flux expulsion at extremality (Meissner effect)
3. The horizon as a membrane: surface charge, current and resistivity (Damour; Znajek); Ohmic dissipation and the first law
4. Force-free electrodynamics: degenerate fields, field sheets, Euler potentials, stationary axisymmetric case and the stream (Grad–Shafranov) equation
5. Light surfaces; the Znajek horizon condition
6. The Blandford–Znajek process: split-monopole solution to first/second order in *a* (derived), power and efficiency, relation to the Penrose process and negative Killing energy (Vol. 1 Chap. 11)
7. Vacuum gaps, pair creation and plasma supply
8. Ideal GRMHD: equations, frozen-in theorem, conserved quantities along flow lines; MHD Penrose process
9. Going further: jets in simulations and observations

**Ch. 20 — Accretion onto black holes** (`acc`, 20k)
1. Introduction; Eddington limit, accretion efficiency (Vol. 1 Sec. 11.6)
2. Relativistic hydrodynamics in a nutshell; Bernoulli and Kelvin theorems
3. Spherical accretion: Bondi and Michel solutions, sonic point, the sonic horizon as an acoustic black hole
4. Bondi–Hoyle–Lyttleton accretion and dynamical friction (Chandrasekhar's formula derived; relativistic corrections)
5. Thin disks: Novikov–Thorne/Page–Thorne structure and flux (derivation), spectrum, inner edge, spin measurements (continuum fitting, iron line)
6. Evolution of the black hole by accretion: Bardeen's spin-up law (derived), Thorne's limit, Bardeen–Petterson alignment, Salpeter time, Sołtan argument
7. Thick disks: relativistic tori, von Zeipel cylinders, Polish doughnuts, cusp and Roche-lobe overflow
8. Angular-momentum transport: magnetorotational instability (local derivation), α-viscosity
9. Hot flows: ADAF/RIAF, SANE vs. MAD states; link with EHT images and polarization (Vol. 1 Chaps. 8, 12)
10. Tidal disruption of stars: Hills mass, fallback rate
11. Environmental imprints on gravitational waves: disks, dark-matter spikes, boson clouds (Ch. 7)

### Appendices

- **A — Spin-weighted spherical harmonics** (`swh`, 9k, **done**): definition via ð, explicit formulas, orthogonality, completeness, sum rule, vector and tensor harmonics. *(Revision 15 Dec 2026: the spheroidal eigenvalue problem is moved to Chapter 6, where the Teukolsky separation constant is defined; the general addition theorem (Wigner D-functions) is not treated — only the same-point sum rule is proved.)*
- **B — Linear ODEs in the complex domain** (`ode`, 8k): Frobenius method, regular/irregular singular points, hypergeometric and (confluent) Heun equations, three-term recurrences and continued fractions (Pincherle), WKB and connection formulas.
- ~~**C — Distributions and Green functions for wave equations** (`grf`, 7k)~~: **removed** (decision of the author, 20 Dec 2026); the Laplace-transform conventions and the Green function of the radial equation are in Chap. 4. If retarded Green functions or the Hadamard form are needed later (Chaps. 11, 15), they will be introduced there. The following appendices keep their plan letters for now; `bholes2.tex` numbers them automatically.
- **D — Hilbert-space and operator-algebra toolkit** (`alg`, 7k): Fock space, CCR, density matrices, entropy inequalities, modular theory in a nutshell, von Neumann algebra types.
- **E — SageMath and Python computations** (`sam2`, 3k): list of notebooks backing each chapter (one notebook at least per chapter), in the manner of Vol. 1 App. D.
- **F — Numerical data** (`num`, 2k): tables of QNM frequencies, amplification and greybody factors, fluxes, with the generating codes.

**Total cible** : 20 chapitres ≈ 361k ; à ramener à ≈ 310k en resserrant à la rédaction (les tailles ci-dessus sont des plafonds), + annexes ≈ 35k. Si vous préférez coller strictement aux 18 chapitres du volume 1, les fusions naturelles sont 4+5 et 13+14.

---

## 4. Bibliographie de travail (passe du 14 décembre 2026)

Convention : **(V1)** = déjà dans `ref.tex` du volume 1 ; **✓** = existence et référence contrôlées en ligne pendant cette passe ; les autres sont citées de mémoire et **seront contrôlées une à une (DOI) avant d'entrer dans `ref.tex`** — aucune référence ne sera ajoutée sans cette vérification.

**Monographies et revues transversales** — Chandrasekhar 1983 (V1) ; Frolov & Novikov 1998 (V1) ; Poisson 2004 (V1) ; Wald 1984, 1994 (V1) ; Pound & Wardell 2021 (V1, ✓) ; Maggiore, *Gravitational Waves* vol. 1 (2007) et 2 (2018) ; Poisson & Will 2014 (V1) ; Baumgarte & Shapiro 2010 (V1) ; Shibata 2016 (V1) ; Reall 2024 (V1).

**Ch. 1–2** — Newman & Penrose 1962 ; Geroch, Held & Penrose 1973 ; Penrose & Rindler 1984/86 ; Stewart, *Advanced General Relativity* (1991) ; Kinnersley 1969 ; Goldberg & Sachs 1962 ; Stewart & Walker 1974 ; Isaacson 1968 ; Griffiths & Podolský 2009 (V1) ; Andersson, Bäckdahl & Blue 2018 (V1).

**Ch. 3–5** — Regge & Wheeler 1957 ; Vishveshwara 1970 ; Zerilli 1970 ; Moncrief 1974 ; Gerlach & Sengupta 1979 ; Martel & Poisson 2005 ; Kodama & Ishibashi 2003 ; Spiers, Pound & Wardell 2023 (2ᵉ ordre, ✓ arXiv:2306.17847) ; Leaver 1985, 1986 ; Schutz & Will 1985 ; Price 1972 ; Nollert 1999 ; Kokkotas & Schmidt 1999 ; Berti, Cardoso & Starinets 2009 ; Berti et al., *Black hole spectroscopy: from theory to experiment*, CQG **43**, 123001 (2026) ✓ ; Jaramillo, Panosso Macedo & Al Sheikh, PRX **11**, 031003 (2021) ✓ ; Panosso Macedo & Zenginoğlu, Front. Phys. 2025 ✓ ; Destounis & Duque 2023 ✓ ; Wald 1979 ; Kay & Wald 1987 ; Dafermos & Rodnianski 2013 (V1) ; Dafermos, Holzegel & Rodnianski, Acta Math. 2019 ; Dafermos, Holzegel, Rodnianski & Taylor 2021 ✓ ; Gregory & Laflamme 1993.

**Ch. 6–9** — Teukolsky 1973 ; Press & Teukolsky 1973 ; Teukolsky & Press 1974 (V1) ; Starobinsky 1973 (V1) ; Whiting 1989 ; Shlapentokh-Rothman 2015 ; Sasaki & Nakamura 1982 ; Sasaki & Tagoshi 2003 ; Brito, Cardoso & Pani, *Superradiance*, LNP 971 (2020) ✓ ; Detweiler 1980 ; Dolan 2007 ; Baumann, Chia & Porto 2019 ; Dafermos, Holzegel & Rodnianski 2019 (|a| ≪ M) ✓ ; Shlapentokh-Rothman & Teixeira da Costa 2020/2023 (|a| < M) ✓ ; Häfner, Hintz & Vasy 2021 et arXiv:2506.21183 (stabilité linéaire, tout le domaine sous-extrémal) ✓ ; Klainerman & Szeftel 2021–22, Giorgi, Klainerman & Szeftel, PAMQ **20**, 2865 (2024) ✓ ; Aretakis 2013–18 (V1) ; Yang et al. 2012 (eikonal Kerr) ; Chrzanowski 1975 ; Cohen & Kegeles 1974 ; Wald 1978 ; Green, Hollands & Zimmerman 2020 ; Berens, Gravely & Lupsasca 2024 ✓ ; Hawking & Hartle 1972 (V1) ; Poisson 2004 (absorption) ; Binnington & Poisson 2009 ; Damour & Nagar 2009 ; Le Tiec & Casals 2021 ; Chia 2021 ; Charalambous, Dubovsky & Ivanov 2021 ✓ ; Poisson & Israel 1990 (V1) ; Dafermos & Luk 2017 ; LVK, GW250114, PRL **135**, 111403 (2025) ✓ et PRL **136**, 041403 (2026) ✓.

**Ch. 10–14** — Bondi, van der Burg & Metzner 1962 ; Sachs 1962 ; Mädler & Winicour 2016 ; Christodoulou 1991 ; Mino, Sasaki & Tanaka 1997 ; Quinn & Wald 1997 ; Detweiler & Whiting 2003 ; Gralla & Wald 2008 ; Poisson, Pound & Vega 2011 ; Barack & Pound 2019 ; Wardell et al. 2023 ✓ ; Le Tiec, Blanchet & Whiting 2012 ; Blanchet, Living Rev. Relativ. **27** (2024) (V1, ✓) ; Peters 1964 ; Buonanno & Damour 1999 ; Driesse et al., PRL 2024 et 2026 (5PM) ✓ ; Gourgoulhon 2012 (3+1, V1) ; Cook 2000 ; Brill & Lindquist 1963 ; Misner 1963 ; Bowen & York 1980 ; Brandt & Brügmann 1997 ; Kastor & Traschen 1993 ; Pretorius 2005 ; Campanelli et al. 2006 ; Baker et al. 2006 ; Price & Pullin 1994 ; Matzner et al. 1995 (V1) ; Emparan & Martínez 2016 ; Pook-Kolb et al. 2019–21 ✓ ; Ashtekar & Krishnan 2004, 2025 (V1) ; LVK, GWTC-4.0 (2025–26) ✓.

**Ch. 15–18** — Hawking 1975 (V1) ; Unruh 1976 (V1) ; Wald 1975 ; Birrell & Davies 1982 ; Fulling 1989 ; Parker & Toms 2009 ; Fabbri & Navarro-Salas 2005 (V1) ; Hollands & Wald, Phys. Rep. 2015 ✓ ; Kay, *QFT in curved spacetime*, 2ᵉ éd., arXiv:2308.14517 ✓ ; Kay & Wald 1991 (V1) ; Fredenhagen & Haag 1990 ; Dappiaggi, Moretti & Pinamonti 2011 ; Gérard, Häfner & Wrochna (état d'Unruh sur Kerr) ; Bisognano & Wichmann 1975 ; Gibbons & Hawking 1977 (V1) ; Page 1976 (V1) ; Christensen & Fulling 1977 ; Barceló, Liberati & Visser 2011 ; Hollands, Wald & Zahn 2020 ✓ ; Bekenstein 1973–81 (V1) ; Unruh & Wald 1982 ; Wall 2012 ; Casini 2008 ; Bousso 2002 (V1) ; Bañados, Teitelboim & Zanelli 1992 ; Brown & Henneaux 1986 ; Strominger 1998 ; Strominger & Vafa 1996 (V1) ; Guica et al. 2009 (V1) ; Compère 2017 (V1) ; Sen 2012 ; Iliesiu & Turiaci 2021 ; Rakic, Rangamani & Turiaci 2023 ✓ ; Mertens & Turiaci 2023 ; Hawking 1976 ; Page 1993 ; Hayden & Preskill 2007 ; Almheiri, Marolf, Polchinski & Sully 2013 ; Mathur 2009 ; Harlow 2016 ; Unruh & Wald 2017 ; Penington 2020 ; Almheiri, Engelhardt, Marolf & Maxfield 2019 ; Almheiri et al., *The entropy of Hawking radiation*, RMP 2021 ✓ ; Penington, Shenker, Stanford & Yang 2022 ; Almheiri et al. 2020 (replica wormholes) ✓ ; Witten 2018 (RMP), 2022 (*Gravity and the crossed product*) ✓ ; Chandrasekaran, Longo, Penington & Witten 2023 ✓ ; Danielson, Satishchandran & Wald 2022–23 ✓.

**Ch. 19–20** — Wald 1974 ; Blandford & Znajek 1977 ; Znajek 1977 (V1) ; Damour 1978 (V1) ; Thorne, Price & Macdonald 1986 ; Komissarov 2004 ; Gralla & Jacobson, MNRAS **445**, 2500 (2014) ✓ ; Lasota et al. 2014 (V1) ; Tchekhovskoy, Narayan & McKinney 2011 ; Bondi 1952 ; Michel 1972 ; Chandrasekhar 1943 ; Shakura & Sunyaev 1973 ; Novikov & Thorne 1973, Page & Thorne 1974 (V1) ; Bardeen 1970, Thorne 1974 (V1) ; Abramowicz, Jaroszyński & Sikora 1978 ; Balbus & Hawley 1991, 1998 ; Narayan & Yi 1994 ; Abramowicz & Fragile 2013 (V1) ; Rezzolla & Zanotti 2013 (V1) ; Shapiro & Teukolsky 1983 ; Frank, King & Raine 2002 ; Rees 1988 ; EHT Collaboration 2019–2024 (V1) et A&A **704**, A91 (2025) (polarisation multi-époques de M87*) ✓ ; Barausse, Cardoso & Pani 2014 ; Bertone 2024 ✓.

---

## 5. Protocole de vérification

1. **Calcul formel systématique.** Chaque formule encadrée et chaque étape non triviale est recalculée dans un notebook SageMath (SageManifolds, comme au volume 1) ou SymPy, versionné dans `sage/` et cité en annexe E. Exemples : équations NP vérifiées sur Kerr en tétrade de Kinnersley ; équations de Regge–Wheeler/Zerilli obtenues en injectant l'ansatz dans le tenseur de Ricci linéarisé ; équation de Teukolsky vérifiée en appliquant l'opérateur à Ψ₀ calculé à partir d'une perturbation test.
2. **Contrôles numériques.** Fréquences quasi-normales (Leaver) confrontées aux tables de Berti–Cardoso–Starinets ; facteurs d'amplification superradiante, flux d'une particule en orbite circulaire, taux d'émission de Page.
3. **Double dérivation** pour les résultats clés (p. ex. *T*_H par Bogoliubov et par régularité euclidienne ; Love = 0 par RWZ et par Teukolsky).
4. **Contrôle des limites** : *a* → 0, ℓ → ∞, limite newtonienne, limite extrémale, cohérence dimensionnelle.
5. **Relecture contradictoire** de chaque chapitre terminé par un relecteur indépendant n'ayant pas vu la rédaction (audit des preuves, des hypothèses et des renvois au volume 1), puis compilation LaTeX complète sans avertissement de référence.
6. **Journal d'écarts** : toute divergence avec la littérature (signe, facteur, convention) est consignée dans `VERIFICATION.md` avec sa résolution.

Limite à garder en tête : ce protocole réduit fortement le risque d'erreur mais ne remplace pas la relecture par un spécialiste ; les énoncés **[E]** reposent sur la littérature citée.

---

## 6. Organisation en sessions

| Étape | Contenu | Sessions |
|---|---|---|
| 0 | Ce plan ; validation | 1 (celle-ci) |
| 1 | Infrastructure : arborescence `Notes2/`, préambule repris du volume 1, renvois `xr-hyper`, `ref2.tex`, environnement SageMath, gabarit de chapitre, `CONVENTIONS.md` (signes NP, Fourier e^{−iωt}, normalisations) | 1 |
| 2 | Partie I (ch. 1–2) + annexes A, B | 3 |
| 3 | Partie II (ch. 3–5) + annexe C | 4 |
| 4 | Partie III (ch. 6–9) | 5 |
| 5 | Partie IV (ch. 10–14) | 6 |
| 6 | Partie V (ch. 15–18) + annexe D | 5 |
| 7 | Partie VI (ch. 19–20) | 3 |
| 8 | Annexes E–F, préface, index, harmonisation, relecture globale | 2 |

Soit ≈ 30 sessions. Chaque session se termine par : chapitre compilé (PDF), notebooks, mise à jour de `PROGRESS.md` (état, décisions, points ouverts) pour que la session suivante reparte sans perte.

**Persistance.** L'espace de travail actuel n'est conservé que quelques semaines. Pour un projet de cette durée, le plus sûr est un dépôt GitHub (par exemple un fork de `BHLectures` ou un dépôt dédié) sur lequel je pousse à chaque session.

---

## 7. Points à trancher avant de commencer

1. **Périmètre** : le découpage en 6 parties / 20 chapitres vous convient-il, ou faut-il rééquilibrer (p. ex. moins d'astrophysique, plus de quantique, ou ajout d'un chapitre « trous noirs au-delà de la RG / objets exotiques ») ?
2. **Politique [D]/[E]** : acceptez-vous que les grands théorèmes d'analyse (stabilité, décroissance) et quelques résultats de gravité quantique soient énoncés avec références plutôt que démontrés ?
3. **Signature et NP** : je propose de garder (−,+,+,+) partout, y compris pour le formalisme NP (au prix de différences de signe avec Chandrasekhar, qui seront tabulées).
4. **Auteur et licence** : le volume 1 est sous CC BY-NC-SA 4.0 ; le volume 2 en reprend le préambule et le style, il devra donc porter la même licence et créditer le volume 1. La page de titre doit indiquer clairement qu'il ne s'agit pas d'un texte d'Éric Gourgoulhon : sous quel nom d'auteur souhaitez-vous le publier ?
5. **Dépôt** : où dois-je versionner le travail ?

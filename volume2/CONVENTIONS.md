# Conventions for Volume 2

## Inherited from Volume 1 (do not change)
- Signature (−,+,+,+); spacetime dimension *n*, set to 4 where stated; geometrized units G = c = 1 (ħ and k_B kept explicit in Part V).
- Curvature (MTW): Riem(ω,w,u,v) = ⟨ω, ∇_u∇_v w − ∇_v∇_u w − ∇_[u,v] w⟩, components R^γ_{δαβ}; Ricci R_{αβ} = R^μ_{αμβ}; Einstein equation as in Vol. 1 Chap. 1.
- Greek indices: spacetime (0…n−1); Latin a, b,…: cross-sections 𝒮 (2…n−1); Latin i, j,…: spatial.
- Null normals: **ℓ** tangent to the horizon generators, **k** transverse, **k·ℓ = −1** (Vol. 1 Chap. 3); κ = non-affinity coefficient / surface gravity; θ_(ℓ), σ expansion and shear.
- Schwarzschild: mass *m*, coordinates (t,r,θ,φ), ingoing Eddington–Finkelstein (t̃,r,θ,φ). Kerr: parameters (m,a), Boyer–Lindquist (t,r,θ,φ), Kerr coordinates (t̃,r,θ,φ̃), ρ² = r² + a²cos²θ, Δ = r² − 2mr + a², horizon radii r_±, Ω_H.
- LaTeX: macros of `preamble.tex` (`\w{}`, `\wl`, `\Hor`, `\scri`, `\encadre`, `\defin`, …); environments `tprop`, `tlemma`, `tdef`, `texample`, `remark`, `hist`, `notation`.

## New in Volume 2 (frozen after Chapter 1, 14 Dec 2026)

### Null tetrad and Newman–Penrose formalism (Chap. 1, all machine-checked: `sage/npf_*.py`)
- **Null tetrad** (ℓ, k, m, m̄): ℓ, k real future-directed null, **ℓ·k = −1, m·m̄ = +1**, all other products zero; g = −ℓ⊗k − k⊗ℓ + m⊗m̄ + m̄⊗m. The second real null vector is called **k** as in Vol. 1 (it is *n* in the NP literature; in these notes *n* = spacetime dimension / unit normal).
- Tetrad indices a, b, c… ∈ {0,1,2,3}: e₀ = ℓ, e₁ = k, e₂ = m, e₃ = m̄; η₀₁ = η₁₀ = −1, η₂₃ = η₃₂ = +1; complex conjugation = exchange 2 ↔ 3.
- Connection coefficients: ∇_{e_c} e_b = Γ^a_{bc} e_a (as Vol. 1), Γ_{abc} = g(e_a, ∇_{e_c} e_b) = −Γ_{bac}.
- **Spin coefficients** (LaTeX `\spk` = ϰ for the standard κ, `\spr` = ϱ for the standard ρ; κ is kept for surface gravity, ρ² = r² + a²cos²θ):
  ϰ = −m·∇_ℓ ℓ, τ = −m·∇_k ℓ, σ = −m·∇_m ℓ, ϱ = −m·∇_m̄ ℓ;
  π = m̄·∇_ℓ k, ν = m̄·∇_k k, μ = m̄·∇_m k, λ = m̄·∇_m̄ k;
  ε = −½(k·∇_ℓ ℓ − m̄·∇_ℓ m), γ, β, α: same with ∇_k, ∇_m, ∇_m̄.
  These take the **same values** as in Newman–Penrose 1962 / Chandrasekhar 1983 [signature (+,−,−,−)] for the same tetrad, so all NP equations have their standard form.
- Directional derivatives: D = ∇_ℓ, `\Dk` (△) = ∇_k (the "Δ" of the literature; Δ is kept for r² − 2mr + a²), δ = ∇_m, δ̄ = ∇_m̄.
- **Weyl scalars**: Ψ₀ = C(ℓ,m,ℓ,m), Ψ₁ = C(ℓ,k,ℓ,m), Ψ₂ = C(ℓ,m,m̄,k), Ψ₃ = C(ℓ,k,m̄,k), Ψ₄ = C(k,m̄,k,m̄) (C = Weyl tensor, MTW sign). Kerr/Kinnersley: Ψ₂ = mϱ³ = −m/(r − ia cosθ)³; Schwarzschild: Ψ₂ = −m/r³.
- **Ricci scalars**: Φ₀₀ = ½R(ℓ,ℓ), Φ₀₁ = ½R(ℓ,m), Φ₀₂ = ½R(m,m), Φ₁₁ = ¼[R(ℓ,k) + R(m,m̄)], Φ₁₂ = ½R(k,m), Φ₂₂ = ½R(k,k); the NP "Λ" is written R/24 (Λ = cosmological constant).
- Geometric meaning: ℓ geodesic ⇔ ϰ = 0; non-affinity coefficient κ = ε + ε̄; expansion θ_(ℓ) = −2 Re ϱ; twist ω = Im ϱ; shear tensor σ = −σ m̄⊗m̄ − σ̄ m⊗m.
- Tetrad transformations: class I (null rotation about ℓ, parameter a: m′ = m + aℓ), class II (about k, parameter b: m′ = m + bk), class III (ℓ′ = Aℓ, k′ = k/A, m′ = e^{iχ}m). Prime operation: ℓ ↔ k, m ↔ m̄ (ϰ′ = −ν, σ′ = −λ, ϱ′ = −μ, τ′ = −π, ε′ = −γ, β′ = −α, Ψ′ₙ = Ψ₄₋ₙ).
- **GHP**: type {p,q}: η′ = A^{(p+q)/2} e^{i(p−q)χ/2} η; boost weight b = (p+q)/2, spin weight s = (p−q)/2; þ = D − pε − qε̄, þ′ = △ − pγ − qγ̄, ð = δ − pβ − qᾱ, ð′ = δ̄ − pα − qβ̄. Ψₙ is of type {4−2n, 0}.
- Petrov quartic: P(b) = Ψ₀ + 4Ψ₁b + 6Ψ₂b² + 4Ψ₃b³ + Ψ₄b⁴; I = Ψ₀Ψ₄ − 4Ψ₁Ψ₃ + 3Ψ₂², J = det[[Ψ₄,Ψ₃,Ψ₂],[Ψ₃,Ψ₂,Ψ₁],[Ψ₂,Ψ₁,Ψ₀]]; C_{abcd}C^{abcd} = 16 Re I.
- **Kinnersley tetrad** (Kerr, Boyer–Lindquist): ℓ = ((r²+a²)/Δ, 1, 0, a/Δ), k = (r²+a², −Δ, 0, a)/(2ρ²), m = (ia sinθ, 0, 1, i/sinθ)/(√2 (r + ia cosθ)); ℓ = [2(r²+a²)/Δ] ℓ_V1, k = [Δ/(2ρ²)] k_V1 in terms of the principal null vectors of Vol. 1 Sec. 10.4.

### Other conventions (fixed, to be used from Chap. 2 on)
- **Time dependence of modes**: e^{−iωt} e^{+imφ}; stable modes have Im ω < 0.
- Fourier/Laplace transforms: f̂(ω) = ∫ f(t) e^{+iωt} dt.
- Tortoise coordinate r_*: dr_*/dr = (r² + a²)/Δ (reduces to (1 − 2m/r)^{−1} for a = 0).
- Spin weight s: a quantity η has spin weight s if η → e^{isψ} η under m → e^{iψ} m.
- Perturbation expansion: g(ε) = g + ε h + ½ ε² j + O(ε³); h_{αβ} denotes the first-order metric perturbation, indices moved with the background metric.
- Cross-volume references: `\IChap{}`, `\ISec{}`, `\IEq{}`, `\IProp{}`, `\IDef{}`, `\IFig{}`, `\Iref{}` (labels of Vol. 1 with prefix `I-`).
- Results stated without complete proof carry the tag `\stated`.

## Functions on the sphere (Appendix A)
- Unit sphere: metric q̊, connection D̊, area form ε̊ (ε̊(e_θ, e_φ) = 1); complex dyad m = (e_θ + i e_φ)/√2; indices a, b on S².
- ð̊ η = −(∂_θ + (i/sin θ)∂_φ − s cot θ) η (raises s), ð̊′ η = −(∂_θ − (i/sin θ)∂_φ + s cot θ) η (lowers s) — the ð, ð̄ of Newman–Penrose 1966; GHP operators for the Minkowski/Schwarzschild tetrads: ð = −ð̊/(√2 r), ð′ = −ð̊′/(√2 r); (ð̊′ð̊ − ð̊ð̊′)η = 2sη.
- Y_ℓm with Condon–Shortley phase; ₛY_ℓm = √((ℓ−s)!/(ℓ+s)!) ð̊^s Y_ℓm (s ≥ 0), (−1)^s √((ℓ+s)!/(ℓ−s)!) ð̊′^{−s} Y_ℓm (s ≤ 0); ð̊ ₛY = √((ℓ−s)(ℓ+s+1)) ₛ₊₁Y, ð̊′ ₛY = −√((ℓ+s)(ℓ−s+1)) ₛ₋₁Y; conj(ₛY_ℓm) = (−1)^{m+s} ₋ₛY_ℓ,−m; ₋₂Y₂₂ = √(5/64π)(1 + cos θ)² e^{2iφ}.
- Vector/tensor harmonics (Martel–Poisson): Y_a = D̊_a Y, X_a = −ε̊_a^b D̊_b Y, Y_ab = D̊_aD̊_bY + ½ℓ(ℓ+1) q̊_ab Y, X_ab = −½(ε̊_a^c D̊_b + ε̊_b^c D̊_a) D̊_c Y; norms ℓ(ℓ+1) and ½(ℓ−1)ℓ(ℓ+1)(ℓ+2); dyad components involve N_1 = [ℓ(ℓ+1)/2]^{1/2}, N_2 = ½[(ℓ−1)ℓ(ℓ+1)(ℓ+2)]^{1/2}.

## Schwarzschild perturbations (Chapter 3)
- Azimuthal number: sans-serif m (`\mm`) everywhere in Vol. 2; m is the mass, **m** the dyad/tetrad vector.
- f = 1 − 2m/r; indices a, b ∈ {t, r}, A, B ∈ {θ, φ}; r_a = ∂_a r; tortoise r_* = r + 2m ln(r/2m − 1); wave operator W_V ψ = −∂_t²ψ + ∂_{r*}²ψ − Vψ.
- Potentials: V^(s)_ℓ = f[ℓ(ℓ+1)/r² + 2m(1−s²)/r³] (s = 0 scalar, 1 electromagnetic, 2 Regge–Wheeler); Zerilli V^Z_ℓ; λ_ℓ = (ℓ−1)(ℓ+2), Λ_ℓ = λ_ℓ + 6m/r.
- Metric perturbation coefficients: even h_ab, j_a, K, G; odd h_a, h_2; Regge–Wheeler gauge j_a = G = h_2 = 0 with H_0 = h_tt/f, H_1 = h_tr, H_2 = f h_rr; gauge generators ξ_a, ξ (even), Ξ (odd); gauge-transformed quantities carry a hat.
- Master functions (Martel–Poisson normalization): Ψ_odd = (2r/λ_ℓ)(∂_r h̃_t − ∂_t h̃_r − 2h̃_t/r) (Cunningham–Price–Moncrief), Ψ_even = (2r/ℓ(ℓ+1))[K̃ + (2/Λ_ℓ)(r^a r^b h̃_ab − r r^a ∂_a K̃)] (Zerilli–Moncrief); ψ_RW = f h_r/r = ½∂_tΨ_odd; electromagnetic ψ^o = β, ψ^e = r²(∂_r a_t − ∂_t a_r)/ℓ(ℓ+1).
- δRic coefficients in RW gauge: even 𝒜_ab, ℬ_a, 𝒞, 𝒟; odd 𝒫_a, 𝒫.
- Chandrasekhar transformation: 𝖶_ℓ = β_ℓ + 6mf/(r(λ_ℓ r + 6m)), β_ℓ = λ_ℓ(λ_ℓ+2)/(12m); V^(2) = 𝖶² − d𝖶/dr_* − β², V^Z = 𝖶² + d𝖶/dr_* − β²; 𝖢_± = ±∂_{r*} + 𝖶_ℓ (𝖢_+: RW → Zerilli).
- Modes: ψ = e^{−iωt} R(r); R^in ∼ e^{−iωr_*} at the horizon, ∼ A^in e^{−iωr_*} + A^out e^{iωr_*} at infinity; R^up ∼ e^{iωr_*} at infinity; ℛ = |A^out/A^in|², 𝒯 = 1/|A^in|²; Wronskian Wr[R₁, R₂] = R₁ R₂′ − R₂ R₁′ (derivatives in r_*).
- Weyl scalars (tetrad (1.x) of Schwarzschild): 𝔇_± = ∂_t ± ∂_{r*}; δΨ₄ = −(1/8r) Σ N₂ {[𝔇_−² − (2f𝖡_ℓ/r)𝔇_−]Ψ_even − i[𝔇_−² − (2(r−3m)/r²)𝔇_−]Ψ_odd} ₋₂Y; at infinity h₊ − ih× = (1/2r) Σ √((ℓ+2)!/(ℓ−2)!) (Ψ_even − iΨ_odd) ₋₂Y, dE/dt = (1/64π) Σ (ℓ+2)!/(ℓ−2)! ⟨|Ψ̇_even|² + |Ψ̇_odd|²⟩.

## Still to be fixed
- Spin-weighted spheroidal harmonics: normalization and sign conventions (Chapter 6).

## Perturbation theory (Chapter 2)
- Expansion g(ε) = g + ε h + ½ ε² j; δT := dT/dε|₀, δ²T := d²T/dε²|₀; indices raised with the background metric; δ(g^{αβ}) = −h^{αβ}.
- Gauge: h′ = h + £_ξ g = h + ∇ξ + ∇ξ (generator ξ of Φ_ε = φ_ε⁻¹∘ψ_ε); j′ = j + 2£_ξ h + £_ξ£_ξ g + £_ζ g.
- Trace reversal h̄ = h − ½ h g (overbar on h is never complex conjugation); V_α := ∇^μ h̄_{μα}; Lorenz gauge V = 0.
- Lichnerowicz operator Δ_L h_{αβ} = −□h_{αβ} − 2R_{αμβν}h^{μν} + R_α^μ h_{μβ} + R_β^μ h_{μα}; δR_{αβ} = ½Δ_L h_{αβ} + ∇_(α V_β).
- R⁽²⁾[h] := coefficient of ε² in Ric[g + εh]; δ²Ric = δRic[j] + 2R⁽²⁾[h]; t_{αβ} := −(1/8π)(R⁽²⁾_{αβ} − ½ g_{αβ} g^{μν}R⁽²⁾_{μν}); T^GW = ⟨t⟩.
- Maxwell scalars φ₀ = F(ℓ,m), φ₁ = ½[F(ℓ,k) + F(m̄,m)], φ₂ = F(m̄,k); scalar-field mass parameter μ_s; reduced wavelength ƛ.
- Symplectic current w^α = (1/16π) P^{αβγδμν}(h₂_{βγ}∇_δ h₁_{μν} − h₁_{βγ}∇_δ h₂_{μν}), P = half of Vol. 1's P; W_Σ = −∫ w·n dV; canonical energy W_Σ[h, £_ξ h].
- Plane wave along z in TT gauge: h_xx = −h_yy = h₊(t−z), h_xy = h×(t−z); tetrad ℓ = (∂t+∂z)/√2, k = (∂t−∂z)/√2, m = (∂x+i∂y)/√2; δΨ₄ = −(ḧ₊ − iḧ×).

## Appendix B (ode) — linear ODEs
- General equation w'' + p w' + q w = 0; Wronskian Wr[w₁, w₂] = w₁ w₂' − w₂ w₁'.
- Schrödinger form R'' + (ω² − V) R = 0, x = r_*; Jost solutions: R^in_ω ~ e^{−iωx} (x → −∞), R^up_ω ~ e^{+iωx} (x → +∞), defined for Im ω ≥ 0, ω ≠ 0 (time dependence e^{−iωt}); φ = e^{iωx} R^in; kernel K_ω(s) = (e^{2iωs} − 1)/(2iω); ν(x) = ∫_{−∞}^x |V|; ‖V‖₁.
- A^in = 1 − (1/2iω) ∫ Vφ dx, A^out = (1/2iω) ∫ e^{−2iωx} Vφ dx; Wr[R^in, R^up] = 2iω A^in.
- Schwarzschild: |V| ≤ C e^{r_*/2m}; κ = 1/(4m); R^in holomorphic for Im ω > −κ; R^in = e^{−iωr_*} e^{iω(r−2m)} Σ a_n(ω)(r−2m)^n (2m < r < 4m), poles possible only at ω = −iN/(4m).
- Regular singular point at z₀ = 0: p = Σ p_n z^{n−1}, q = Σ q_n z^{n−2}; indicial polynomial I(α) = α(α−1) + p₀α + q₀; exponents α₁, α₂ with Re α₁ ≥ Re α₂. At infinity: w ~ z^{−α}, I_∞(α) = α(α−1) + (2 − p₀^∞)α + q₀^∞. Irregular point of rank one at infinity: w ~ e^{λz} z^μ Σ a_n z^{−n}.
- Regge–Wheeler equation in r: exponents ±2imω at r = 2m, 1 ± s at r = 0; at infinity λ = ±iω, μ = ±2imω; R^up = e^{iωr_*} Σ a_n r^{−n}, 2iω(n+1) a_{n+1} = [n(n+1) − ℓ(ℓ+1)] a_n − 2m(n² − s²) a_{n−1}.
- Hypergeometric equation z(1−z)u'' + [c − (a+b+1)z]u' − ab u = 0; F(a,b;c;z) = ₂F₁; exponents (0, 1−c), (0, c−a−b), (a, b) at 0, 1, ∞.
- Three-term recurrence y_{n+1} + a_n y_n + b_n y_{n−1} = 0; continued fraction −b₁/(a₁ − b₂/(a₂ − …)) = f₁/f₀ for the minimal solution; Leaver form α_n y_{n+1} + β_n y_n + γ_n y_{n−1} = 0 with α₀y₁ + β₀y₀ = 0: β₀ − α₀γ₁/(β₁ − α₁γ₂/(β₂ − …)) = 0.
- Liouville–Green: R'' + Q R = 0; error-control function Φ(x) = ∫_a^x |Q|^{−1/4} |(|Q|^{−1/4})''| dx'; turning point denoted x_t.

## Chapter 4 (qnm) — quasinormal modes
- x := r_*; wave equation −ψ_tt + ψ_xx − Vψ = 0 with V > 0; initial data ψ₀, ψ₁ supported in [−X, X]; energy E[ψ].
- Laplace transform ψ̂(ω, x) = ∫₀^∞ e^{iωt} ψ dt (Im ω > 0); ψ̂'' + (ω² − V)ψ̂ = 𝒮_ω := iωψ₀ − ψ₁; inversion along Im ω = c > 0 with e^{−iωt}/(2π).
- Wronskian 𝒲(ω) (`\mathscr{W}`) := Wr[R^in, R^up] = 2iω A^in; Green function G_ω(x, x') = R^in(x_<) R^up(x_>)/𝒲(ω); cut plane 𝒟 = ℂ ∖ {−iσ, σ ≥ 0}.
- Quasinormal frequencies: zeros of 𝒲 in 𝒟; ω_{sℓn}, overtone number n ≥ 0 ordered by increasing damping, Re ω > 0 listed (the others by ω ↦ −ω̄).
- Pöschl–Teller: V₀/cosh²(αx), ξ = (1 + e^{−2αx})^{−1}, ν = (V₀/α² − 1/4)^{1/2}; ω_n^± = ±(V₀ − α²/4)^{1/2} − iα(n + 1/2).
- Leaver: ρ := −2imω, u := (r − 2m)/r, series index k; R^in = (2me)^ρ (r−2m)^ρ r^{−2ρ} e^{−ρ(r−2m)/(2m)} Σ a_k u^k; α_k = (k+1)(k+2ρ+1), β_k = −[2k² + (8ρ+2)k + 8ρ² + 4ρ + ℓ(ℓ+1) + 1 − s²], γ_k = (k+2ρ)² − s².
- WKB: x₀ position of the maximum, V₀, V₀''; ω_n² ≃ V₀ − i(n + 1/2)(−2V₀'')^{1/2}; eikonal: L := ℓ + 1/2, h(r) := f/r², Ω_c = λ_c = 1/(3√3 m); angular momentum of a null geodesic denoted 𝓛 (`\mathscr{L}`), impact parameter b.
- Cut: R^{up±}_σ := limits of R^up_ω at ω = −iσ from Re ω > 0 (+) and Re ω < 0 (−); 𝒲_±(σ); G⁺_σ − G⁻_σ = 2i K(σ) R^in_{−iσ}(x) R^in_{−iσ}(x'), K(σ) := Wr[R^{up+}, R^{up−}]/(2i |𝒲_+|²) real; ψ_cut = (1/π) ∫₀^∞ e^{−σt} K(σ) R^in_{−iσ}(x) [∫ R^in_{−iσ}(σψ₀ − ψ₁) dx'] dσ; K ≃ k_{sℓ} σ^{2ℓ+2}, k_{sℓ} = (−1)^ℓ 4πm (2m)^{2ℓ+2}/([(2ℓ+1)!!]² c_{sℓ}²), R^in_0 ~ c_{sℓ} (r/2m)^{ℓ+1}.
- Excitation: R^in_{ω_n} = A^out_n R^up_{ω_n}; B_n := A^out_n / (2ω_n dA^in/dω); ψ_QNM = −Σ_n B_n e^{−iω_n t} R^up_{ω_n}(x) ∫ R^up_{ω_n} 𝒮_{ω_n} dx'.
- Hyperboloidal time τ := t − H(x), height function H with |H'| < 1, H ~ ∓x at x → ∓∞; operator 𝓛 (`\mathcal{L}`).

## Chapter 5 (stb) — stability of Schwarzschild
- x := r_*; subscripts ψ_t, ψ_x for partial derivatives; integrals without bounds over ℝ; real-valued data with support in [−X, X].
- E[ψ] = ½∫(ψ_t² + ψ_x² + Vψ²)dx (e:stb:energy); static solutions R^in_0 (→ 1 at the horizon), R^dec_0, Wr[R^in_0, R^dec_0] = −1; χ := solution of χ'' − Vχ = ψ_1 (e:stb:def_chi); ζ := χ + ∫_0^t ψ dt'; 𝒩² := ∫ψ_0² − ∫χψ_1 (e:stb:L2_bound).
- u := t − x, v := t + x; Λ := ∂ψ/∂r|_v = (ψ_x − ψ_t)/f (e:stb:def_Lambda); Λ_k := ∂^kψ/∂r^k|_v; Λ_init initial value.
- Multipliers: g := 1 − 3m/r (e:stb:def_g), cutoff η; weight w := −gV'/2 − g'''/4 (e:stb:weight), prime = d/dx there; B(t) (e:stb:Morawetz_exact); L := ℓ(ℓ+1) inside proofs.
- Appendix C (grf) no longer exists; appendices are A (swh), B (ode), then alg, sam2, num.
- (stage 2) σ := (r−3m)/(3r²), ŵ (e:stb:w_hat) for s = ℓ = 0; Zerilli: φ := 𝖢₋ψ, F := 𝖢₊φ, y_p (e:stb:Zerilli_rep); Kruskal-type null coordinates û := −e^{−κu}, v̂ := e^{κv} (e:stb:Kruskal), V̂ (e:stb:wave_Kruskal), ψ̂; properties (R1)–(R3); near horizon: r₁, x₁, q (e:stb:def_q), Λ_b; far region: p = 3/2, r₂ = 20m, x₂, C_u (outgoing half-lines), P, Q, K (e:stb:rp_id), 𝒬, 𝒟.
- Field: ‖A‖² := ∫∫|A|² dΩ dx, 𝓔[Φ] (e:stb:energy_field), Φ̃ := Φ − Δ_{S²}Φ, a_ℓ := 1 + ℓ(ℓ+1); harmonics written Y^{ℓ𝗆} as in Chap. 3.
- Black string: ĝ = g + dz², ĥ = cos(kz)[A dt² + B dr² + K r² dΩ²], b := fB, coefficients 𝗉, 𝗊 (e:stb:GL_pq), K_reg, k_c, λ_c.
- (stage 3, Sec. Decay rates) r₁ := 3m, r₂ := 20m, κ₁ := m/r₁²; Σ_τ = H_τ ∪ M_τ ∪ C_τ (e:stb:Sigma_tau), 𝒟(τ₁,τ₂), 𝒟'; 𝔼_T (e:stb:def_ET), N(τ) := ∫Λ² dr on H_τ, 𝔼 := 𝔼_T + N, S(τ), F_p(τ) (e:stb:def_Fp), 𝔇 := 𝔼(0) + F_{3/2}(0); C = generic constant depending on (m, s, ℓ); lengths in units of m in the estimates.

## Chapter 6 (cst) — canonical energy, Schwarzschild–AdS
- "compactly supported near Σ": vanishes on a spacetime neighbourhood of Σ∖𝒦, 𝒦 compact in Σ.
- Real orthonormal basis of harmonics still written Y^{ℓ𝗆} (−ℓ ≤ 𝗆 ≤ ℓ); ∫X_A X^A dΩ = ℓ(ℓ+1).
- 𝒬^{(i)} := ∂_r h_t − ∂_t h_r − 2h_t/r (= λ_ℓ Ψ_odd/2r); 𝔴_even, 𝔠₁, 𝔠₂, 𝔟 (fraktur): functions of (t,r) in the symplectic current.
- W_Σ, 𝓔_Σ as in Chap. 2; 𝓔 = Σ (ℓ+2)!/[32π(ℓ−2)!] (E[Ψ_odd] + E[Ψ_even]).
- Schwarzschild–AdS: F := 1 − 2m/r + r²/L² (L = AdS radius, only in Sec. s:cst:AdS), r₊, κ = (1 + 3r₊²/L²)/(2r₊), tortoise x := −∫_r^∞ dr'/F ∈ (−∞, 0), 𝗀(r), 𝖦₀(r), 𝗁(r) := F/r², b_c; conformally coupled scalar field μ² = −2/L²; Dirichlet condition ψ(t,0) = 0.
- Chapter numbering: plan chapters 6–20 are now 7–21.

## Chapter 7 (teu) — the Teukolsky equation
- Perturbations are written Q⁽¹⁾ in this chapter (= δQ of Chaps. 2–6), because δ is the NP derivative along m; 𝒪₀, 𝒪₄: decoupled operators of e:teu:Psi0, e:teu:Psi4.
- ρ² := r² + a²cos²θ (Vol. 1) vs spin coefficient ϱ (`\spr`); ζ := r − ia cosθ, ϱ = −1/ζ, ρ² = ζζ̄.
- Teukolsky operator 𝒯_s (e:teu:def_T), sign such that 𝒯₀ = −ρ²□; master fields ψ^[2] = Ψ₀⁽¹⁾, ψ^[−2] = ϱ⁻⁴Ψ₄⁽¹⁾, ψ^[0] = Φ (ψ^[1] = φ₀, ψ^[−1] = ϱ⁻²φ₂ stated).
- 𝒦 := (r²+a²)∂_t + a∂_φ, 𝒬 := ia sinθ ∂_t + (i/sinθ)∂_φ; 𝒟_n^± := ∂_r ± 𝒦/Δ + nΔ'/Δ, ℒ_n^± := ∂_θ ± 𝒬 + n cotθ (Δ' = 2(r−m)); D = 𝒟₀⁺, △ = −(Δ/2ρ²)𝒟₀⁻, δ = ℒ₀⁺/(√2 ζ̄), δ̄ = ℒ₀⁻/(√2 ζ).
- Modes e^{−iωt}e^{i𝗆φ}R(r)S(θ); K := (r²+a²)ω − a𝗆; separation constant λ (Teukolsky's), A := λ + 2a𝗆ω − a²ω² (= (ℓ−s)(ℓ+s+1) at aω = 0); radial and angular operators ℛ_s, 𝒮_s (e:teu:radial_op, e:teu:angular_op). From Sec. 7.4 on, λ is the separation constant, not the spin coefficient.
- Angular equation: x := cos θ, c := aω (not the speed of light), k_± := |𝗆 ± s|/2, ℓ_min := max(|𝗆|,|s|) = k₊ + k₋; eigenvalue A = _sA_ℓ𝗆(c); Leaver: S = e^{cx}(1+x)^{k₋}(1−x)^{k₊}u, z := 1+x, C₀ (e:teu:Leaver_C0), α_n, β_n, γ_n (e:teu:Leaver_coef). Spheroidal harmonics _sS^c_ℓ𝗆(θ), real, ∫S² sinθ dθ = 1, _sS⁰_ℓ𝗆 e^{i𝗆φ} = √(2π) _sY_ℓ𝗆.
- Radial equation: 0 ≤ a < m; r_* (dr_*/dr = (r²+a²)/Δ), r_♯ (dr_♯/dr = 1/Δ), v = t + r_*, φ̃ = φ + a r_♯; k := ω − 𝗆Ω_H (not the tetrad vector **k**), K₊ := K(r₊), q := K₊/(r₊−r₋) = k/(2κ); R^{H,in} ~ Δ^{-s}e^{−ikr_*}, R^{H,out} ~ e^{ikr_*}; R^{∞,out} ~ e^{iωr_*}/r^{2s+1}, R^{∞,in} ~ e^{−iωr_*}/r; R^in (amplitudes B^inc, B^ref), R^up (C^up, C^ref); Hartle–Hawking tetrad ℓ^HH = Δℓ/(2(r²+a²)), k^HH = 2(r²+a²)k/Δ; Y := Δ^{s/2}(r²+a²)^{1/2}R, G, V (e:teu:Schrodinger; sign: Y'' + VY = 0, V → ω² at infinity).
- Teukolsky–Starobinsky (Sec. 7.7): on modes, 𝒟_n^± = d/dr ∓ iK/Δ + nΔ'/Δ and ℒ_n^± = d/dθ ± Q + n cot θ, Q := aω sin θ − 𝗆/sin θ; ƛ (`\lbar`, defined in teu.tex) := ₋₂λ = ₂λ + 4; P_{+2} := Δ²R_{+2}, P_{−2} := R_{−2}; abstract operators in sans-serif: 𝖯, 𝖪 (polynomials of degree ≤ 2, coefficients 𝗉_j, 𝗄_j), 𝖣 = d/dy + 𝖪/𝖯, 𝖮 = 𝖯²𝖣̃𝖯⁻¹𝖣 + 3𝖪', 𝖳 = 𝖯²𝖣⁴, tilde = 𝖪 → −𝖪, 𝗀'/𝗀 = 𝖪/𝖯, polynomial Π (e:teu:def_Pi), 𝖽 = 𝗄₁² − 4𝗄₀𝗄₂; radial dictionary 𝖯 = Δ, 𝖪 = −iK (eigenvalue +ƛ); angular dictionary 𝖯 = 1 − x², 𝖪 = c(1−x²) − 𝗆 (eigenvalue −ƛ, functions 𝖯S_{±2}); Starobinsky constants 𝔇 > 0 (angular) and 𝔠 = 𝔇² + 144m²ω² (radial; Chandrasekhar's |𝒞|²); Γ := 4iq(1−iq)(1+4q²); retarded Kerr coordinates u = t − r_*, φ̂ = φ − a r_♯.
- Sasaki–Nakamura (Sec. 7.8, s = −2 only): radial equation written Δ²(R'/Δ)' = 𝒱R; χ := r²Δ𝒟₀⁺𝒟₀⁺(R/r²) = αR + (β/Δ)R' (α, β, χ, η as in Sasaki–Nakamura: not the spin coefficients nor the Killing vectors); 𝔭 := α + β'/Δ, 𝔞 := α' + β𝒱/Δ², η := α𝔭 − β𝔞/Δ = Σ c_j r^{−j} (c₀…c₄, e:teu:SN_c); X := (r²+a²)^{1/2}χ/Δ; equation X'' − FX' − UX = 0 (primes: d/dr_*), F = η^{-1}dη/dr_*, U (e:teu:SN_F_U), U₁; ϖ := ωr_* − a𝗆r_♯; amplitudes of X^in: A^trans = d (with R^in ~ Δ²e^{−ikr_*}), A^inc, A^ref.
- Sec. 7.9 (fluxes): index s on solutions and amplitudes (R_s^in, B_s^inc, …), λ_{-s} = λ_s + 2s; hatted horizon solutions R̂_s^{H,in} ~ Δ^{-s}e^{-ikr_*}, R̂_s^{H,out} ~ e^{ikr_*}; e₀ (unimodular); W_s[R₁,R₂] := Δ^{s+1}(R₁R₂' − R₂R₁'); 𝒥_s R := Δ^{-s}R̄ (spin −s → spin s); 𝒲_s[R,R̃] sesquilinear form; w_∞ = 2iω, w_H = 4imr₊(k − isκ); 𝒩 := (r₊−r₋)⁴Γ; 𝖱 (sans-serif) reflection coefficient, Z_{sℓ𝗆} amplification factor; scalar currents P^α = −T^α_μξ^μ, M^α = T^α_μη^μ, fluxes 𝓕_E, 𝓕_L (outward, per unit t), P_inc, P_ref, P_H; gravitational amplitudes 𝒜^out (Ψ₄ ≃ 𝒜^out e^{-iω(t−r_*)}e^{i𝗆φ}S₋₂/r), 𝒜^in (Ψ₀), P_out, P_in, P_H. Spheroidal harmonics normalized by ∫S² sinθ dθ = 1 (Teukolsky–Press convention), hence P_in = |B₂^inc|²/(32ω²).
- Sec. 7.10 (Carter operator): 𝒯_s^{(r)} := 𝒦²/Δ − sΔ'𝒦/Δ + 4sr∂_t − Δ^{-s}∂_r(Δ^{s+1}∂_r), 𝒯_s^{(θ)} := 𝒬² − 2s cot θ 𝒬 + 4isa cos θ ∂_t − (sin θ)⁻¹∂_θ(sin θ ∂_θ) + s²cot²θ − s (𝒦, 𝒬 of e:teu:def_KQ); on modes 𝒯^{(r)} → −S(ℛ_sR + λR), 𝒯^{(θ)} → −R(𝒮_sS − λS); Carter operator 𝔎_s (fraktur K) := ρ⁻²(a²cos²θ 𝒯^{(r)} − r²𝒯^{(θ)}), 𝔎_sψ = −λψ on modes, 𝔎₀ = ∇_μK^{μν}∇_ν; 𝒬̃ := −i𝒬 (real vector field); abstract lemma: 𝖠, 𝖡, f₁, f₂, 𝖧, 𝖬; Vol. 1's 𝒦 (script K) = K^{μν}p_μp_ν ↔ λ and Carter constant Q ↔ A − 𝗆² (Q here ≠ function Q of e:teu:def_Q); eikonal parameter ν.
- Sec. 7.11 (stationary solutions, threshold): at ω = 0, q = −a𝗆/(r₊−r₋), z := (r₊−r)/(r₊−r₋) (< 0 outside), "static" = ω = 0 (even if 𝗆 ≠ 0); R^reg (static regular solution, e:teu:static_regular / static_regular_0), 𝔫 (growth constant); x := r−r₊ in proofs; L := Δ d²/dr² + (s+1)Δ' d/dr − λ; "smooth function of spin weight s on J×S²"; ς_ℓ𝗆; threshold ω = 𝗆Ω_H: R_s^th := (r−r₊)^{max(−s,0)}h_s, h_s(r₊) = 1 (normalization different from R^in), amplitudes B_s^inc, B_s^ref of R_s^th, w₂ (second Frobenius solution, log coefficient C), 𝔪 (fraktur m): (𝒟₀⁺)⁴R₋₂^th = 𝔪R₂^th.
- Chapter 8 (sup): notations of Chap. 7 kept (m, a, Δ, ρ², ξ, η, Ω_H, κ, k = ω − 𝗆Ω_H); χ := ξ + Ω_Hη; vector fields 𝓚 := (r²+a²)∂_v + a∂_φ̃, 𝒬̃ := a sin θ ∂_v + (sin θ)⁻¹∂_φ̃ (advanced Kerr coordinates); test matter T; currents P^α := −T^α_μξ^μ, M^α := T^α_μη^μ; horizon fluxes 𝓕_E^𝓗, 𝓕_L^𝓗 (into the hole, per unit v); cross-sections 𝒮_v; helical Killing vector 𝗆ξ + ωη; wave-action flux 𝓘 := 𝓕_E^𝓗/ω; scalar mass μ_s; one-dimensional model: Y'' + W(x)Y = 0, amplitudes 𝖠^inc, 𝖠^ref (sans-serif, to distinguish from the Sasaki–Nakamura A's); step model: μ(x), μ₀; electromagnetic units with μ₀ as in Chap. 2.
- Sec. 8.3 (scalar scattering): Z_ℓ𝗆 = Z_{0ℓ𝗆} := |B^ref/B^inc|² − 1 (index s = 0 omitted on the amplitudes); greybody factor −Z; wave packets: spectral amplitude 𝔞(ω) (fraktur a; not the 𝔞 of Sec. 7.8), R^in_ω, S_ω, f_ω; E_H, E_in, E_out, weight w(ω); F₁, F₂, g₁, g₂ in the Parseval-type lemma; Φ_inc, Φ_ref.
- Sec. 8.4 (low frequency): ε := ω(r₊−r₋), x := (r−r₊)/(r₊−r₋) = −z, 𝒦(x) := K/(r₊−r₋) = q + εx(x+σ), σ := 2r₊/(r₊−r₋); near region r−r₊ ≪ 1/ω, far region r ≫ m; R^near, 𝔫 (as in Sec. 7.11 but for arbitrary q), R^far, 𝓘(r), w(τ), 𝔟, c_in, c_out, matching constants α, β, R̃, 𝒢(y); phase ϑ; β_{sℓ} := [(ℓ−s)!(ℓ+s)!/((2ℓ)!(2ℓ+1)!!)]²; q₀ := −a𝗆/(r₊−r₋); "≃" approximate (formal), "∼" asymptotic equivalence; Γ_ℓ absorption probability, σ_abs cross-section; 𝒜 horizon area.
- Sec. 8.5 (numerical values): Z_{sℓ𝗆} for s = 0, 1, 2 computed from |B_s^inc| (e:sup:Z_all_spins); electromagnetic case: 𝔅² := (₋₁λ)² + 4a𝗆ω − 4a²ω² (fraktur B; analogue of 𝔠), 𝖱₁ reflection coefficient for s = ±1 (𝖱 of Chap. 7 = 𝖱₂), Z_{1ℓ𝗆} := 𝖱₁ − 1; extremal case: δ² := 𝗆² − λ − (s+½)².
- Sec. 8.6 (mode stability): complex ω with Im ω > 0; angular constant A ∈ ℂ, λ = A + a²ω² − 2a𝗆ω; 𝔡 := r₊ − r₋ (fraktur d); K_± := K(r_±) = 2mr_±ω − a𝗆; ξ := −iK₊/𝔡 = −iq, η := iK₋/𝔡 (scalars, not the Killing vectors); y := r − r₋; g := (r−r₋)^η (r−r₊)^ξ e^{−iωr} R (= const × e^{−i(ωr_* − a𝗆r_♯)}R, radial function in retarded Kerr coordinates); polynomials P₂, P₁, P₀ (P₁^{(s)}, P₀^{(s)} for spin s); kernel 𝗄(u,y) := e^{𝖠uy}, 𝖠 := 2iω/𝔡; g̃(u) := ∫_𝔡^∞ 𝗄 g dy; operator 𝖬_u (𝖬_u^{(s)}); u =: x − r₋ (x: radial variable of the transformed equation); h := e^{−iωx}(x−r₊)^{−2imω}(x−r₋)^{−s} g̃; transformed equation (Δ(x)h')' + 𝒰_s h = 0, 𝒰 := ω²𝔴 − 4a𝗆ω(x−r₋)/𝔡 − λ, 𝔴 := (x−r₋)[(x+r₋)²/(x−r₊) + 8mr₋/𝔡], 𝒰_s := 𝒰 − s − s²(x−r₊)/(x−r₋); 𝒢(ζ) Fourier–Laplace transform of g; J₀, J₁, J₂ angular integrals; local letters E, L, F, Λ, Q_j, β.
- Sec. 8.7 (confinement and instability): scalar field of mass parameter μ_s ≥ 0; radial equation (ΔR')' + (K²/Δ − λ − μ_s²r²)R = 0, angular equation with a²(ω² − μ_s²) in place of a²ω²; ϰ (`\varkappa`) := (μ_s² − ω²)^{1/2}, Re ϰ > 0 (not the surface gravity κ), ν := m(2ω² − μ_s²)/ϰ; R^{∞,dec} ~ e^{−ϰr}r^{−1+ν}, R^{∞,gr} ~ e^{ϰr}r^{−1−ν}; 𝗊 (sans-serif) coefficient of R in the equation divided by Δ; *confined mode* (type (a): decay at infinity; type (b): mirror at r₀, Dirichlet or Neumann), *quasi-bound state* (type (a), μ_s > 0), r_max ∈ {+∞, r₀}; ω = ω_R + iω_I; c_H: R = c_H R^{H,in}; ⟨f⟩ angular mean value with weight |S|²; Ξ(r) := (r²+a²)² − a²Δ; 𝔢(r) := ω_R[(r²+a²)²/Δ − a²⟨sin²θ⟩] − 2ma𝗆r/Δ (density of wave action per unit r, up to a factor); ψ complex mode, j^α := Im(ψ̄∇^αψ); r₀* := r_*(r₀); threshold: ω_th := 𝗆Ω_H, R_th, 𝔢_th, 𝒥, critical radii r_c^{(j)}; dot = ∂/∂ω, U := K²/Δ − λ (in the proof of p:sup:crossing); 𝗌 := (1 − a²/m²)^{1/2}, Ω := ω_R/𝗆 (spin-down formula); hydrogenic levels: principal quantum number n ≥ ℓ+1, r_B := 1/(nϰ) ≃ 1/(mμ_s²) ("Bohr radius"; a_B, m_e only in the hydrogen-atom analogy), ϱ := 2r/(nr_B), R_{nℓ}, N_{nℓ}, C_{nℓ} := 2^{2ℓ+1}(n+ℓ)!/(n^{2ℓ+4}(n−ℓ−1)!) [ℓ!/((2ℓ)!(2ℓ+1)!)]²; 𝔡 := r₊ − r₋ and 𝔫 as in Secs. 8.4/8.6.
- Sec. 8.8 (ergoregion instability): reflecting surface at r = r_i > r₊ (Dirichlet or Neumann), r_i* := r_*(r_i); Ω_Z(r) := 2mar/Ξ(r) (equatorial ZAMO angular velocity); stationary solution R_stat(x) (x = (r−r₊)/(r₊−r₋), q₀ := −a𝗆/(r₊−r₋)), zeros r_s^{(j)} (decreasing sequence → r₊); zero-frequency mode; φ := arg(−C^ref/C^up) (time delay φ'); α absorption coefficient of the surface; (𝖺, 𝖻, 𝖼) parameters of a hypergeometric equation; E conserved energy of the field.
- Sec. 8.9 (from mode stability to stability): Σ_t hypersurfaces t = const of the Boyer–Lindquist coordinates; 𝒲 := (r²+a²)²/Δ − a²sin²θ = ρ²/N² (calligraphic W; N lapse of the ZAMOs); 𝔈 (fraktur E) energy density on Σ_t with respect to dr dθ dφ, E[Φ] its integral (E alone: conserved energy of a geodesic); F: the field as a function of the advanced Kerr coordinates; ω_Z: ZAMO angular velocity of Vol. 1 (Ω_Z of Sec. 8.8 is its equatorial value); geodesics: E, L, 𝒦 (Carter constant, `\mathscr{K}`), 𝓡(r) := 𝒫² − Δ𝒦 Carter's radial polynomial (R in Vol. 1; calligraphic here because R denotes radial functions), 𝒫(r) := (r²+a²)E − aL, r_𝒫 its zero, 𝔤 := 𝒫²/Δ, 𝔥 := 2𝒫'Δ − 𝒫Δ', 𝔠(r) := r³ − 3mr² + a²r + ma², 𝔠̃ := 𝔠 + 2mr₊(r−m), zeros r₁ < r₂ of 𝓡, r₀ radius of a spherical photon orbit; correspondence (E, L) = ±(ω, 𝗆); (m₀, a₀), (m_f, a_f) initial and final Kerr parameters; "Kerr stability conjecture"; GCM = general covariant modulated.
- Sec. 8.10 (extremal Kerr): a = m, r₊ = r₋ = m, Δ = (r−m)², Ω_H = 1/(2m), κ = 0; r_* = r + 2m ln((r−m)/m) − 2m²/(r−m), a r_♯ = −m/(r−m); x := r − m, ζ := 1/x; phase ϑ := −(ωr_* − a𝗆r_♯) (dϑ/dζ = K; not the ϑ of Sec. 8.4); f := e^{i(ωr_*−a𝗆r_♯)}R (radial function in Kerr coordinates), f^in, coefficients c_n, ratios ϱ_n; W := |K|^{1/2}R, Ṽ (Liouville form); h := ½ + iδ or ½ + (−δ²)^{1/2} (exponent of Casals et al.). Transverse derivatives: Y := ∂_r of the advanced Kerr coordinates (= −k), Φ⁽ⁿ⁾ := YⁿΦ; 𝒮_n source of the transport equation on the horizon; A_n(v) := ∫Φ⁽ⁿ⁾|_ℋ sin θ dθ, B_n(v) := ∫Φ⁽ⁿ⁾|_ℋ sin³θ dθ (dimension [Φ]/mⁿ; numerical values quoted as mⁿA_n with the amplitude of the data as unit); Aretakis charge 𝖧₀[Φ] := 4mA₁ + 2A₀ + mB₀' (sans-serif H); h := 𝖧₀/(4m) inside the proof of p:sup:Aretakis only; t̃ := v − r (Kerr time of Vol. 1); numerical grid variable s, parameters ε, L; data: Gaussian of centre r_c and width w; Φ̄ := ½∫Φ sin θ dθ; similarity variable ς (`\varsigma`) := (r−m)v/m², profile F(ς). In the proof of p:sup:Aretakis and in the numerical comparison, 𝗁₀ := 𝖧₀/(4m) (sans-serif; the italic h is reserved for the exponent h = ½ + iδ or ½ + (−δ²)^{1/2} of Sec. 8.10.4). Horizon area: 𝒜 (calligraphic), A being the angular eigenvalue and A_n the sphere means.

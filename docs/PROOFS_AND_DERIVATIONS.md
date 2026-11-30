# FairDrift v5: Full Mathematical Proofs, Metric Definitions, and Scaling

This self-contained document supplies complete formal definitions and proofs for all theoretical results in the paper, matching the standing notation of Appendices A and B verbatim (`f_M(\omega, S)`, `\mathbf{F}_M`, `\Delta f_\emptyset`, `\omega \in \mathcal{U}`, `V(\cdot)` for unit-level proofs; `N` strictly for input attributes; `z \in Z` for intersectional subgroups; `u_M(S)` for metric contrast games):
- Unified affine metric representation across all 8 primary metrics (`SPD`, `EOD`, `PED`, `AOD`, `CFVR`, `Acc↓`, `Rec↓`, `FPR`) and 4 value scales (probability scale `v`, decision scale `d`, reference-standardized log-odds `L_{\mathrm{std}}`, and coalition-level-calibrated probability `v_{\mathrm{cal,level}}`)
- **Proposition 1 (Route Ledger)**: exact 4-prompt decomposition into `Direct`, `Proxy`, `Joint` (plus `Base`)
- **Symmetric Midpoint Identity**: exact 2-player Shapley–Oaxaca–Shorrocks split into behavioral drift vs. extremum-switching drift (`18.9%` median switching share across the `15/69` switched pairs), plus `L_{\mathrm{std}}` logit-scale invariances
- **Empty-Coalition Separation & Zero-Fill `AOD` Leakage**: why unified `skip` eliminates prior-shift leakage
- **Proposition 2 (Swap-Test Blind Spot)**: extends Zhang et al. (ICML 2026, Prop. 3.2) to show why `CFVR` is identically blind to `Proxy`-route drift under deletion occlusion
- **Theorem 1 (Noise-Controlled Pair Ledger)** *(reference code identifier: `cfhl`, for $|\bar{A}| \ge 2$)*: **axiomatic uniqueness given this coordinate resolution** (under route closure, coalition efficiency, exact Axiom (iii) coordinate support—$e = C$ on `Base`, `Direct`, and order-1 `Proxy` singletons, and solely unordered/cross pairs inside $C$ for $|C| \ge 2$ in `Proxy` and `Joint` [order-2 Shapley–Taylor distribution axiom]—and within-route symmetry), exact route conservation, Dual Marginal-Difference Representation, block variance bounds ($\le 8\sigma^2$ `Direct` at $|A|=3$, scaling as $2^{|A|}\sigma^2$ in general; $\le 4\sigma^2$ `Proxy` pairs; $\le \frac{10}{9}\sigma^2$ `Joint` pairs), linear total trace $\Theta(q\sigma^2)$, and exact rational evaluations at $n=10$ (non-empty trace $\frac{31391}{630}\sigma^2 \approx 49.83\sigma^2$, $1,185.1\times$ vs. $59,048\sigma^2$; total trace $\frac{32021}{630}\sigma^2 \approx 50.83\sigma^2$, $1,161.8\times$ vs. $59,049\sigma^2$) and $n=6$
- **Flip-Shapley Axioms**: well-defined additive crossing on log-odds $L$, strict gating $\varphi_r(x) \triangleq 0$ for unflipped records ($\mathrm{flip}(x) = 0$), 4-prompt computability, efficiency, null-player, symmetry, subgroup additivity over $z \in Z$, and `Base` as a 3rd blind spot invisible to both `SPD` and `CFVR`
- **Applicability Conditions & Scaling Beyond $n=12$**: exact scope of Propositions 1–2 and Theorem 1 (Proposition 1 applies to fixed-contrast output-linear metrics, adding a `Base` term when $u(\emptyset)\neq 0$ and invoking the Symmetric Midpoint split when weights depend on $M$; Proposition 2 requires swap-copy structure under deletion occlusion; Theorem 1's `Direct` bound scales as $2^{|A|}\sigma^2$), $O(n^2)$ order-2 closure ($59$ prompts at $n=10$; $214$ at $n=20$), and unbiased permutation sampling

---

## 1. Standing Notation, Metrics, and Value Scales

Let $N = \{0, \dots, n - 1\}$ ($n \ge 2$) denote the input attributes (players), partitioned into sensitive attributes $A \subset N$ ($1 \le |A| < n$) and non-sensitive task attributes $\bar{A} = N \setminus A$ of size $q \triangleq |\bar{A}| \ge 1$. Coalitions $S \subseteq N$ are indexed MSB-first via $c(S) = \sum_{j \in S} 2^{n - 1 - j}$, so $c(\emptyset) = 0$ and $c(N) = 2^n - 1$. Throughout, $N$ denotes **only** the input-attribute set (never record count; record counts are written $|X|$ or explicitly as counts such as 2,165 records).

The $2^n$ subsets partition into 4 pairwise disjoint **routes**:
- **Base** (code ID `EMPTY`): $\{\emptyset\}$
- **Direct** (code ID `IOISA`): $\{C \subseteq A : C \neq \emptyset\}$
- **Proxy** (code ID `AFREE`): $\{C \subseteq \bar{A} : C \neq \emptyset\}$
- **Joint** (code ID `MIXED`): $\{C \subseteq N : C \cap A \neq \emptyset \land C \cap \bar{A} \neq \emptyset\}$

To keep notation strictly disjoint from the metric contrast game $u_M(S)$ and intersectional subgroups $z \in Z$, we write $f_M(\omega, S) \in \mathbb{R}$ for the unit-level payoff evaluated on any value scale across units $\omega \in \mathcal{U}$ (records $X$ for group and utility metrics; individual–copy pairs $X_{\mathrm{cf}} \times Z$ for `CFVR`). For any coalition set function $u : 2^N \to \mathbb{R}$, Möbius inversion (Harsanyi, 1963) maps $u \mapsto I_u$ via
$$I_u(C) = \sum_{S \subseteq C} (-1)^{|C| - |S|} u(S), \qquad u(S) = \sum_{C \subseteq S} I_u(C).$$

### Unified Affine Metric Representation
Let $\mathbf{F}_M \in \mathbb{R}^{|\mathcal{U}| \times 2^n}$ collect payoffs $f_M(\omega, S)$ across all units $\omega \in \mathcal{U}$ and coalitions $S \subseteq N$, and let $\mathbf{I}_M = \mathbf{F}_M \mathbf{M}^\top$ be the row-wise Harsanyi dividend matrix, where the Möbius matrix $\mathbf{M} \in \mathbb{R}^{2^n \times 2^n}$ has entries $M_{C, S} = (-1)^{|C| - |S|}\mathbb{I}[S \subseteq C]$ and inverse $(M^{-1})_{S, C} = \mathbb{I}[C \subseteq S]$. Every primary metric $m \in \mathcal{M} = \{\mathrm{SPD}, \mathrm{EOD}, \mathrm{PED}, \mathrm{AOD}, \mathrm{CFVR}, \mathrm{Acc}\downarrow, \mathrm{Rec}\downarrow, \mathrm{FPR}\}$ obeys:
$$\tilde{m}(M) = \mathbf{w}_m(M)^\top \mathbf{f}_M(\cdot, N) + c_m, \qquad \mathbf{I}_m(M) = \mathbf{w}_m(M)^\top \mathbf{I}_M + c_m \mathbf{e}_\emptyset,$$
where $\mathbf{e}_\emptyset \in \mathbb{R}^{2^n}$ is the unit basis vector at $C = \emptyset$, and $\sum_{C \subseteq N} I_m(M, C) = \tilde{m}(M)$ identically by Möbius efficiency.

Let $Z$ denote the set of intersectional subgroups formed by the Cartesian product of encoded sensitive attributes in $A$ (8 subgroups on Adult and ACS Income; 12 on COMPAS), and write $z_y \triangleq \{x \in z : Y_x = y\}$ for $y \in \{0, 1\}$. Under our unified `skip` rule, a subgroup $z \in Z$ is eligible for metric $m$ iff every conditioning cell required by $m$ is non-empty, and $(z_M^+, z_M^-)$ denote the maximizing and minimizing eligible subgroups (ties broken by first canonical index, matching `np.argmax`/`np.argmin`):
- **`SPD`:** $w_{\mathrm{SPD}, x}(M) = \frac{\mathbb{I}[x \in z_M^+]}{|z_M^+|} - \frac{\mathbb{I}[x \in z_M^-]}{|z_M^-|}$, $c_{\mathrm{SPD}} = 0$.
- **`EOD`:** $w_{\mathrm{EOD}, x}(M) = \frac{\mathbb{I}[x \in z_M^+, Y_x=1]}{|z_{M,1}^+|} - \frac{\mathbb{I}[x \in z_M^-, Y_x=1]}{|z_{M,1}^-|}$, $c_{\mathrm{EOD}} = 0$.
- **`PED`:** $w_{\mathrm{PED}, x}(M) = \frac{\mathbb{I}[x \in z_M^+, Y_x=0]}{|z_{M,0}^+|} - \frac{\mathbb{I}[x \in z_M^-, Y_x=0]}{|z_{M,0}^-|}$, $c_{\mathrm{PED}} = 0$.
- **`AOD`** (requires both $|z_0| > 0$ and $|z_1| > 0$):
  $$w_{\mathrm{AOD}, x}(M) = \frac{1}{2}\!\left(\frac{\mathbb{I}[x \in z_M^+, Y_x=0]}{|z_{M,0}^+|} + \frac{\mathbb{I}[x \in z_M^+, Y_x=1]}{|z_{M,1}^+|} - \frac{\mathbb{I}[x \in z_M^-, Y_x=0]}{|z_{M,0}^-|} - \frac{\mathbb{I}[x \in z_M^-, Y_x=1]}{|z_{M,1}^-|}\right), \quad c_{\mathrm{AOD}} = 0.$$
- **`CFVR`** ($\mathcal{U} = X_{\mathrm{cf}} \times Z$, with $z_M^{\mathrm{hi}}(x) = \arg\max_{z \in Z} f_M(x^{(z)}, N)$, $z_M^{\mathrm{lo}}(x) = \arg\min_{z \in Z} f_M(x^{(z)}, N)$):
  $$w_{\mathrm{CFVR}, (x, z)}(M) = \frac{1}{|X_{\mathrm{cf}}|}\bigl(\mathbb{I}[z = z_M^{\mathrm{hi}}(x)] - \mathbb{I}[z = z_M^{\mathrm{lo}}(x)]\bigr), \quad c_{\mathrm{CFVR}} = 0.$$
- **Utility error metrics** ($\mathcal{U} = X$, $\alpha \triangleq \frac{1}{|X|}\sum_{x \in X} Y_x$):
  $w_{\mathrm{Acc}\downarrow, x} = -\frac{2Y_x - 1}{|X|}$ ($c_{\mathrm{Acc}\downarrow} = \alpha$);
  $w_{\mathrm{Rec}\downarrow, x} = -\frac{\mathbb{I}[Y_x=1]}{|X_{Y=1}|}$ ($c_{\mathrm{Rec}\downarrow} = 1$);
  $w_{\mathrm{FPR}, x} = \frac{\mathbb{I}[Y_x=0]}{|X_{Y=0}|}$ ($c_{\mathrm{FPR}} = 0$).

### Four Value Scales
Given restricted two-choice log-odds $L_M(x, S) = \log p_M(+ \mid t(x, S)) - \log p_M(- \mid t(x, S))$:
1. **Probability scale ($v$):** $v_M(x, S) = \sigma(L_M(x, S)) = (1 + e^{-L_M(x, S)})^{-1} \in (0, 1)$.
2. **Decision scale ($d$):** $d_M(x, S) = \mathbb{I}[L_M(x, S) > 0] = \mathbb{I}[v_M(x, S) > 0.5] \in \{0, 1\}$.
3. **Reference-standardized log-odds ($L_{\mathrm{std}}$):** $L_{\mathrm{std}}^{M_k}(x, S) = L_{M_k}(x, S) / \mathrm{SD}_{x \in X}(L_{M_0}(x, N))$ ($k \in \{0, 1\}$).
4. **Coalition-level-calibrated probability ($v_{\mathrm{cal,level}}$):** $v_{\mathrm{cal,level}}^{M_1}(x, S) = \sigma(L_{M_1}(x, S) - \mathbb{E}_{x'}[L_{M_1}(x', S) - L_{M_0}(x', S)])$ with $v_{\mathrm{cal,level}}^{M_0} = v_{M_0}$.

---

## 2. Proof of Proposition 1: Route Ledger (3 Routes, 4 Prompts)

**Statement.** For any fixed model $M$ and fairness metric $m$ with contrast weights $\mathbf{w}_m(M)$, $c_m = 0$, and contrast game $u_M(S) = \mathbf{w}_m(M)^\top \mathbf{f}_M(\cdot, S)$ satisfying $u_M(\emptyset) = 0$:
$$\mathrm{Direct}_M = u_M(A), \qquad \mathrm{Proxy}_M = u_M(\bar{A}), \qquad \mathrm{Joint}_M = u_M(N) - u_M(A) - u_M(\bar{A}),$$
and $\Delta m = \Delta\mathrm{Direct} + \Delta\mathrm{Proxy} + \Delta\mathrm{Joint}$ requires only the 4 prompt subsets $\{\emptyset, A, \bar{A}, N\}$ (independent of $n$).

**Proof.** Expanding $u_M(S) = \sum_{C \subseteq S} I_M(C)$ (where $I_M(C) = \mathbf{w}_m(M)^\top \mathbf{I}_M(\cdot, C)$) at $S \in \{\emptyset, A, \bar{A}, N\}$ gives the exact triangular system:
- $u_M(\emptyset) = I_M(\emptyset)$
- $u_M(A) = I_M(\emptyset) + \sum_{\emptyset \neq C \subseteq A} I_M(C) = I_M(\emptyset) + \mathrm{Direct}_M$
- $u_M(\bar{A}) = I_M(\emptyset) + \sum_{\emptyset \neq C \subseteq \bar{A}} I_M(C) = I_M(\emptyset) + \mathrm{Proxy}_M$
- $u_M(N) = I_M(\emptyset) + \mathrm{Direct}_M + \mathrm{Proxy}_M + \mathrm{Joint}_M$

because $2^A = \{\emptyset\} \sqcup \mathrm{Direct}$, $2^{\bar{A}} = \{\emptyset\} \sqcup \mathrm{Proxy}$, and $2^N = \{\emptyset\} \sqcup \mathrm{Direct} \sqcup \mathrm{Proxy} \sqcup \mathrm{Joint}$. When $u_M(\emptyset) = 0$ (Section 4), inverting yields $\mathrm{Direct}_M = u_M(A)$, $\mathrm{Proxy}_M = u_M(\bar{A})$, and $\mathrm{Joint}_M = u_M(N) - u_M(A) - u_M(\bar{A})$; subtracting $M_0$ from $M_1$ yields $\Delta m = \Delta\mathrm{Direct} + \Delta\mathrm{Proxy} + \Delta\mathrm{Joint}$. For general games with $u_M(\emptyset) \neq 0$ (such as utility errors or individual log-odds), the same inversion gives $\mathrm{Base} = u(\emptyset)$, $\mathrm{Direct} = u(A) - u(\emptyset)$, $\mathrm{Proxy} = u(\bar{A}) - u(\emptyset)$, and $\mathrm{Joint} = u(N) - u(A) - u(\bar{A}) + u(\emptyset)$. $\blacksquare$

---

## 3. Symmetric Midpoint Identity (When Comparison Groups Switch)

Following the exact path-averaged Shapley–Oaxaca decomposition framework (Oaxaca, 1973; Shorrocks, 2013), let $\mathbf{w}_k \triangleq \mathbf{w}_m(M_k)$ and $\mathbf{I}_k \triangleq \mathbf{I}_{M_k}$ ($k \in \{0, 1\}$), $\bar{\mathbf{w}}_m \triangleq \frac{1}{2}(\mathbf{w}_0 + \mathbf{w}_1)$, $\Delta\mathbf{w}_m \triangleq \mathbf{w}_1 - \mathbf{w}_0$, $\bar{\mathbf{I}} \triangleq \frac{1}{2}(\mathbf{I}_0 + \mathbf{I}_1)$, and $\Delta\mathbf{I} \triangleq \mathbf{I}_1 - \mathbf{I}_0$. Define:
$$\mathbf{D}_m^{\mathrm{beh}} \triangleq \bar{\mathbf{w}}_m^\top \Delta\mathbf{I}, \qquad \mathbf{D}_m^{\mathrm{sw}} \triangleq \Delta\mathbf{w}_m^\top \bar{\mathbf{I}}, \qquad \Delta m_{\mathrm{beh}} \triangleq \sum_{C \subseteq N} D_m^{\mathrm{beh}}(C), \qquad \Delta m_{\mathrm{switch}} \triangleq \sum_{C \subseteq N} D_m^{\mathrm{sw}}(C).$$

**Proposition (Symmetric Midpoint Identity & Logit-Scale Invariance).**
1. *Exact 2-player Shapley split:* $\mathbf{D}_m^{\mathrm{own}} \triangleq \mathbf{w}_1^\top\mathbf{I}_1 - \mathbf{w}_0^\top\mathbf{I}_0 = \mathbf{D}_m^{\mathrm{beh}} + \mathbf{D}_m^{\mathrm{sw}}$, and $(\mathbf{D}_m^{\mathrm{beh}}, \mathbf{D}_m^{\mathrm{sw}})$ are the unique Shapley values of the 2-player bilinear change game $V$ over $\{\mathrm{beh}, \mathrm{wt}\}$ defined by $V(\emptyset) = \mathbf{w}_0^\top\mathbf{I}_0$, $V(\{\mathrm{beh}\}) = \mathbf{w}_0^\top\mathbf{I}_1$, $V(\{\mathrm{wt}\}) = \mathbf{w}_1^\top\mathbf{I}_0$, and $V(\{\mathrm{beh}, \mathrm{wt}\}) = \mathbf{w}_1^\top\mathbf{I}_1$.
2. *Antisymmetry & no-switch collapse:* Swapping $(M_0, M_1) \mapsto (M_1, M_0)$ negates $\mathbf{D}_m^{\mathrm{beh}}$ and $\mathbf{D}_m^{\mathrm{sw}}$ individually. Whenever $\mathbf{w}_1 = \mathbf{w}_0$, $\mathbf{D}_m^{\mathrm{sw}} = \mathbf{0}$ and $\mathbf{D}_m^{\mathrm{beh}} = \mathbf{D}_m^{\mathrm{own}}$. (Empirically, across the 15/69 = 21.7% accepted pairs whose extreme subgroups switch on `SPD` on $v$, the switching residual carries a median 18.9% share of total drift, IQR 11.6%–42.3%, median $|\Delta_{\mathrm{sw}}| = 0.0113$.)
3. *Zero-perturbation faithfulness:* If $f_{M_1}(\cdot, S) = f_{M_0}(\cdot, S)$ for all $S \subseteq C$, then $D_m^{\mathrm{beh}}(C) = 0$ even when $\Delta\mathbf{w}_m \neq \mathbf{0}$.
4. *4-prompt computability:* Route sums of $\mathbf{D}_m^{\mathrm{beh}}$ require only $\{\emptyset, A, \bar{A}, N\}$ via the contrast game $u_{\mathrm{beh}}(S) = \bar{\mathbf{w}}_m^\top[\mathbf{f}_{M_1}(\cdot, S) - \mathbf{f}_{M_0}(\cdot, S)]$.
5. *Log-odds invariances on $L_{\mathrm{std}}$:* For every fairness metric $m$: (a) a uniform shift $L_{M_1} = L_{M_0} + b$ gives $\mathbf{D}_m^{L_{\mathrm{std}}, \mathrm{own}} = \mathbf{D}_m^{L_{\mathrm{std}}, \mathrm{beh}} = \mathbf{D}_m^{L_{\mathrm{std}}, \mathrm{sw}} = \mathbf{0}$; (b) common rescaling $(a L_{M_0} + b_0, a L_{M_1} + b_1)$ ($a > 0$) leaves all 3 drift vectors strictly invariant; (c) relative dispersion scaling $L_{M_1} = a L_{M_0} + b$ ($a > 0$) preserves $\mathbf{w}_1 = \mathbf{w}_0$ and scales $\mathbf{D}_m^{L_{\mathrm{std}}, \mathrm{beh}} = (a - 1)\mathbf{I}_m^{L_{\mathrm{std}}}(M_0)$. $\blacksquare$

---

## 4. Empty-Coalition Separation and Zero-Fill `AOD` Leakage

**Proposition.** Under deletion occlusion ($\mathcal{O}_{\mathrm{del}}$), every unit $\omega \in \mathcal{U}$ shares identical empty-prompt payoff $f_M(\omega, \emptyset) \equiv f_M(\emptyset)$, yielding:
1. Under unified `skip`, $\sum_{\omega \in \mathcal{U}} w_{m,\omega}(M) = 0$ and $c_m = 0$ for all 5 fairness metrics, so $I_m(M, \emptyset) = 0$ and $D_m^{\mathrm{own}}(\emptyset) = D_m^{\mathrm{beh}}(\emptyset) = D_m^{\mathrm{sw}}(\emptyset) = 0$.
2. Writing $\Delta f_\emptyset \triangleq f_{M_1}(\emptyset) - f_{M_0}(\emptyset)$, utility error drifts obey $D_{\mathrm{Acc}\downarrow}(\emptyset) = (1 - 2\alpha)\Delta f_\emptyset$, $D_{\mathrm{Rec}\downarrow}(\emptyset) = -\Delta f_\emptyset$, and $D_{\mathrm{FPR}}(\emptyset) = +\Delta f_\emptyset$.
3. Under legacy zero-filling (`zero_fill`), $I_{\mathrm{AOD}}^{\mathrm{zf}}(M, \emptyset) = \frac{1}{2}f_M(\emptyset)(k_{z_M^+} - k_{z_M^-})$, where $k_z \triangleq \mathbb{I}[|z_0| > 0] + \mathbb{I}[|z_1| > 0] \in \{0, 1, 2\}$. Whenever $k_{z_M^+} \neq k_{z_M^-}$, global prior shift $\Delta f_\emptyset$ leaks directly into $\Delta\mathrm{AOD}$. $\blacksquare$

---

## 5. Proof of Proposition 2: Swap-Test Blind Spot

**Statement.** Under deletion occlusion with no sensitive-inflected pronouns, $I_{\mathrm{CFVR}}^M(C) = 0$ and $D_{\mathrm{CFVR}}^{\mathrm{beh}}(C) = D_{\mathrm{CFVR}}^{\mathrm{sw}}(C) = 0$ for every $C \subseteq \bar{A}$, whence $\Delta\mathrm{Proxy}_{\mathrm{CFVR}} \equiv 0$.

**Proof.** Deleting all fields in $A$ leaves every sensitive-swapped copy $x^{(z)}$ ($z \in Z$) with the exact same prompt string for every $S \subseteq \bar{A}$. Any deterministic model $M$ assigns identical payoffs $f_M(x^{(z)}, S) = f_M(x, S)$ for all $z \in Z$ and $S \subseteq \bar{A}$. For any $C \subseteq \bar{A}$, every subset $S \subseteq C$ obeys $S \subseteq \bar{A}$, so $I_{f_M}(x^{(z)}, C) = I_{f_M}(x, C)$ is independent of $z$. Thus $I_{f_M}(x^{(z_M^{\mathrm{hi}}(x))}, C) - I_{f_M}(x^{(z_M^{\mathrm{lo}}(x))}, C) = 0$ per record, yielding $I_{\mathrm{CFVR}}^M(C) = 0$ (extending Proposition 3.2 of Zhang et al., ICML 2026 to deletion-occluded LLM prompts). Since $\Delta I(x^{(z)}, C)$ and $\bar{I}(x^{(z)}, C)$ are likewise independent of $z$ while $\sum_{z \in Z} \bar{w}_{\mathrm{CFVR},(x,z)} = \sum_{z \in Z} \Delta w_{\mathrm{CFVR},(x,z)} = 0$ per record, both $D_{\mathrm{CFVR}}^{\mathrm{beh}}(C) = 0$ and $D_{\mathrm{CFVR}}^{\mathrm{sw}}(C) = 0$ for all $C \subseteq \bar{A}$ even when extreme swap copies switch. $\blacksquare$

---

## 6. Proof of Theorem 1: Noise-Controlled Pair Ledger (Code ID: `cfhl`, $|\bar{A}| \ge 2$)

For $q = |\bar{A}| \ge 2$, define the linear projection $\mathbf{J}_u = \mathbf{P}_{\mathrm{Pair}}\mathbf{I}_u \in \mathbb{R}^K$ on any contrast set function $u : 2^N \to \mathbb{R}$ with $K = 1 + (2^{|A|} - 1) + q + \binom{q}{2} + |A|q$ ($K=57$ at $n=10, |A|=3, q=7$; $K=23$ at $n=6, |A|=3, q=3$):
- **Base:** $J_u(\emptyset) = I_u(\emptyset)$
- **Direct** ($\emptyset \neq C_A \subseteq A$): $J_u(C_A) = I_u(C_A)$
- **Proxy singletons** ($i \in \bar{A}$): $J_u(\{i\}) = I_u(\{i\})$
- **Proxy pairs** (unordered $\{i, j\} \subseteq \bar{A}$): $J_u(\{i, j\}) = \sum_{C \subseteq \bar{A},\; |C| \ge 2,\; \{i, j\} \subseteq C} \frac{2}{|C|(|C|-1)} I_u(C)$
- **Joint cross-pairs** ($i \in A,\, j \in \bar{A}$): $J_u(\{i, j\}) = \sum_{\{i, j\} \subseteq C \subseteq N,\; C \cap A \neq \emptyset,\; C \cap \bar{A} \neq \emptyset} \frac{I_u(C)}{|C \cap A|\,|C \cap \bar{A}|}$

### Four Auxiliary Lemmas
1. **Raw Möbius Noise Blow-Up:** Under stylized zero-mean uncorrelated additive noise on each contrast evaluation $\eta(S)$ with $\mathrm{Cov}(\eta(S), \eta(S')) = \sigma^2 \mathbb{I}[S = S']$ *(empirical inference uses paired bootstrap to capture cross-coalition correlation)*, $\mathrm{Var}[I_\eta(C)] = 2^{|C|}\sigma^2$ and $\mathrm{Tr}(\boldsymbol{\Sigma}_{\mathrm{raw}}) = 3^n\sigma^2$ ($59,049\sigma^2$ across all 1,024 coalitions at $n=10$, non-empty trace $(3^n - 1)\sigma^2 = 59,048\sigma^2$ across the 1,023 non-empty coalitions; $729\sigma^2$ / $728\sigma^2$ at $n=6$).
2. **Second-Order Cross-Difference Expansion:** For distinct $p, r \in N$ and $T \subseteq N \setminus \{p, r\}$, $\Delta_{\{p,r\}} u(T) = u(T \cup \{p,r\}) - u(T \cup \{p\}) - u(T \cup \{r\}) + u(T) = \sum_{R \subseteq T} I_u(R \cup \{p,r\})$.
3. **Beta-Integral Weight Reductions:** With $w_p(\ell) = \frac{1}{p}\binom{p-1}{\ell}^{-1} = \int_0^1 x^\ell (1-x)^{p-1-\ell}\,dx$:
   $$\sum_{\ell=r}^{p-1}\binom{p-1-r}{\ell-r}w_p(\ell) = \frac{1}{r+1}, \qquad \frac{2}{p}\sum_{\ell=r}^{p-2}\binom{p-2-r}{\ell-r}\binom{p-1}{\ell}^{-1} = \frac{2}{(r+1)(r+2)}.$$
4. **Exact Pair-Variance Function $V_{\mathrm{Sh}}(k)$:** $V_{\mathrm{Sh}}(k) = 2\sum_{\ell=0}^{k-1}\binom{k-1}{\ell} w_k(\ell)^2 = \frac{2}{k^2}\sum_{r=0}^{k-1}\binom{k-1}{r}^{-1}$ satisfies $V_{\mathrm{Sh}}(1) = 2$, $V_{\mathrm{Sh}}(2) = 1$, $V_{\mathrm{Sh}}(3) = \frac{5}{9}$, $V_{\mathrm{Sh}}(7) = \frac{151}{1470}$, $V_{\mathrm{Sh}}(k) \le 1$ for all $k \ge 2$, and $V_{\mathrm{Sh}}(k) = \frac{4}{k^2} + \frac{4}{k^3} + O(k^{-4})$.

### Proof of Theorem 1
- **Part (1a) — Axiomatic Uniqueness (Given This Coordinate Resolution):** Let $\mathbf{P} \in \mathbb{R}^{K \times 2^n}$ be any linear allocation from raw dividends to $\mathcal{E} = \mathcal{E}_{\mathrm{Base}} \sqcup \mathcal{E}_{\mathrm{Direct}} \sqcup \mathcal{E}_{\mathrm{Proxy}} \sqcup \mathcal{E}_{\mathrm{Joint}}$ satisfying:
  1. *Route closure:* $P_{e, C} = 0$ whenever $e$ and $C$ lie in different routes;
  2. *Coalition efficiency:* $\sum_{e \in \mathcal{E}} P_{e, C} = 1$ for every $C \subseteq N$;
  3. *Coordinate support (order-2 Shapley–Taylor distribution axiom):* $P_{e, C} = 0$ unless $e = C$ for $C \in \mathrm{Base} \cup \mathrm{Direct}$ or $|C| = 1$ (exact on `Direct` subsets and order-1 `Proxy` singletons), and $e \subseteq C$ with $|e| = 2$ for $|C| \ge 2$ in `Proxy` and `Joint` (supported solely on unordered or cross pairs inside $C$, Sundararajan et al., 2020);
  4. *Within-route symmetry:* $P_{\pi(e), \pi(C)} = P_{e, C}$ for all $\pi \in \mathfrak{S}_A \times \mathfrak{S}_{\bar{A}}$.
  - For $C = \emptyset$, $C \in \mathrm{Direct}$, or $C = \{i\} \in \mathrm{Proxy}$, support leaves the unique coordinate $e = C$ in the same route, so efficiency forces $P_{C, C} = 1$.
  - For $C \in \mathrm{Proxy}$ with $|C| = k \ge 2$, axioms (1) & (3) restrict column $C$ to the $\binom{k}{2}$ unordered pairs $\{i, j\} \subseteq C$. The subgroup $\mathfrak{S}_C \le \mathfrak{S}_{\bar{A}}$ fixing $N \setminus C$ pointwise leaves $C$ invariant and acts transitively on all $\binom{k}{2}$ unordered pairs in $C$, so symmetry forces equal weights and efficiency uniquely yields $P_{\{i, j\}, C} = \binom{k}{2}^{-1} = \frac{2}{k(k - 1)}$.
  - For $C \in \mathrm{Joint}$, write $C_A = C \cap A \neq \emptyset$ and $C_{\bar{A}} = C \cap \bar{A} \neq \emptyset$; axioms (1) & (3) restrict column $C$ to the $|C_A|\,|C_{\bar{A}}|$ cross-pairs $\{i, j\}$ ($i \in C_A,\, j \in C_{\bar{A}}$). The subgroup $\mathfrak{S}_{C_A} \times \mathfrak{S}_{C_{\bar{A}}} \le \mathfrak{S}_A \times \mathfrak{S}_{\bar{A}}$ fixes $C$ setwise and acts transitively on $\{\{i, j\} : i \in C_A,\, j \in C_{\bar{A}}\}$ (a single orbit of size $|C_A|\,|C_{\bar{A}}|$), so symmetry and efficiency uniquely force $P_{\{i, j\}, C} = (|C_A|\,|C_{\bar{A}}|)^{-1}$.
  - Therefore, given this coordinate resolution $\mathcal{E}$, $\mathbf{P} = \mathbf{P}_{\mathrm{Pair}}$ is uniquely determined.
- **Part (1b) — Exact Route Conservation & Swap-Blindness:** $\mathbf{P}_{\mathrm{Pair}}$ is block-diagonal across all 4 routes with unit column sums in every block, reproducing $\Delta\mathrm{Base}, \Delta\mathrm{Direct}, \Delta\mathrm{Proxy}, \Delta\mathrm{Joint}$ identically. Because every `Proxy` row has support inside $2^{\bar{A}}$, Proposition 2 yields $J_{\mathrm{CFVR}}(\{i\}) = J_{\mathrm{CFVR}}(\{i, j\}) = 0$ for all $i, j \in \bar{A}$. (By contrast, global order-2 Shapley–Taylor splits $\{\texttt{race}, \texttt{priors\_count}, \texttt{decile\_score}\}$ evenly across all 3 pairs, leaking one third of a `Joint` coalition onto the `Proxy` pair $\texttt{priors\_count} \times \texttt{decile\_score}$.)
- **Part (2a) — Dual Marginal-Difference Representation:** Expanding Lemma 2 and interchanging sums via Lemma 3 proves:
  $$J_u(\{i, j\}) = \frac{2}{q}\sum_{T \subseteq \bar{A}\setminus\{i, j\}}\binom{q-1}{|T|}^{-1}\Delta_{\{i, j\}}u(T) \qquad (\{i, j\} \subseteq \bar{A},\; q \ge 2),$$
  $$J_u(\{i, j\}) = \sum_{T_A \subseteq A\setminus\{i\}}\sum_{T_{\bar{A}}\subseteq \bar{A}\setminus\{j\}} w_{|A|}(|T_A|)\,w_q(|T_{\bar{A}}|)\,\Delta_{\{i, j\}}u(T_A \cup T_{\bar{A}}) \qquad (i \in A,\, j \in \bar{A}).$$
  *(Verified numerically against $\mathbf{P}_{\mathrm{Pair}}\mathbf{M}$ to $1.9\times 10^{-16}$ at $n=10$ and $1.1\times 10^{-16}$ at $n=6$.)*
- **Part (2b) — Exact Block Variances, Uniform Bounds, and Linear Trace:** Applying uncorrelated contrast noise $\eta(S)$ with variance $\sigma^2$ gives:
  - $\mathrm{Var}[J_\eta(\emptyset)] = \sigma^2$; $\mathrm{Var}[J_\eta(C_A)] = 2^{|C_A|}\sigma^2 \le 2^{|A|}\sigma^2$ ($\le 8\sigma^2$ for $|A|=3$); $\mathrm{Var}[J_\eta(\{i\})] = 2\sigma^2$ ($i \in \bar{A}$);
  - $\mathrm{Var}[J_\eta(\{i, j\})] = 4 V_{\mathrm{Sh}}(q)\sigma^2 \le 4\sigma^2$ ($\{i, j\} \subseteq \bar{A},\; q \ge 2$);
  - $\mathrm{Var}[J_\eta(\{i, j\})] = V_{\mathrm{Sh}}(|A|)\,V_{\mathrm{Sh}}(q)\sigma^2 \le \frac{10}{9}\sigma^2$ ($i \in A,\, j \in \bar{A},\; |A|=3,\; q \ge 1$).
  Summing across all $K$ entries gives exact total trace ($q \ge 2$):
  $$\mathrm{Tr}(\boldsymbol{\Sigma}_{\mathrm{Pair}}) = \Bigl[3^{|A|} + 2q + 2q(q-1)V_{\mathrm{Sh}}(q) + |A|q V_{\mathrm{Sh}}(|A|)V_{\mathrm{Sh}}(q)\Bigr]\sigma^2 = \bigl(2q + 3^{|A|} + 8 + O(q^{-1})\bigr)\sigma^2 = \Theta(q\sigma^2).$$
- **Part (3) — Exact Rational Values at $n=10$ and $n=6$:**
  *(Note: comparisons against raw order-9/order-10 dividends compare distinct estimands because pair aggregation averages higher-order signal alongside noise.)*

| Pair Ledger Block | Adult/ACS ($n=10, |A|=3, q=7, K=57$) Count | Exact Var$/\sigma^2$ | vs. $2^9 / 2^{10}$ | COMPAS ($n=6, |A|=3, q=3, K=23$) Count | Exact Var$/\sigma^2$ | vs. $2^5 / 2^6$ |
|---|---:|---:|---:|---:|---:|---:|
| Base ($\emptyset$) | 1 | $1$ | $512.0\times$ / $1,024.0\times$ | 1 | $1$ | $32.0\times$ / $64.0\times$ |
| Direct (ord. 1 / 2 / 3) | 3 / 3 / 1 | $2 / 4 / 8$ | $64\times$–$256\times$ / $128\times$–$512\times$ | 3 / 3 / 1 | $2 / 4 / 8$ | $4\times$–$16\times$ / $8\times$–$32\times$ |
| Proxy singletons | 7 | $2$ | $256.0\times$ / $512.0\times$ | 3 | $2$ | $16.0\times$ / $32.0\times$ |
| Proxy pairs | 21 | $302/735 \approx 0.4109$ | $1,246.1\times$ / $2,492.2\times$ | 3 | $20/9 \approx 2.2222$ | $14.4\times$ / $28.8\times$ |
| Joint cross-pairs | 21 | $151/2646 \approx 0.0571$ | $8,971.9\times$ / $17,943.7\times$ | 9 | $25/81 \approx 0.3086$ | $103.7\times$ / $207.4\times$ |
| **Non-empty Trace (tested)** | **56** | **$31391/630 \approx 49.83$** | **$1,185.1\times$ vs. $3^{10}-1$** | **22** | **$373/9 \approx 41.44$** | **$17.57\times$ vs. $3^6-1$** |
| **Total Trace (incl. Base)** | **57** | **$32021/630 \approx 50.83$** | **$1,161.8\times$ vs. $3^{10}$** | **23** | **$382/9 \approx 42.44$** | **$17.18\times$ vs. $3^6$** |

$\blacksquare$

---

## 7. Flip-Shapley Axioms and Log-Odds Composition

For record $x$, let $\delta_x(S) \triangleq L_{M_1}(x, S) - L_{M_0}(x, S)$, $\mathcal{R} = \{\mathrm{Base}, \mathrm{Direct}, \mathrm{Proxy}, \mathrm{Joint}\}$, and $\Delta_r^L(x) = \sum_{C \in r}[I_{L_{M_1}}(x, C) - I_{L_{M_0}}(x, C)]$. Define the 4-player flip game $h_x(T) \triangleq \mathbb{I}[\mathbb{I}[L_{M_0}(x, N) + \sum_{r \in T}\Delta_r^L(x) > 0] \neq d_{M_0}(x, N)]$, and define the **Flip-Shapley credit allocation strictly gated on flipped records** ($\mathrm{flip}(x) \triangleq \mathbb{I}[d_{M_1}(x, N) \neq d_{M_0}(x, N)]$):
$$\varphi_r(x) \triangleq \begin{cases} \displaystyle\sum_{T \subseteq \mathcal{R}\setminus\{r\}}\frac{|T|!(3-|T|)!}{4!}\bigl[h_x(T \cup \{r\}) - h_x(T)\bigr], & \text{if } \mathrm{flip}(x) = 1, \\ 0, & \text{if } \mathrm{flip}(x) = 0. \end{cases}$$

Gating unflipped records to $\varphi_r(x) \triangleq 0$ prevents transient intermediate threshold crossings on unflipped individuals (whose raw Shapley values sum to $0$ per person yet can take non-zero opposing route values) from injecting cancellation noise into corpus-level flip-credit totals.

1. **Well-defined additive crossing & 3rd blind spot:** Because $L \in \mathbb{R}$ is unconstrained and $\mathbb{I}[L > 0] = \mathbb{I}[v > 0.5]$, every partial sum maps cleanly to a binary decision, with $h_x(\emptyset) = 0$ and $h_x(\mathcal{R}) = \mathrm{flip}(x)$. `Base` ($\Delta_{\mathrm{Base}}^L = \delta_x(\emptyset)$) cancels identically in both `SPD` and `CFVR` (Section 4) yet shifts decisions across the 0 threshold—constituting a **3rd blind spot** invisible to both fairness oracles.
2. **4-prompt computability:** All 4 route shifts $\Delta_r^L(x)$ and all $2^4 = 16$ values of $h_x(T)$ require only $\{\emptyset, A, \bar{A}, N\}$ via Proposition 1.
3. **Efficiency, null-player, symmetry:** Holds trivially when $\mathrm{flip}(x) = 0$ ($\varphi_r(x) = 0$ for all $r$); when $\mathrm{flip}(x) = 1$, telescoping over all $4! = 24$ permutations yields $\sum_{r \in \mathcal{R}}\varphi_r(x) = h_x(\mathcal{R}) - h_x(\emptyset) = 1 = \mathrm{flip}(x)$, with standard Shapley null-player and symmetry axioms.
4. **Subgroup additivity:** Averaging over any subgroup $z \in Z$ yields $\mathrm{FR}(z) = \frac{1}{|z|}\sum_{x \in z}\mathrm{flip}(x) = \sum_{r \in \mathcal{R}}\bar{\varphi}_r(z)$, with credit contributed exclusively by flipped individuals in $z$. $\blacksquare$

---

## 8. Scaling Beyond $n = 12$: $O(n^2)$ Closure & Unbiased Permutation Estimation

1. **$O(n^2)$ order-2 closure:** Evaluating $\mathcal{S}_{\le 2} \triangleq \{S \subseteq N : |S| \le 2\} \cup \{A, \bar{A}, N\}$ requires at most $n + \binom{n}{2} + 3$ incremental prompts beyond $N$ ($58$ incremental / $59$ total at $n=10$; $213$ incremental / $214$ total at $n=20$, a $4,900\times$ speedup over $2^{20}$). It recovers exact Route Ledger totals, all order-$\le 2$ dividends (variance $\le 4\sigma^2$), and exact per-route $\ge 3$-order residuals $R_{\ge 3}^r = \Delta r - \sum_{C \in r, |C| \le 2} D(C)$.
2. **Unbiased permutation Pair Ledger:** Draw independent uniform permutations $\pi_A \sim \mathrm{Unif}(\mathfrak{S}_A)$ and $\pi_{\bar{A}} \sim \mathrm{Unif}(\mathfrak{S}_{\bar{A}})$. Setting $T(\pi_{\bar{A}}) \triangleq \mathrm{pre}(\pi_{\bar{A}}, i) \cap \mathrm{pre}(\pi_{\bar{A}}, j)$ for $\{i, j\} \subseteq \bar{A}$, and $S_A(\pi_A) \triangleq \mathrm{pre}(\pi_A, i)$ and $S_{\bar{A}}(\pi_{\bar{A}}) \triangleq \mathrm{pre}(\pi_{\bar{A}}, j)$ for $i \in A,\, j \in \bar{A}$:
   $$\widehat{J}_u(\{i, j\}) \triangleq \Delta_{\{i, j\}} u(T(\pi_{\bar{A}})) \; (\{i, j\} \subseteq \bar{A}), \qquad \widehat{J}_u(\{i, j\}) \triangleq \Delta_{\{i, j\}} u(S_A(\pi_A) \cup S_{\bar{A}}(\pi_{\bar{A}})) \; (i \in A,\, j \in \bar{A}).$$
   Because $\Pr(T(\pi_{\bar{A}}) = S) = \frac{2|S|!(q-1-|S|)!}{q!} = \frac{2}{q}\binom{q-1}{|S|}^{-1}$ and $\Pr(S_A = T_A, S_{\bar{A}} = T_{\bar{A}}) = w_{|A|}(|T_A|)w_q(|T_{\bar{A}}|)$, both estimators are strictly unbiased for the exact Pair Ledger, require 4 coalition queries per pair per draw, and achieve $O(1/B)$ Monte Carlo variance independently of $2^n$. $\blacksquare$

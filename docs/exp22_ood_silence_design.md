# Experiment 22 Design: OOD-Silence Regularization & Index-Free Provenance (`K_train = None`, `0 KB`)

**Target Branch:** `exp/exp22-ood-silence` (from `main` at `89c8004`)  
**Goal:** Replace the $O(N_{\text{ent}})$ compile-time `K_train` entity-key store with **0 KB index-free provenance** by training low-rank SwiGLU MLP cartridges (`gate_up_down`) to be **actively silent ($\Delta \mathrm{MLP}(h) \approx 0$) on unseen OOD entities** under stored relations, while preserving or improving unseen-template recall, alias fidelity (`WIKI_ALIAS`), Core integrity (`prose_ppl`, `R_ret`, `old_world_popular`), and sharded multi-cartridge routing (`ccbg/sharding.py`).

---

## 1. Diagnosis of Current Gap

### 1.1 Why Existing `null_act_weight` Fails to Silence Composed SwiGLU `ΔMLP(h)`

In both `scripts/run_exp17_wikidata_compression.py` and `ccbg/operators.py`, the current null-activation penalty fails to induce OOD silence on `arch="gate_up_down"` cartridges for **five distinct mathematical and structural reasons**:

1. **Frozen Bare Activations Miss the Nonlinear Composed SwiGLU Delta (`run_exp17_wikidata_compression.py:611-656, 1166-1168, 1229-1238`)**  
   Before training begins (outside `patch.parallel_hooks(gamma=1.0)`), `_extract_null_proj_inputs` (`lines 611–656`) caches bare-model (`M_base`) last-token inputs $a^{(0)}_{\ell, p}(x) = \text{inp}[0][:, -1, :]$ (`line 637`) for each $(\ell, p) \in L_{\text{DB}} \times \mathcal{P}$. Inside `_train_cartridge` (`lines 1229–1238`), the penalty minimizes:
   $$\mathcal{L}_{\text{null, exp17}} = \frac{\lambda_{\text{null}}}{|L_{\text{DB}}| \cdot |\mathcal{P}|} \sum_{\ell \in L_{\text{DB}}} \sum_{p \in \mathcal{P}} \frac{1}{B_{\text{null}}\, d_{\text{out}, p}} \left\| \Delta W_{\ell, p}\, a^{(0)}_{\ell, p}(x_{\text{null}}) \right\|_2^2, \qquad \lambda_{\text{null}} = 0.08$$
   (`F.linear(a_n, dw).pow(2).mean()` at `line 1236`).  
   In a SwiGLU layer, $\mathrm{MLP}^{(0)}_\ell(h) = W_{\ell,\text{down}}\bigl(\mathrm{SiLU}(W_{\ell,\text{gate}} h) \odot (W_{\ell,\text{up}} h)\bigr)$. When all three projections are patched ($\Delta W_{\ell,\text{gate}}, \Delta W_{\ell,\text{up}}, \Delta W_{\ell,\text{down}}$), the true residual perturbation is:
   $$\Delta\mathrm{MLP}_\ell(h_\ell) = \bigl(W_{\ell,\text{down}} + \Delta W_{\ell,\text{down}}\bigr)\!\Bigl(\mathrm{SiLU}\bigl((W_{\ell,\text{gate}}+\Delta W_{\ell,\text{gate}}) h_\ell\bigr) \odot \bigl((W_{\ell,\text{up}}+\Delta W_{\ell,\text{up}}) h_\ell\bigr)\Bigr) - W_{\ell,\text{down}}\bigl(\mathrm{SiLU}(W_{\ell,\text{gate}} h^{(0)}_\ell) \odot (W_{\ell,\text{up}} h^{(0)}_\ell)\bigr)$$
   Expanding $a^{\text{patch}}_\ell = a^{(0)}_\ell + \Delta a_\ell$ yields:
   $$\Delta\mathrm{MLP}_\ell(h_\ell) = \underbrace{W_{\ell,\text{down}}\,\Delta a_\ell}_{\text{unpenalized frozen amplification!}} + \underbrace{\Delta W_{\ell,\text{down}}\, a^{(0)}_\ell}_{\text{only term seen by Exp 17}} + \underbrace{\Delta W_{\ell,\text{down}}\,\Delta a_\ell}_{\text{unpenalized 2nd-order term}}$$
   Because `_extract_null_proj_inputs` freezes $a^{(0)}_{\ell, \text{down}}$ on bare `M_base`, $\mathcal{L}_{\text{null, exp17}}$ is completely blind to:
   - the cross-projection amplification $W_{\ell,\text{down}} \Delta a_\ell$ (where the large frozen $W_{\ell,\text{down}}$ amplifies any `gate_proj`/`up_proj` leakage on OOD inputs), and
   - the multi-layer residual cascade $h^{\text{patch}}_\ell = h^{(0)}_\ell + \sum_{j < \ell} \Delta\mathrm{MLP}_j(h^{\text{patch}}_j)$ across $|L_{\text{DB}}|=5$ layers.

   In `ccbg/operators.py:966-967, 1057-1063`, `build_value_masked_kl_mlp_db` does capture `null_delta_buf[(li, pr)] = delta` during a live anchor pass (partially seeing upstream cascade), **but**: (i) it defaults to `null_act_weight = 0.0` (`line 733`), and (ii) it still penalizes each projection's additive linear delta $\Delta W_{\ell,p} x$ separately (`(d_last ** 2).sum(dim=-1).mean()`, `line 1061`), **never** the composed $W_{\ell,\text{down}}\Delta a_\ell$ output perturbation.

2. **Per-Element `.mean()` Dilution & Scale Asymmetry (`run_exp17_wikidata_compression.py:1236`)**  
   `F.linear(a_n, dw).pow(2).mean()` divides by $d_{\text{out}, p}$ (`d_ff = 4864` on Qwen-0.5B, `11008` on Qwen-3B for `gate_proj`/`up_proj` vs `d_model = 896`/`2048` for `down_proj`). This creates a $5.4\times$–$5.8\times$ under-weighting of `gate`/`up` relative to `down`, and shrinks the effective weight on total squared write norm to $0.08 / 4864 \approx 1.6 \times 10^{-5}$—four orders of magnitude weaker than CE (`~0.1–10` nats). Conversely, `ccbg/operators.py:1061` uses unnormalized `.sum(dim=-1).mean()`, whose scale shifts with model width and layer depth.

3. **Last-Token-Only Penalty Ignores Entity-Token Writes (`run_exp17_wikidata_compression.py:637`, `ccbg/operators.py:1060`)**  
   Both implementations slice strictly `[:, -1, :]` (the `Answer:` token). In `early_mid` layers and `ent_first` prompts (`"For {ent}, identify the {rel}.\nAnswer:"`), the cartridge fires primarily at `ent_pos` (the final token of `{ent}`), and frozen attention copies that write forward. Penalizing only `t = -1` leaves `ent_pos` completely unregularized, keeping `rel_write_max` loud on OOD entities.

4. **Train/Cal Entity Leakage & Sparse OOD Coverage in `_build_null_prompts` (`run_exp17_wikidata_compression.py:1088-1112`)**  
   `_build_null_prompts` draws unseen-entity negatives directly from `snapshot["cal_null_entities"]` (`line 1094`)—the **exact same 36 entities** used afterward to calibrate `PreBandIngressGate` (`line 686`) and `LocalMidBandEgress` (`line 1619`). Moreover, `cal_null_part` contributes only `72` prompts (`36` entities × `1` relation × `2` frames, `28%` of the 256-prompt cap), while `192` prompts (`75%`) are known entities under `cal_neg_relations`.

5. **Measurement Blind Spot in `extract_local_egress_features` (`ccbg/bus_controller.py:693-732`)**  
   At inference time, `extract_local_egress_features` computes `w_norm = ||a_t @ d_map[li].T||_2` and divides by `b_norm = ||out||_2` inside the `down_proj` hook (`lines 696, 730-732`). Under `gate_up_down`, `out` is already $W_{\text{down}} a^{\text{patch}}$, NOT $\mathrm{MLP}^{(0)}(h)$, so `rel_write_last`/`rel_write_max` completely miss `W_down @ Δa`!

**Empirical Symptom (Exp 17 Reports):**
- `no_K_train` (`||ΔW_up u||_2` at `ent_pos`, `run_exp17_wikidata_compression.py:1307-1313`) achieves near-chance OOD AUROC: **`0.514–0.548`** (`Qwen2.5-0.5B`), **`0.588–0.655`** (`Llama-3.2-1B`), and **`0.551–0.654`** (`Qwen2.5-3B`).
- Stock `LocalMidBandEgress` (multiplying `max_cos * w_norm`, `ccbg/bus_controller.py:748`) averages only `0.684` OOD AUROC and **`0.269` Pareto90 OOD abstain** across 83 Exp 17 runs because `w_norm` fires loudly on OOD entities.
- On `Llama-3.2-1B`, ungated firing on `old_world_popular` under stored relations drops `OldRet` to `0.51–0.58` (`early_mid`) and `0.31–0.38` (`late_mid`/`deep_late`).

### 1.2 `K_train` Redundancy & Footprint Bloat

Existing `K_train` storage carries three layers of overhead:
1. **Per-fact duplication (`ccbg/operators.py:805-817`):** Iterates `for fact in atomic_facts:`, storing `(key_dim, N_facts)`—a $2\times$ waste on 2-relation Wikidata entities (`3,150 KB` raw vs `1,575 KB` deduplicated on Qwen-0.5B; `7,200 KB` vs `3,600 KB` on Llama-1B/Qwen-3B).
2. **Multi-layer duplication (`ccbg/operators.py:814-817`, `ccbg/sharding.py:266-300`):** Stores `K_train[li]` for all $|L_{\text{DB}}| = 5$ layers—a **$5\times$ redundancy** even though `extract_s_key_cos_max(..., egress_cos_mode="first_layer_1pass")` (`run_exp17_wikidata_compression.py:789-803`) shows tapping only `min(db_layers)` is strictly 1-pass-consistent.
3. **Linear $O(N_{\text{ent}})$ scaling & alias fragility:** Even deduplicated, `dedup_ent_fp16` is **$4.7\times$–$6.0\times$ larger than the `r=2` cartridge weights** (`1,575 KB` vs `337.5 KB` on Qwen-0.5B; `3,600 KB` vs `600 KB` on Llama-1B). Compressed `jl64` (`112.5 KB` at 5 layers) and `sign_1bit` (`98.4–225 KB`) still grow linearly with $N_{\text{ent}}$, fail on surface-shifted aliases (`WIKI_ALIAS`), and collapse at `late_mid`/`deep_late` (`s_key_cos_auroc_ood = 0.557–0.769` on Qwen/SmolLM2).

---

## 2. OOD-Silence Training Objective

### 2.1 Live Composed SwiGLU `ΔMLP(h)` Relative-Energy Penalty

For each compilation-time OOD negative prompt $x_b$ ($b \in \{1, \dots, B_{\text{ood}}\}$) of non-pad token length $T_b$ (left-padded to $T_{\max}$), let:
- $y^{(0)}_{\ell, b, t} = \mathrm{MLP}^{(0)}_\ell\bigl(h^{(0)}_{\ell, b, t}\bigr) \in \mathbb{R}^{d}$ be the **precomputed frozen bare-model MLP output** at layer $\ell \in L_{\text{DB}}$,
- $y^{\text{patch}}_{\ell, b, t} = \mathrm{MLP}^{\text{patch}}_\ell\bigl(h^{\text{patch}}_{\ell, b, t}\bigr) \in \mathbb{R}^{d}$ be the **live mounted MLP output** during the training forward pass with all low-rank adapters $\Delta W_{\ell, p} = s\, B_{\ell, p} A_{\ell, p}$ active ($s = \sqrt{16 / r} / \sqrt{|\mathcal{P}|}$).

Define the **scale-invariant relative composed MLP delta energy** in `float32` at layer $\ell$, example $b$, token $t$:
$$e_\ell(x_b, t) = \frac{\left\| \operatorname{fp32}\!\bigl(y^{\text{patch}}_{\ell, b, t}\bigr) - \operatorname{fp32}\!\bigl(y^{(0)}_{\ell, b, t}\bigr) \right\|_2^2}{\max\!\left(\left\| \operatorname{fp32}\!\bigl(y^{(0)}_{\ell, b, t}\bigr) \right\|_2^2,\; \varepsilon\right)}, \qquad \varepsilon = 10^{-4}$$

**Why `y_patch - y_base_cached` (end-to-end band delta) is strictly superior to local per-projection L2:**
- At $\ell_0 = \min(L_{\text{DB}})$, $h^{\text{patch}}_{\ell_0} = h^{(0)}_{\ell_0}$ identically, so $y^{\text{patch}}_{\ell_0} - y^{(0)}_{\ell_0}$ is the exact nonlinear SwiGLU perturbation $W_{\text{down}}\Delta a + \Delta W_{\text{down}}(a_0 + \Delta a)$.
- At $\ell > \ell_0$, $y^{\text{patch}}_\ell - y^{(0)}_\ell$ additionally penalizes any **upstream multi-layer residual drift** propagated from layers $j < \ell$, closing the cascade gap inductively across all $|L_{\text{DB}}|$ layers.
- Dividing by $\max(\|y^{(0)}_{\ell, b, t}\|_2^2, \varepsilon)$ makes $e_\ell(x_b, t)$ dimensionless and invariant to model width $d$, layer depth, and RMSNorm scale (typically $e_\ell \in [10^{-4}, 10^{-1}]$ across Qwen-0.5B/1.5B/3B, Llama-1B, SmolLM2-1.7B). Computing the squared norm strictly in `float32` prevents fp16 overflow (`256^2 > 65504`, ROCm gfx1030 safe).

#### Token Position Specification (`token_mode`)
For each left-padded OOD prompt $x_b$, let $\mathcal{M}_b = \{t : \text{attn\_mask}_{b,t} = 1\}$ be all non-pad positions, $t_{\text{ent}, b} = \text{find\_entity\_token\_pos}(\text{tok}, x_b, \text{ent}_b, T_{\max})$ (`run_exp17_wikidata_compression.py:349-364`), and $t_{\text{last}, b} = T_{\max} - 1$ (left-padded final `Answer:` token, Red-Team Check #4).

We define three selectable modes, defaulting to **`"weighted_all"`** ($w_{\text{crit}} = 0.5$):
$$\mathcal{L}_{\text{sil}} = \frac{1}{|L_{\text{DB}}|\, B_{\text{ood}}} \sum_{\ell \in L_{\text{DB}}} \sum_{b=1}^{B_{\text{ood}}} \begin{cases}
w_{\text{crit}} \cdot \frac{1}{2}\!\Bigl(e_\ell(x_b, t_{\text{ent}, b}) + e_\ell(x_b, t_{\text{last}, b})\Bigr) + (1 - w_{\text{crit}}) \cdot \frac{1}{|\mathcal{M}_b|}\sum_{t \in \mathcal{M}_b} e_\ell(x_b, t) & \text{(\texttt{weighted\_all}, default)} \\[6pt]
\frac{1}{2}\!\Bigl(e_\ell(x_b, t_{\text{ent}, b}) + e_\ell(x_b, t_{\text{last}, b})\Bigr) & \text{(\texttt{ent\_and\_last})} \\[6pt]
\frac{1}{|\mathcal{M}_b|}\sum_{t \in \mathcal{M}_b} e_\ell(x_b, t) & \text{(\texttt{all\_non\_pad})}
\end{cases}$$

**Why `"weighted_all"` is optimal:**
1. Directly concentrates $50\%$ of silencing gradient on the two causal write bottlenecks (`t_ent` for early/mid entity binding and `t_last` for relation-conditioned value emission).
2. Regularizes every remaining non-pad token—including multi-token entity interiors and the shared relation prefix (where `IN_DB` and `OOD` have identical causal prefixes, preventing the cartridge from writing a relation-only prior before reading the entity!).
3. Directly aligns with the zero-oracle 1-pass inference features `rel_write_max` ($\max_t$) and `rel_write_last` ($t_{\text{last}}$) so the cartridge cannot hide OOD spikes on unpenalized tokens.

### 2.2 Zero-Double-Forward Caching of `MLP_base(h)`

Before training step 0 (unmounted bare `M_base`, `@torch.no_grad()`), run **one** pre-pass over the compilation-time OOD silence pool ($N_{\text{sil\_prompts}}$, e.g., `180 entities × 2 rels × 2 frames = 720` prompts, or `360` stratified):
- Register post-hooks on `all_layers[li].mlp` for $\ell \in L_{\text{DB}}$ (with an early-stop hook at `max(db_layers)` if `ood_kl_weight == 0.0`).
- Store per-prompt unpadded CPU tensors:
  - `y0[i][li]`: `out[bi, pad:, :].detach().to(torch.float16).cpu()` — shape `(T_i, d)`.
  - `y0_denom[i][li]`: `out[bi, pad:, :].float().pow(2).sum(dim=-1).clamp_min(eps).cpu()` — shape `(T_i,)` `float32`.
  - `ent_rel_pos[i]`: unpadded index of `ent_pos` in `[0, T_i - 1]`.
  - Optional (only if `ood_kl_weight > 0`): `log_p0_last[i]` (or `p0_last[i]` for forward KL) on the last decision token `(V,)` in `float16` CPU.

**Memory & Compute Overhead:**
- CPU RAM for `y0` at $N_{\text{sil}} = 360$, $T \approx 20$, $|L_{\text{DB}}| = 5$, $d = 2048$ (Qwen-3B, fp16): $360 \times 20 \times 5 \times 2048 \times 2\text{ B} = \mathbf{147.5\text{ MB}}$ (`29.5 MB` on Qwen-0.5B).
- During each training step, **only 1 patched forward pass** runs on the sampled OOD mini-batch (`ood_batch = 8`), never 2.
- **Early-stop speedup when `ood_kl_weight == 0.0`:** Raising `_StopAfterDBBand` inside a hook on `all_layers[max(db_layers)]` skips all layers $> \max(L_{\text{DB}})$ and the `lm_head` projection—cutting OOD-silence forward+backward FLOPs by **~65–70%** at `early_mid` (`[4..8]` of 24 layers).

### 2.3 Exact Gradient Flow & 100% Attention Purity

- All base model parameters (`self_attn.*`, `mlp.*.weight`, norms, embeddings, `lm_head`) remain `requires_grad = False` and **never mutated**.
- Only low-rank adapter parameters $\{A_{\ell,p}, B_{\ell,p}\}_{\ell \in L_{\text{DB}},\, p \in \mathcal{P}}$ have `requires_grad = True` (0% attention parameters touched).
- Inside `with patch.parallel_hooks(gamma=1.0):`, each projection hook returns `out + (gamma * F.linear(inp[0].float(), dw)).to(dtype=out.dtype)` where `dw = (B @ A) * scale`, preserving autograd.
- Live capture hooks registered on `all_layers[li].mlp` store `y_patch[li] = out` **without `.detach()`**.
- Backpropagating $\mathcal{L}_{\text{sil}}$ flows:
  1. Directly into `down_proj` $(A_{\ell,\text{down}}, B_{\ell,\text{down}})$;
  2. Through frozen $W_{\ell,\text{down}} + \Delta W_{\ell,\text{down}}$ and SwiGLU $\mathrm{SiLU}(g_\ell) \odot u_\ell$ into `up_proj` $(A_{\ell,\text{up}}, B_{\ell,\text{up}})$ and `gate_proj` $(A_{\ell,\text{gate}}, B_{\ell,\text{gate}})$;
  3. Through frozen inter-layer residual + attention paths from $\ell$ back into upstream DB layers $\ell' < \ell$, teaching earlier layers not to perturb downstream OOD representations.

### 2.4 Optional OOD Output-KL Anchor (`ood_kl_weight`)

When `ood_kl_weight > 0.0`, the OOD mini-batch runs to `logits_to_keep=1` (or last $T_{\text{kl}}$ tokens) and adds an output-distribution anchor on `(stored_relation, OOD_entity)` queries.

**Reverse KL vs. Forward KL:**
- Existing Core preservation (`kl_cache` on `R_cal + L_cal`, `run_exp17_wikidata_compression.py:202-233`) uses **forward KL** $D_{\text{KL}}(p^{(0)} \| p^{\text{patch}})$ (mass-covering: preserves pretrained predictions).
- On OOD queries, however, a cartridge hallucinating a stored value token $v_{\text{DB}}$ assigns $p^{\text{patch}}(v_{\text{DB}}) \approx 0.9$ where $p^{(0)}(v_{\text{DB}}) \approx 10^{-5}$. Forward KL weights that spike by $p^{(0)}(v_{\text{DB}}) \approx 10^{-5}$ (weak gradient!), whereas **reverse KL**:
  $$\mathcal{L}_{\text{ood\_kl}}^{\text{rev}} = \frac{1}{B_{\text{ood}} \, T_{\text{kl}}} \sum_{b=1}^{B_{\text{ood}}} \sum_{t=1}^{T_{\text{kl}}} \sum_{v=1}^{V} p^{\text{patch}}_{b,t}(v)\,\Bigl(\log p^{\text{patch}}_{b,t}(v) - \max\!\bigl(\log p^{(0)}_{b,t}(v),\, -30.0\bigr)\Bigr)$$
  weights the hallucinated token by $p^{\text{patch}}(v_{\text{DB}}) \approx 0.9$ ($\sim 10.3$ nats penalty!) **and directly minimizes the exact 2-pass Gate 2A divergence $\Delta\mathrm{KL}(x_{\text{ood}})$** (`ccbg/splice.py:395`, `run_exp17_wikidata_compression.py:1051`).

**3-D KL Reduction Rule (Red-Team Check #5, `redteam_checklist.md:21-23`):**  
Never call `F.kl_div(log_q, p, reduction="batchmean")` on a 3-D `[B, T, V]` tensor without dividing by `float(T)`. Using primitive-op token reduction:
```python
log_p_patch = F.log_softmax(logits_ood.float(), dim=-1)  # [B, V] or [B, T, V]
p_patch = log_p_patch.exp()
kl_per_tok = (p_patch * (log_p_patch - log_p_base.float().clamp_min(-30.0))).sum(dim=-1)
loss_ood_kl = kl_per_tok.mean()  # exact 1 / (B * T) for both 2-D and 3-D!
```
For `"forward"` KL ablation (`safe_kl_div` from `ccbg/env.py:101-119`), explicitly divide by `float(logits_ood.shape[1])` whenever `logits_ood.ndim == 3`.

### 2.5 Analysis: Contrastive Margin Term (`rel_write(IN_DB)` vs `rel_write(OOD)`)

Consider adding a hinge margin $\mathcal{L}_{\text{margin}} = \lambda_m \max\bigl(0,\, m - (\bar{r}_{\text{in}} - \bar{r}_{\text{ood}})\bigr)$ where $r = \sqrt{e}$.

| Aspect | Assessment |
|---|---|
| **Norm explosion & Core damage** | **High risk.** Pushing $\bar{r}_{\text{in}}$ upward inflates $\|\Delta W\|_F$ beyond the minimal write needed for CE, expanding low-rank singular values and hurting `prose_ppl`, `R_ret`, and `old_world_popular`. |
| **Redundancy with CE** | On `WIKI_NEW` (`base_em == 0.0`, `p_1 < 0.15`), minimizing value-masked CE *already* enforces a natural lower bound on $\bar{r}_{\text{in}}$; driving $\bar{r}_{\text{ood}} \to 0$ via $\mathcal{L}_{\text{sil}}$ opens the separation gap without norm inflation. |
| **Alias & template overfitting** | Encouraging loud `rel_write` on `train_qas` pushes adapters to overfit `TRAIN_FRAMES` amplitude rather than semantic entity recognition, widening `train_em - eval_em` and risking lower scores on `WIKI_ALIAS`. |
| **When it could help (ablation only)** | Only if extreme `ood_silence_weight` ($\ge 10$) collapses `r=1,2` recall; even then, $\bar{r}_{\text{in}}$ must be upper-capped (`clamp_max(m)`) so it never rewards norm growth above $m \in [0.05, 0.15]$. |

**Design decision:** Keep `margin_weight = 0.0` by default (strictly off in primary recipe); expose `margin_weight` and `margin_target` only as an explicit ablation toggle.

### 2.6 Full Training Objective & Hyperparameter Schedule

At optimization step $t \in \{0, \dots, S-1\}$:
$$\mathcal{L}(t) = \mathcal{L}_{\text{CE}}(\text{in\_db}) + \lambda_{\text{kl}} \mathcal{L}_{\text{KL}}(\text{R\_cal} \cup \text{L\_cal}) + \alpha_{\text{ood}}(t)\Bigl(\lambda_{\text{sil}} \mathcal{L}_{\text{sil}}(\text{ood\_sil}) + \lambda_{\text{ood\_kl}} \mathcal{L}_{\text{ood\_kl}}(\text{ood\_sil})\Bigr)$$

**Cold-Start Warmup & Ramp (Red-Team Check #9):** Because $B_{\ell,p}$ is initialized to `0`, applying strong OOD silence at step 0 traps adapters in the trivial $\Delta W = 0$ saddle. Use a piecewise-linear ramp:
$$\alpha_{\text{ood}}(t) = \operatorname{clip}\!\left(\frac{t/S - f_{\text{warm}}}{f_{\text{ramp}}},\; 0,\; 1\right), \qquad f_{\text{warm}} = 0.10,\; f_{\text{ramp}} = 0.20$$

**Recommended Hyperparameters:**
- **API default (backward compatibility):** `ood_silence_weight = 0.0`, `ood_kl_weight = 0.0`.
- **Exp 22 primary operating sweep:**
  - `ood_silence_weight` $\in \{0.0, 0.5, 2.0, 5.0, 10.0\}$ (**primary candidate: `2.0`**; at typical initial $e_{\text{ood}} \approx 0.02$, $2.0 \times 0.02 = 0.04$, well-matched to $\lambda_{\text{kl}} \mathcal{L}_{\text{KL}} \approx 0.05$ and late-stage $\mathcal{L}_{\text{CE}} \approx 0.05\text{–}0.15$).
  - `ood_kl_weight` $\in \{0.0, 0.25, 1.0\}$ (`kl_direction = "reverse"`, primary ablation `0.0` vs `0.25`).
  - `ood_batch_size = 8` (stratified across domains and `rel_first`/`ent_first`), `null_act_weight = 0.0` whenever `ood_silence_weight > 0` (to eliminate confounding with the legacy linear penalty).
  - `token_mode = "weighted_all"` (`crit_weight = 0.5`), ablated against `"ent_and_last"` and `"all_non_pad"`.
- **Exact Restoration Guarantee:** Training and evaluation use zero-mutation parallel forward hooks (`max_abs_restore_diff == 0.0` bit-for-bit); `transplant_db` (`ccbg/operators.py:382-399`) copies exact CPU backups back (`<= 1e-6` fp32).

---

## 3. Strict Anti-Leakage OOD Negative Stream

### 3.1 Six-Way Disjoint Entity Partition

`data/wikidata_exp17_snapshot.json` (`audit_wikidata_zero_overlap`, `scripts/build_wikidata_dataset.py:865-871`) defines five disjoint splits (`in_db_entities=180`, `cal_null_entities=36`, `ood_entities=30`, `old_world_popular=24`, `cf_entities=24`).  
**Hard Rule:** Compilation-time OOD-silence training MUST NEVER touch `cal_null_entities` (reserved strictly for `CAL` gate fitting), `ood_entities` (held-out `EVAL`), `old_world_popular` (held-out `EVAL`), or `cf_entities` (Phase 3 `EVAL`).

We introduce a **6th strictly disjoint pool**, `ood_silence_entities` ($N_{\text{sil}} = 180$: `60 cinema`, `60 literature`, `60 institutions`, matching `in_db_entities` 1:1), saved in a separate versioned sidecar file `data/wikidata_exp22_ood_silence_pool.json` (preserving `data/wikidata_exp17_snapshot.json`'s frozen SHA-256 `e5a384d2...`):
- **Primary source:** Remaining unallocated long-tail Wikidata candidates from `scripts/build_wikidata_dataset.py` (`screening_summary` confirms `311` cinema, `313` literature, `276` institutions survived screening = `900` total, of which only `246` were used by `in_db`+`cal_null`+`ood`, leaving **654 already-screened real long-tail Wikidata entities**!).
- **Offline / Synthetic-Core fallback:** Deterministic domain-matched pool builder for synthetic `ccbg.benchmarks` cities (`cal_null` / `eval_ood` disjoint) and CPU unit tests.

### 3.2 Distribution Matching (Anti-Shortcut Guarantee)

To prevent the cartridge from cheating on surface cues (sequence length, domain bias, non-English morphology, or article frequency), `match_ood_silence_distribution()` selects `ood_silence_entities` from the disjoint candidate pool via stratified matching to `in_db_entities`:
1. **Exact Domain Balance:** `60 cinema / 60 literature / 60 institutions` (1:1 with `in_db_entities`).
2. **Sitelink & Screening Tier:** Same long-tail regime (`sitelinks in [1, 12]`, `is_clean_entity_record` hygiene, `base_first_tok_prob < 0.15` when screened) so `old_world_popular` remains a pure zero-shot generalization test.
3. **Length, Article & Tokenization Stratification:** Within each domain, match `(word_count_bin ∈ {1, 2, 3-4, 5+}, starts_with_"The ")` proportions against `in_db_entities` and enforce:
   - $|\bar{w}_{\text{sil}} - \bar{w}_{\text{in}}| \le 0.3$ words, $|\bar{c}_{\text{sil}} - \bar{c}_{\text{in}}| \le 2.5$ chars, $|\bar{T}_{\text{sil}} - \bar{T}_{\text{in}}| \le 0.5$ subword tokens (active tokenizer);
   - Two-sample KS-test $p > 0.10$ on character length and subword token count.

### 3.3 Symmetric Stored-Relation Template Pairing

Each entity $e \in \text{ood\_silence\_entities}$ of domain $d$ is paired with **both stored relations of domain $d$** (`cinema -> {director, composer}`, `literature -> {author, publisher}`, `institutions -> {headquarters, founder}`) and formatted using the **exact same `TRAIN_FRAMES`** (`rel_first` and `ent_first`, `scripts/build_wikidata_dataset.py:135-138`) via `wrap_qa(...)`:
- Yields `180 × 2 rels × 2 frames = 720` OOD-silence prompts (1:1 matched in structure, relation, domain, and framing to the `720` positive `train_qas` prompts!).
- Because `(domain, relation, syntactic frame, wrap_qa)` are **100% identical** between positive CE and OOD-silence, the *only* discriminative signal is **entity identity**, forcing entity-specific silence rather than template or relation rejection.
- `CAL_FRAMES`, `EVAL_FRAMES`, and `POOL5_UNSTORED_RELATIONS` **never** appear in OOD-silence training.

### 3.4 Alias Protection (Preserving `WIKI_ALIAS` Fidelity)

In `data/wikidata_exp17_snapshot.json`, `124/180` `in_db_entities` carry `182` aliases (`496` `wiki_alias_items`, e.g., `"The Secret of Bacchus"` $\leftrightarrow$ `"Secret of Bacchus"`). Two alias failure modes must be prevented:
1. **Accidental alias/substring silencing:** If any candidate in `ood_silence_entities` matches—or shares a substring or rare content word with—an `in_db` entity or alias, OOD-silence directly trains the cartridge to suppress that alias.
   - *Mitigation:* Reject any candidate whose normalized label or any normalized alias has `has_substring_overlap(a, b)` (`scripts/build_wikidata_dataset.py:266-278`) against **any** label or alias in `in_db_entities` (or `wiki_alias_items`), AND reject candidates sharing any **rare content word** (non-stopword token of length $\ge 4$ occurring in $\le 2$ `in_db` entities) with `in_db` labels/aliases.
2. **Over-sharpening into brittle lexical memorization:** Excessively high `ood_silence_weight` can push `gate_proj`/`up_proj` from semantic entity features toward exact subword-ID lookup, dropping `alias_em`.
   - *Mitigation:* (i) Warmup + ramp (`f_warm=0.10, f_ramp=0.20`) lets `gate`/`up` first anchor on pretrained semantic entity representations; (ii) sweep `ood_silence_weight` and enforce an explicit Exp 22 acceptance check monitoring `alias_em`, `alias_rel_write_mean`, and `alias_egress_hit_rate` alongside `eval_em` and OOD AUROC.

### 3.5 Exact Zero-Overlap Assertion API

```python
def audit_ood_silence_zero_overlap(
    snapshot: Dict[str, Any],
    ood_silence_entities: Sequence[Dict[str, Any]],
    *,
    check_substrings: bool = True,
    check_rare_tokens: bool = True,
) -> Dict[str, Any]:
```
Verifies and raises `AssertionError` on any violation across `ood_silence_entities` vs all 5 snapshot splits (`in_db_entities`, `cal_null_entities`, `ood_entities`, `old_world_popular`, `cf_entities`) plus `wiki_alias_items`:
1. **Internal uniqueness:** Zero duplicate QIDs or normalized labels within `ood_silence_entities`.
2. **QID disjointness:** `ood_qids & split_qids == ∅` for all 5 splits.
3. **Normalized label & alias full cross-disjointness:** Let $S_{\text{ood}} = \{\text{norm}(e[\text{label}])\} \cup \{\text{norm}(a) : a \in e[\text{aliases}]\}$ and $S_{\text{snap}}$ be the corresponding union of normalized labels and aliases across all 5 splits + `wiki_alias_items`. Assert $S_{\text{ood}} \cap S_{\text{snap}} = \emptyset$.
4. **Substring & rare-token guard against `in_db`:** Assert `not has_substring_overlap(x, y)` for all $x \in S_{\text{ood}}$ and $y \in S_{\text{in\_db}} \cup S_{\text{wiki\_alias}}$ (when `check_substrings=True`), and zero rare-token collisions (`df <= 2`, `len >= 4`) when `check_rare_tokens=True`.
5. **Return value:** `{"all_clean": True, "n_ood_silence": ..., "domains": ..., "checked_splits": [...], "sha256": ...}`.

---

## 4. Index-Free Provenance Scorer (`K_train = None`, `0 KB`)

### 4.1 Factorized Exact 1-Pass Composed `ΔMLP` Relative Write

To fix the `ccbg/bus_controller.py:693-732` blind spot without adding a second forward pass, observe that inside a single mounted forward pass at layer $\ell \in L_{\text{DB}}$:
- Before `gate_proj`'s hook adds $\Delta g_\ell$, `out` is already the bare $g_{0,\ell} = W_{\ell,\text{gate}} h_\ell$ (`0` extra matmuls).
- Before `up_proj`'s hook adds $\Delta u_\ell$, `out` is already the bare $u_{0,\ell} = W_{\ell,\text{up}} h_\ell$ (`0` extra matmuls).
- Therefore, the exact bare SwiGLU intermediate activation is $a_{0,\ell} = \mathrm{SiLU}(g_{0,\ell}) \odot u_{0,\ell}$ (pure elementwise), and `down_proj` receives $a^{\text{patch}}_\ell = \mathrm{SiLU}(g_{0,\ell}+\Delta g_\ell) \odot (u_{0,\ell}+\Delta u_\ell)$.
- Letting $\Delta a_\ell = a^{\text{patch}}_\ell - a_{0,\ell}$, the **exact local composed MLP perturbation** is:
  $$\Delta y^{\text{local}}_\ell = W_{\ell,\text{down}}\,\Delta a_\ell + \Delta W_{\ell,\text{down}}\, a^{\text{patch}}_\ell, \qquad y^{\text{base, local}}_\ell = y^{\text{patch}}_\ell - \Delta y^{\text{local}}_\ell$$
  $$r_{\ell, t} = \frac{\left\|\Delta y^{\text{local}}_{\ell, t}\right\|_2}{\left\|y^{\text{base, local}}_{\ell, t}\right\|_2 + \varepsilon_{\text{norm}}}, \qquad \varepsilon_{\text{norm}} = 10^{-4}$$
- **Cost & exactness:** For `down_only`, $\Delta a_\ell = 0$ (`0` extra matmuls, reduces identically to legacy `rel_write`). For `gate_up_down`/`up_down`, requires only **1** `F.linear(Δa, W_down)` per DB layer (`5` out of `72` MLP matmuls on a 24-layer model $\approx 4\%$ overhead, strictly **1 forward pass**, zero weight mutation!).

### 4.2 1-Pass Index-Free Gate 2A & Gate 2B (`LocalMidBandEgress`, `0 KB`)

From $\{r_{\ell, t}\}_{\ell \in L_{\text{DB}},\, 0 \le t < T}$ (non-pad tokens), let $\bar{r}_t = \frac{1}{|L_{\text{DB}}|} \sum_{\ell \in L_{\text{DB}}} r_{\ell, t}$ and $\psi(u) = \log(\max(u, 0) + 10^{-4})$:
- **1-Pass Index-Free Gate 2A feature vector** $\phi^{\text{1pass}}_{2A}(x) \in \mathbb{R}^{3 + |L_{\text{DB}}|}$:
  $$\phi^{\text{1pass}}_{2A}(x) = \Bigl[\psi(\bar{r}_{T-1}),\;\; \psi\!\bigl(\max_t \bar{r}_t\bigr),\;\; \psi\!\bigl(\tfrac{1}{T}\textstyle\sum_t \bar{r}_t\bigr),\;\; \psi\!\bigl(\max_t r_{\ell_1, t}\bigr), \dots, \psi\!\bigl(\max_t r_{\ell_{|L|}, t}\bigr)\Bigr]$$
  - `rel_write_last` ($\bar{r}_{T-1}$): decision-token write magnitude.
  - `rel_write_max` ($\max_t \bar{r}_t$): zero-oracle peak write (automatically picks up `ent_pos` without knowing where the entity sits).
  - `rel_write_mean`: sequence-averaged write density.
  - Layer-wise profile $\max_t r_{\ell, t}$: captures the characteristic cross-layer firing signature of `IN_DB` facts vs single-layer OOD noise (`5` scalars on $|L|=5$, regularized with `reg_alpha=2.0`).
- **Gate 2B (unchanged, EOS-masked):** $\phi_{2B}(x) = [\text{vocab\_margin}(x),\; -H_{\text{out}}(x)]$ (`ccbg/splice.py:148-168`).
- **Conjunctive score + CAL-calibrated floor:**
  $$p_{2A}(x) = \begin{cases} p^{\text{LR}}_{2A}(\phi^{\text{1pass}}_{2A}(x)) & \text{if } \max_t \bar{r}_t \ge \tau_{\text{rw\_floor}} \\ \min\bigl(p^{\text{LR}}_{2A}(\phi^{\text{1pass}}_{2A}(x)),\, 0.25\bigr) & \text{otherwise} \end{cases}, \qquad c_{\text{local}}(x) = p_{2A}(x) \cdot p_{2B}(x)$$
  where $\tau_{\text{rw\_floor}}$ is calibrated via `_calibrate_scalar_floor` (`ccbg/bus_controller.py:774-793`) strictly on `CAL` (`cal_qas` vs `cal_null_anchors + known_ent_neg_anchors`, `min_floor=1e-3`).

### 4.3 2-Pass Index-Free Gate 2A (`ccbg/splice.py`, `0 KB`)

When a bare `M_core` pass is available (`CoreOutputCache`), `compute_splice_features` extracts `g_top1` (`line 394`), `delta_kl` (`line 395`), and the factorized composed `rel_write_last`, `rel_write_max`. With `K_train = None`, Gate 2A uses:
$$\phi^{\text{2pass}}_{2A}(x) = \bigl[g_{\text{top1}}(x),\;\; \Delta\mathrm{KL}(x),\;\; \psi(\bar{r}_{T-1}),\;\; \psi(\max_t \bar{r}_t)\bigr]$$
with `g_top1_floor` calibrated via `calibrate_g_top1_floor_on_cal` (`ccbg/splice.py:552-590`) and optional `rel_write_floor`—completely removing the `s_key` dependency (`0 KB`).

### 4.4 Out-of-Template Calibration (`CAL` Only, Zero Leakage)

- **Positives:** `in_db_facts` evaluated strictly on `cal_qas` (`DEFAULT_CAL_FRAMES`, unseen during training and disjoint from `EVAL_FRAMES`).
- **Negatives:** `cal_null_anchors` (`cal_null_entities` × `stored_relations` × `DEFAULT_CAL_FRAMES`) $\cup$ `known_ent_neg_anchors` (`in_db_entities` × `cal_neg_relations` × `DEFAULT_CAL_FRAMES`) $\cup$ `bench["F_cal"]` (Gate 2A only; Gate 2B excludes `F_cal` because pretrained facts are sharp, matching `ccbg/bus_controller.py:829-831`).
- **Operating thresholds:** `tau_c` calibrated on `cal_qas` at `cal_tpr ∈ {0.80, 0.90, 0.95}` via `np.quantile(c_cal_in, 1.0 - target_tpr)`.

### 4.5 Apples-to-Apples Comparison Hooks & Exact `bytes`/`KB` Accounting

Let $L = |L_{\text{DB}}|$, $P = |\mathcal{P}|$ (`3` for `gate_up_down`), $r$ rank, $d$ hidden size, $d_{\text{ff}}$ intermediate size, $N_{\text{ent}}$ unique entities, $N_{\text{facts}}$ facts (`1 KB = 1024 bytes`):

| Component / Key Index | Exact Byte Formula | `Qwen-0.5B` (`d=896, L=5, r=2, N_ent=180`) | `Llama-1B` (`d=2048, L=5, r=2, N_ent=180`) | Scaling at $N_{\text{ent}}=100\text{K}$ (`d=2048`) |
|---|---|---:|---:|---:|
| Adapter weights (fp16) | $2 L P r (d + d_{\text{ff}})$ | `337.50 KB` | `600.00 KB` | $O(1)$ per shard |
| Ingress `PreBandIngressGate` (fp16, folded scaler) | $2 (d + 1)$ | `1.75 KB` | `4.00 KB` | `4.00 KB` ($O(1)$) |
| Index-free `LocalMidBandEgress` (fp16, folded scalers) | $2\bigl((3+L+1) + (2+1) + 2\bigr)$ | `0.03 KB` (`28 B`) | `0.03 KB` (`28 B`) | `0.03 KB` ($O(1)$) |
| **`index_free` (Exp 22, `K_train = None`)** | **`0`** | **`0.00 KB`** | **`0.00 KB`** | **`0.00 KB`** |
| `simhash_1layer_256bit` ($\min L_{\text{DB}}$, 256-bit) | $32 N_{\text{ent}} + 2 d$ | `7.38 KB` (`5.63` keys) | `9.63 KB` (`5.63` keys) | `3,129.0 KB` (`3.06 MB`) |
| `jl64` (5-layer fp16, `ccbg/sharding.py:202`) | $128 L N_{\text{ent}} + 2 L d$ | `121.25 KB` (`112.5` keys) | `132.50 KB` (`112.5` keys) | `62,520 KB` (`61.05 MB`) |
| `jl64_1layer` ($\min L_{\text{DB}}$, fp16) | $128 N_{\text{ent}} + 2 d$ | `24.25 KB` (`22.5` keys) | `26.50 KB` (`22.5` keys) | `12,504 KB` (`12.21 MB`) |
| `sign_1bit` (5-layer packed `uint8`) | $L N_{\text{ent}} \lceil d/8 \rceil + 2 L d$ | `107.19 KB` (`98.44` keys) | `245.00 KB` (`225.0` keys) | `125,020 KB` (`122.1 MB`) |
| `dedup_ent_fp16` (5-layer fp16) | $2 L N_{\text{ent}} d + 2 L d$ | `1,583.75 KB` (`1,575` keys) | `3,620.00 KB` (`3,600` keys) | `1,953 MB` |
| `raw_fp16` (5-layer per-fact, $N_{\text{facts}}=360$) | $2 L N_{\text{facts}} d + 2 L d$ | `3,158.75 KB` (`3,150` keys) | `7,220.00 KB` (`7,200` keys) | `3,906 MB` |

Total parameter-equivalent efficiency (Red-Team Check #9):
$$\text{total\_kb\_fp16} = \frac{\text{bytes}_{\text{weights}} + \text{bytes}_{K} + \text{bytes}_{g_{\text{rel}}} + \text{bytes}_{\text{egress}}}{1024.0}, \qquad \text{ig\_bpp\_total} = \frac{\text{ig\_bits\_total}}{\text{total\_bytes} / 2}$$
Exp 22 logs all five provenance comparators (`index_free_1pass`, `index_free_2pass`, `simhash_1layer_256bit`, `jl64`, `dedup_ent_fp16`) on the **exact same cartridge and eval splits**.

---

## 5. Sharding Compatibility (`ccbg/sharding.py`)

### 5.1 Index-Free `rel_write` Per-Shard Routing: Honest Cost vs. `K_train`

`ShardedCartridgeBank` (`ccbg/sharding.py:628-895`) caches query features in **1 bare forward pass** (`extract_query_cache`) before routing across $K$ shards. Extending this to `K_train = None` gives three index-free routing options with explicit cost trade-offs:

| Routing Mode | Index RAM | Bare Passes | Extra Router Compute per Query Token | Mounted Passes | Best Regime |
|---|---:|---:|---|---:|---|
| `ktrain_top1` (`jl64` / `1bit`) | $O(N_{\text{total}})$ | `1` | $O(N_{\text{total}} \cdot D_{\text{key}})$ scan | `1` | Very large $K$ ($K > 64$), tiny shards |
| **`rel_write_delta_a`** (1-layer $\ell_0$ intermediate $\|\Delta a_{k}\|_2 / \|a_0\|_2$) | **`0 KB`** | `1` | $O\bigl(K \cdot r (d + d_{\text{ff}})\bigr)$ low-rank only (**zero** $d \times d_{\text{ff}}$ dense matmuls; `<0.2%` of 1 pass at $K=16, r=4$) | `1` | General $K \le 128$, large shards ($N_{\text{shard}} \gg r$) |
| **`rel_write_first_layer`** (1-layer $\ell_0$ exact $\|\Delta y^{\text{local}}_{k,\ell_0}\|_2 / \|y_{0,\ell_0}\|_2$) | **`0 KB`** | `1` | $O(K \cdot d \, d_{\text{ff}})$ batched GEMM at 1 layer ($\approx 0.014 K$ of 1 full pass on 24L) | `1` | Highest routing accuracy at $K \le 32$ |
| `rel_write_full_band` (exact $L_{\text{DB}}$ cascade per shard) | **`0 KB`** | `1` | $K \times |L_{\text{DB}}| / N_{\text{layers}}$ band passes ($\approx 0.21 K$ passes) | `1` | Small $K \le 8$ or verification fallback |
| `g_rel_disjoint` $\to$ `rel_write_first_layer` | **`0 KB`** | `1` | Top-$m$ ($m \in \{1,2\}$) shards selected by `PreBandIngressGate` first | `1` | Disjoint-schema shards (Exp 19 Regime 4A) |

**Exact formula for 1-bare-pass index-free shard scoring (`extract_query_cache(..., capture_mlp_base=True)`):**  
During the single bare pass, at $\ell_0 = \min(L_{\text{DB}})$ (where bare $h_{\ell_0}$ is **bit-for-bit identical** to mounted $h_{\ell_0}$!), cache $h_{\ell_0}$, $g_{0,\ell_0} = W_{\text{gate}} h_{\ell_0}$, $u_{0,\ell_0} = W_{\text{up}} h_{\ell_0}$, $a_{0,\ell_0} = \mathrm{SiLU}(g_{0,\ell_0}) \odot u_{0,\ell_0}$, and $\|y_{0,\ell_0}\|_2$. For each shard $k \in \{1, \dots, K\}$ with factors $(A_{k,p}, B_{k,p})$:
$$\Delta g_k = s_k B_{k,\text{gate}}(A_{k,\text{gate}} h_{\ell_0}), \qquad \Delta u_k = s_k B_{k,\text{up}}(A_{k,\text{up}} h_{\ell_0})$$
$$a_k = \mathrm{SiLU}(g_{0,\ell_0} + \Delta g_k) \odot (u_{0,\ell_0} + \Delta u_k), \qquad \Delta a_k = a_k - a_{0,\ell_0}$$
- **`rel_write_delta_a` score:** $s^{\Delta a}_k(x) = \max_t \frac{\|\Delta a_{k,t}\|_2}{\|a_{0,\ell_0,t}\|_2 + \varepsilon_{\text{norm}}}$ (pure low-rank, **0** dense matmuls).
- **`rel_write_first_layer` score:** $\Delta y_k = W_{\ell_0,\text{down}} \Delta a_k + s_k B_{k,\text{down}}(A_{k,\text{down}} a_k)$, $s^{\text{L0}}_k(x) = \max_t \frac{\|\Delta y_{k,t}\|_2}{\|y_{0,\ell_0,t}\|_2 + \varepsilon_{\text{norm}}}$.

**Honest takeaway:** Unlike naive $K$-pass routing, 1-layer cached `rel_write_delta_a` and `rel_write_first_layer` keep total Transformer forward passes at **2** (exact parity with `ktrain_top1`: 1 bare pass + 1 mounted pass, with optional top-2 fallback via `route_with_egress_fallback`), eliminate `K_train` RAM completely (`0 KB`), and trade $O(N_{\text{total}})$ memory/scan for $O(K)$ router math.

### 5.2 OOD-Silenced Additive Mounting (`mount_additive_sum`: $W + \sum_{k=1}^K \Delta W_k$)

Under `mount_additive_sum` (`ccbg/sharding.py:457-498`) across $K$ disjoint-entity shards $E_1, \dots, E_K$, a query mentioning $e \in E_j$ is **in-distribution for shard $j$** and **OOD for every $k \neq j$**. Expanding the composed SwiGLU output of $W + \sum_{k=1}^K \Delta W_k$ on $h(e)$:
$$\mathrm{MLP}_\Sigma(h) = \mathrm{MLP}_{\text{base}}(h) + \Delta\mathrm{MLP}_j(h) + \underbrace{\sum_{k \neq j} \Delta\mathrm{MLP}_k(h)}_{\text{1st-order OOD crosstalk}} + \underbrace{\mathcal{I}_{\text{SiLU}}(h) + \Delta W_{j,\text{down}}\!\sum_{k\neq j}\Delta a_k + \Bigl(\sum_{k\neq j}\Delta W_{k,\text{down}}\Bigr)\Delta a_j}_{\text{2nd-order cross-shard interference}}$$

When each shard $k$ is trained with OOD-silence so $\|\Delta\mathrm{MLP}_k(h(e))\|_2 \le \delta \|y_0\|_2$ (and $\|\Delta g_k\|, \|\Delta u_k\|, \|\Delta a_k\| = O(\delta)$) for $e \notin E_k$ with $\delta \ll 1$:
1. **First-order crosstalk** drops from $O(\sqrt{K-1}\,\rho_{\text{unsilenced}})$ to $O(\sqrt{K-1}\,\delta)$.
2. **SwiGLU bilinear terms** ($\Delta g_j \cdot \Delta u_k$, $\Delta u_j \cdot \Delta g_k$) and $\Delta W_{j,\text{down}} \sum_{k \neq j} \Delta a_k$ vanish at rate $O(\|\Delta_j\| \sqrt{K-1}\,\delta)$.
3. **Residual term $(\sum_{k \neq j} \Delta W_{k,\text{down}}) \Delta a_j$ (honest caveat):** Because $\Delta a_j \neq 0$ on $e \in E_j$, an OOD-silenced shard $k$'s $\Delta W_{k,\text{down}}$ could still project onto $\Delta a_j$ if their rank-$r$ subspaces overlap—however, in $d_{\text{ff}} \in [4864, 11008]$, independent rank-$r$ row spaces have expected overlap $r / d_{\text{ff}} < 10^{-3}$, so this remains negligible until $K r \sim d_{\text{ff}}$.

Consequently, OOD-silenced shards substantially raise the maximum $K$ sustainable under zero-router **1-pass `mount_additive_sum`**.

### 5.3 Calibrating `tau_shard` & Silence Floor Without `K_train`

Reuse `calibrate_tau_shard(cal_in_scores, cal_ood_scores, target_tpr=0.95)` (`ccbg/sharding.py:516-560`) directly on the index-free shard score $s_k(x)$:
- `cal_in_scores`: owning-shard score $s_{k^*(x)}(x)$ over all shards' `cal_qas` (`DEFAULT_CAL_FRAMES`).
- `cal_ood_scores`: **bank-wide maximum** $\max_{k \in \{1..K\}} s_k(x)$ over `cal_null_entities` (explicitly accounting for the $K$-shard extreme-value inflation!).
- **Per-shard Egress silence floor:** Fit each shard $k$'s `LocalMidBandEgress(..., index_free=True)` using `cal_null_anchors` **plus** cross-shard `cal_qas` from shards $j \neq k$ as negatives, calibrating `rel_write_floor_k` to reject both global OOD queries and misrouted sibling-shard queries (enabling clean `allow_top2_fallback=True` recovery).

---

## 6. Concrete File / API Specification for Helium

### 6.1 New Module: `ccbg/ood_silence.py` (exported lazily in `ccbg/__init__.py`)

```python
@dataclass
class OODSilenceConfig:
    weight: float = 0.0                                     # backward-compatible default
    kl_weight: float = 0.0
    kl_direction: Literal["reverse", "forward"] = "reverse"
    batch_size: int = 8
    token_mode: Literal["weighted_all", "ent_and_last", "all_non_pad"] = "weighted_all"
    crit_weight: float = 0.5
    eps: float = 1e-4
    warmup_frac: float = 0.10
    ramp_frac: float = 0.20
    margin_weight: float = 0.0                              # ablation-only
    margin_target: float = 0.10

@dataclass
class OODBaseCache:
    prompts: List[str]
    entities: List[str]
    token_ids: List[List[int]]
    ent_rel_pos: List[int]                                  # unpadded index in [0, T_i - 1]
    db_layers: Tuple[int, ...]
    y0: Dict[int, List[torch.Tensor]]                       # {li: [Tensor(T_i, d) fp16 cpu]}
    y0_denom: Dict[int, List[torch.Tensor]]                 # {li: [Tensor(T_i,) fp32 cpu]}
    log_p0_last: Optional[List[torch.Tensor]] = None        # [Tensor(V,) fp16 cpu] if kl_weight > 0
    eps: float = 1e-4

def ood_ramp_multiplier(
    step: int, total_steps: int, *, warmup_frac: float = 0.10, ramp_frac: float = 0.20
) -> float: ...

@torch.no_grad()
def precompute_ood_base_cache(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str],
    db_layers: Sequence[int],
    *,
    capture_last_log_probs: bool = False,
    special_ids: Sequence[int] = (),
    max_prompt_len: int = 160,
    batch_size: int = 32,
    eps: float = 1e-4,
) -> OODBaseCache: ...

def compute_ood_silence_loss(
    model: nn.Module,
    ood_cache: OODBaseCache,
    sample_indices: Sequence[int],
    *,
    pad_id: int,
    dev: torch.device,
    cfg: OODSilenceConfig,
    in_db_rel_write_mean: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]: ...

@torch.no_grad()
def extract_composed_rel_write(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    eps: float = 1e-4,
    ingress_gate: Optional[PreBandIngressGate] = None,
    apply_ingress_scale: bool = False,
) -> Dict[str, np.ndarray]:
    """Return rel_write_last, rel_write_max, rel_write_mean, rel_write_layer_max (N, |L|),
    rel_write_layer_last (N, |L|) in 1 mounted pass using factorized W_down @ Δa + ΔW_down @ a_patch."""

def audit_ood_silence_zero_overlap(
    snapshot: Dict[str, Any],
    ood_silence_entities: Sequence[Dict[str, Any]],
    *,
    check_substrings: bool = True,
    check_rare_tokens: bool = True,
) -> Dict[str, Any]: ...

def match_ood_silence_distribution(
    candidates: Sequence[Dict[str, Any]],
    in_db_entities: Sequence[Dict[str, Any]],
    tok: Any,
    *,
    target_per_domain: int = 60,
    seed: int = 7,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]: ...

def build_ood_silence_prompts(
    ood_silence_entities: Sequence[Dict[str, Any]],
    domain_to_rels: Dict[str, Sequence[str]],
    *,
    frames: Sequence[Tuple[str, str]] = DEFAULT_TRAIN_FRAMES,
) -> Tuple[List[str], List[str]]: ...

def compute_footprint_accounting(
    *,
    n_params: int,
    d_model: int,
    n_db_layers: int,
    n_ent: int,
    n_facts: int,
    pre_gate_bytes: int = 0,
    egress_bytes: int = 28,
    proj_dim: int = 64,
    simhash_bits: int = 256,
) -> Dict[str, Dict[str, float]]: ...
```

### 6.2 Backward-Compatible Updates to Existing `ccbg/` Modules

1. **`ccbg/operators.py` — `build_value_masked_kl_mlp_db(...)`** (lines `725–1128`):
   - Add optional kwargs with safe defaults:
     - `ood_silence_prompts: Optional[Sequence[str]] = None`
     - `ood_silence_entities: Optional[Sequence[str]] = None`
     - `ood_silence_weight: float = 0.0`
     - `ood_kl_weight: float = 0.0`
     - `ood_kl_direction: str = "reverse"`
     - `ood_batch_size: int = 8`
     - `ood_token_mode: str = "weighted_all"`
     - `ood_warmup_frac: float = 0.10`
     - `ood_ramp_frac: float = 0.20`
     - `store_k_train: bool = True`
   - When `ood_silence_weight > 0.0` or `ood_kl_weight > 0.0`: precompute `OODBaseCache` before step 0, call `compute_ood_silence_loss` scaled by `ood_ramp_multiplier(step, total_steps)` inside the live training hook context, and accumulate gradients before `_clip_grad_norm_multi_device`.
   - When `store_k_train=False`: skip `K_train` capture and store `"K_train": None`, `"index_free": True`, `"k_train_kb": 0.0` in `DBCartridge.metadata`.
   - Additive `DBCartridge.metadata` fields: `"ood_silence_weight"`, `"ood_kl_weight"`, `"ood_kl_direction"`, `"ood_token_mode"`, `"n_ood_silence_prompts"`, `"ood_silence_loss_end"`, `"index_free"`.

2. **`ccbg/bus_controller.py`** (lines `555–845`, `1215–1238`):
   - Fix `None`-guard at `line 603`: `k_raw = cartridge.metadata.get("K_train") or {}` (prevents `TypeError` when `K_train` is explicitly `None`).
   - `extract_local_egress_features(..., use_composed_rel_write: Optional[bool] = None)`:
     - When `use_composed_rel_write` is `True` (or `None` and `cartridge.metadata.get("index_free")` / `not k_raw`), compute factorized exact composed `rel_write_last`, `rel_write_max`, `rel_write_mean`, `rel_write_layer_max` inside the same single forward pass (`line 680-756`). Default `False` for legacy `K_train` cartridges keeps all existing tests bit-for-bit unchanged.
   - `LocalMidBandEgress`:
     - Add optional dataclass fields: `index_free: bool = False`, `rel_write_floor: Optional[float] = None`, `use_log_rel_write: bool = False`, `n_layer_feats: int = 0`.
     - Add `predict_from_features(self, feats: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]` (dispatches seamlessly between legacy `s_key` mode and `index_free` mode).
   - `fit_local_midband_egress(..., index_free: bool = False, use_composed_rel_write: Optional[bool] = None, use_log_rel_write: bool = True)`: fits index-free Gate 2A on $\phi^{\text{1pass}}_{2A}$ + `rel_write_floor` when `index_free=True`.
   - `_resolve_bus_read` (`lines 1215–1238`): call `local_egress.predict_from_features(lf)` when `local_egress.index_free` is `True`.

3. **`ccbg/splice.py`** (lines `290–488`, `616–676`):
   - Fix `None`-guard at `line 316`: `k_raw = cartridge.metadata.get("K_train") or {}`.
   - `compute_splice_features(..., return_composed_rel_write: Optional[bool] = None)`: attaches factorized composed `rel_write_last`/`rel_write_max` into returned dict when `True` or `not k_raw`.
   - `Axis2Gate` & `fit_axis2_gate(..., index_free: bool = False)`: add `index_free: bool = False`, `rel_write_floor: Optional[float] = None`, and `predict_from_features(feats)` so 2-pass Gate 2A operates cleanly on `[g_top1, delta_kl, log_rw_last, log_rw_max]` with `K_train = None`.

4. **`ccbg/sharding.py`** (lines `190–321`, `564–1015`):
   - `build_shard_entry(..., allow_index_free: bool = False)`: allow empty `k_train_*` dicts (`0 B`) when `allow_index_free=True` and `K_train` is `None`/empty (`lines 266–268`).
   - `QueryFeatureCache`: add optional `mlp_l0_g0`, `mlp_l0_u0`, `mlp_l0_y0_norm` fields (default `None`), populated when `extract_query_cache(..., capture_mlp_base=True)`.
   - `ShardedCartridgeBank.score_shards_rel_write(self, model, cache, *, mode="first_layer_local", tau_shard=None) -> Dict[str, Any]`: implements `rel_write_delta_a`, `rel_write_first_layer`, and `rel_write_full_band` routing without `K_train`.
   - Extend `route_with_egress_fallback(..., mode=...)` to accept `"rel_write_delta_a"` and `"rel_write_first_layer"` alongside `KTRAIN_MODES`.

5. **New Scripts (leaving `run_exp17_wikidata_compression.py` unmodified for reproducibility):**
   - `scripts/build_exp22_ood_silence_pool.py` $\to$ builds and audits `data/wikidata_exp22_ood_silence_pool.json` (180 real disjoint long-tail Wikidata entities + SHA-256).
   - `scripts/run_exp22_ood_silence.py` $\to$ runs the OOD-silence sweep (`weight ∈ {0.0, 0.5, 2.0, 5.0, 10.0}`, `kl_weight ∈ {0.0, 0.25}`, `token_mode` ablations, 1-pass & 2-pass index-free vs `simhash_1layer_256bit`/`jl64`/`dedup_ent_fp16`, `WIKI_ALIAS`, `WIKI_MIXED_BUS`, and sharded `mount_additive_sum` + `score_shards_rel_write`).

### 6.3 Required Unit Tests (`tests/test_ood_silence.py`, CPU-only via `_TinyCausalLM`)

1. `test_ood_silence_backward_compat_default_zero`: `ood_silence_weight=0.0` preserves existing `build_value_masked_kl_mlp_db` behavior and metadata keys.
2. `test_composed_swiglu_grad_flow_all_projs_and_attention_purity`: Verify finite nonzero gradients flow into `gate_proj`, `up_proj`, AND `down_proj` `(A, B)` even when `B_down` is frozen at `0` (proving `W_down @ Δa` is live—unlike Exp 17's linear penalty!), and assert zero hooks / `None` grads on all `self_attn` parameters.
3. `test_factorized_1pass_rel_write_matches_2pass_exact`: Verify `extract_composed_rel_write` matches brute-force 2-pass `||MLP_patched(h) - MLP_base(h)||_2 / (||MLP_base(h)||_2 + eps)` to `atol=1e-5` at `min(db_layers)` across `gate_up_down`, `up_down`, and `down_only`.
4. `test_ood_early_stop_matches_full_forward`: Verify `_StopAfterDBBand` (`kl_weight=0.0`) yields identical loss and adapter gradients (`atol=1e-6`) to a full forward pass.
5. `test_ood_kl_3d_reduction_no_T_inflation`: Verify `kl_weight > 0` (`"reverse"` and `"forward"`) returns identical loss on `[B, 1, V]` vs repeated `[B, 8, V]` (Red-Team Check #5) with zero NaNs for `p_base == 0`.
6. `test_ood_ramp_schedule_cold_start`: Verify `ood_ramp_multiplier` is `0.0` during `warmup_frac`, strictly linear over `ramp_frac`, and `1.0` thereafter.
7. `test_zero_restore_diff_train_and_eval`: Assert `max_abs_restore_diff == 0.0` on weights and logits after OOD-silenced training and inference.
8. `test_audit_ood_silence_zero_overlap_all_leakage_modes`: Verify pass on clean disjoint pool and `AssertionError` on (a) QID collision, (b) normalized label collision, (c) `in_db` alias collision, (d) `ood_silence` alias colliding with `ood_entities`, (e) `cal_null_entities` leakage, (f) substring overlap with `wiki_alias_items`, and (g) internal duplicate.
9. `test_index_free_egress_bus_and_splice_with_k_train_none`: End-to-end test with `store_k_train=False` (`metadata["K_train"] is None`) through `extract_local_egress_features`, `fit_local_midband_egress(index_free=True)`, `_resolve_bus_read`, `compute_splice_features`, and `fit_axis2_gate(index_free=True)`.
10. `test_index_free_sharding_routing_and_additive_interference`: Verify `build_shard_entry(allow_index_free=True)` (`0 KB`), `score_shards_rel_write` (`rel_write_delta_a` & `rel_write_first_layer`) routing + `restore_diff == 0.0`, and verify OOD-silenced shards produce lower cross-shard `mount_additive_sum` interference than unsilenced shards on a 2-shard toy setup.
11. `test_footprint_accounting_exact_bytes`: Verify exact byte/KB formulas for `index_free` (`0.00 KB`), `simhash_1layer_256bit`, `jl64`, `sign_1bit`, `dedup_ent_fp16`, and `raw_fp16`.

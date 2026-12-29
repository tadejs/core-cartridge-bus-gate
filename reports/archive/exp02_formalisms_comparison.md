# Experiment 02 — Head-to-Head Formalism Showdown (`Qwen2.5-0.5B-Instruct`)

**Target Band**: `L_DB = [14, 15, 16, 17, 18, 19, 20, 21, 22]` (empirically selected from Exp01).
**Base Metrics**: `F_acc = 0.917`, `R_acc = 0.833`, `C_conf_acc = 1.000`, `C_conf_override = 0.000`, `L_ppl = 77.00`.
**Runtime**: `2427.6s` (CPU `float32`).
**Figures**: [exp02_pareto_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp02_pareto_qwen25_05b.png) | [exp02_f5_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp02_f5_qwen25_05b.png)

---

## 1. Key Selected Results Table

| Family | Config | `F_acc` | `R_acc` | `C_conf` | `ovr` | `ppl×` | Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| Base | Unmodified | 0.917 | 0.833 | 1.000 | 0.000 | 1.00 | Ceiling |
| **$H_0$** | `random kr=0.85` | 0.944 | 0.722 | 1.000 | 0.000 | 1.31 | Fails to drop `F` |
| **$H_0$** | `random kr=0.35` | 0.806 | 0.278 | 0.889 | 0.111 | 5.76 | Destroys `R` and fluency |
| **$H_0$** | `magnitude kr=0.85` | 0.472 | 0.556 | 0.944 | 0.056 | **15.10** | Catastrophic fluency loss |
| **$H_0$** | `L_only kr=0.85` *(best $H_0$)* | 0.833 | 0.639 | 0.972 | 0.028 | 1.23 | Loses −19.4 pts `R` |
| **$H_0$** | `L_only kr=0.50` | **0.917** | 0.472 | 0.944 | 0.056 | 2.15 | **Anti-Squeezed-Orange:** drops `R`, keeps `F`! |
| **$F_1$** | `mlp_damp s=0.50` | 0.917 | 0.556 | **0.972** | 0.028 | 1.37 | Mild `C_conf` impact |
| **$F_1$** | `mlp_damp s=0.25` | 0.694 | 0.333 | **0.944** | 0.056 | 3.78 | Still holds `C_conf` |
| **$F_1$ (ctrl)** | `attn_damp s=0.50` | 0.833 | 0.556 | **0.778** | **0.222** | 1.15 | Attention Purity confirmed |
| **$F_1$ (ctrl)** | `attn_damp s=0.25` | 0.694 | 0.556 | **0.417** | **0.583** | 1.86 | Crashes in-context binding |
| **$F_2$** | `l2_b1.2 kr=0.85` *(best Core)* | 0.861 | **0.833** | **1.000** | **0.000** | **1.20** | **+19.4 pts `R` vs best $H_0$; 100% `R` kept!** |
| **$F_2$** | `pull_b1.2 kr=0.85` | 0.833 | 0.722 | 1.000 | 0.000 | 1.20 | +8.3 pts `R` vs `L_only` at same `F` |
| **$F_2$** | `pull_b1.2 kr=0.70` | 0.889 | 0.667 | 1.000 | 0.000 | 1.62 | +19.5 pts `R` vs `L_only kr=0.70` |
| **$F_2$** | `loud_b1.2 kr=0.85` | 0.861 | 0.750 | 1.000 | 0.000 | 1.22 | Slightly below `l2` at `kr=0.85` |
| **$F_2$** | `pull+refit kr=0.85` | 0.639 | 0.417 | 0.667 | 0.333 | **93.20** | Severe overfit (`N=48 ≪ d_ff=4864`) |
| **$F_3$** | `ged_erase k=16` | 0.889 | **0.778** | **1.000** | **0.000** | **1.05** | Cleanest gentle perturbation |
| **$F_3$** | `diff_erase k=128` | 0.833 | 0.611 | 0.944 | 0.056 | 1.33 | Surgical but weak `F` drop |
| **$F_3$ (ctrl)** | `keep_proj k=16` | 0.583 | 0.444 | 0.583 | 0.417 | **115.60** | **Address-vs-Contents collapse confirmed!** |
| **$F_4$** | `hyb kr=0.80 k=32 a=0.8` | 0.806 | 0.583 | 0.972 | 0.028 | 1.48 | Clean `C_conf` retention |
| **$F_4$** | `hyb kr=0.55 k=32 a=1.0` | **0.583** | 0.389 | **0.972** | 0.028 | 3.13 | Cuts `F` by −33 pts, keeps `C_conf=0.972` |

---

## 2. Formalism $F_5$ — Library of Circuits & System-1 Extreme Sparsity

### `F5a` Specialist Diagonal (`kr = 0.30` on `L_DB`)

| Carved Circuit | `R_arith` | `R_logic` | `F_facts` | `ppl×` |
|---|---:|---:|---:|---:|
| `Arith_only` | **0.500** | 0.545 | 0.778 | 5.13 |
| `Logic_only` | 0.250 | **0.545** | 0.750 | 5.14 |
| `F_only` | 0.375 | 0.500 | **0.861** | 4.39 |
| `L_only` | **0.000** | 0.455 | 0.778 | 3.45 |
| `Arith+Logic` | 0.125 | 0.500 | 0.806 | 5.35 |

- **Real diagonal signal on `Arith` and `F`**: `Arith_only` retains **`0.500`** arithmetic vs **`0.000`** for `L_only` and `0.250` for `Logic_only`; `F_only` retains **`0.861`** facts vs `0.750–0.778` for others.
- **No clean superadditive merge at `kr=0.30` in dense 0.5B**: `Arith+Logic` dropped `R_arith` back to `0.125` (competition for the same heavily superposed channels in a small dense MLP!).

### `F5b` System-1 Extreme Sparsity (All 24 Layers MLP Pruned)

| MLP Deleted | `pullback` (`ppl×`) | `loudness` (`ppl×`) | `random` (`ppl×`) |
|---:|---:|---:|---:|
| `80.0%` | 0.318 (`1577×`) | 0.318 (`863×`) | 0.364 (`7025×`) |
| `90.0%` | **0.500** (`1271×`) | 0.227 (`2543×`) | 0.273 (`8012×`) |
| `95.0%` | 0.318 (`2477×`) | 0.364 (`2935×`) | 0.455 (`10654×`) |
| `98.0%` | 0.409 (`6384×`) | 0.273 (`5604×`) | 0.364 (`9623×`) |

- **Clear dense-vs-MoE boundary condition!** On `Qwen2.5-0.5B-Instruct` (dense, `494M`), **every** method collapses `ppl×` to `863×–10654×` and accuracy to near-chance (`0.23–0.50`) at 80–98% all-layer MLP deletion — even though `pullback` preserves **4–6× lower perplexity** than `random` (`1271×` vs `8012×` at 90% cut!). Unlike a sparse 35B MoE (`Cale_Experimentation`), a 0.5B dense MLP does not have 90–99.5% redundant specialist capacity to delete without refitting.

---

## 3. Verdicts So Far & Why `F` Is Stickier Than `R` in Dense 0.5B

1. **Validated**:
   - **$H_0$ Squeezed Orange direction falsified**: `L_only` destroys `R` (`−39 pts`) while keeping `F` (`0.83–0.92`).
   - **$F_1$ Attention Purity Law**: Attention damping on `L14–22` destroys `C_conf` (`1.00 → 0.42`), MLP damping does not (`0.94–0.97`).
   - **$F_2$ beats $H_0$**: At matched `F≈0.86`, `F2 l2_b1.2 kr=0.85` retains **`R=0.833`** (`+19.4 pts` over best $H_0$, **`+36.1 pts`** over `L_only kr=0.70`).
   - **$F_3$ Address vs. Contents**: Naive `keep_proj` explodes (`ppl×=115.6`), orthogonal `db_erase` stays smooth (`ppl×=1.05–1.33`).
   - **Cale's Overfitting Law**: Closed-form `W_down` refit on `N=48` tokens severely overfits (`ppl×=70–93`).
2. **Honest Limitation (Superposition Floor in Dense 0.5B)**:
   - None of the zero-SGD `L14–22` edits erased `F` sharply (`<0.50`) while keeping `R > 0.75` and `ppl× < 2.5`. At `F=0.583`, `R` fell to `0.389` (`ppl×=3.13`), while `C_conf` stayed rock-solid at **`0.972`**!
   - This directly separates **two distinct capabilities**:
     - *In-context reasoning (`C_conf`)* decouples sharply from `F` (**`C_conf=0.972` at `F=0.583`!**).
     - *Parametric symbolic reasoning (`R`, e.g., arithmetic/syllogisms)* shares heavy dense MLP capacity with `F` in a 0.5B model.
3. **Next**: Test **Part (2)** in Exp03 — isolate `M_core` (`F2 l2_b1.2 kr=0.85`) and transplant World A / World B atomic DB cartridges (`T1 kv_ridge` zero-SGD + `T2 mlp_db_cartridge`) with **hot-swap** and **Core-ablated negative control**.

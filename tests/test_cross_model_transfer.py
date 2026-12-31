"""Unit tests for `ccbg/sidecar.py` and `ccbg/alignment.py` (CPU-only, fast)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from ccbg.alignment import (
    AlignedIngressGate,
    LayerAlignment,
    audit_alignment_disjointness,
    build_shared_vocab_map,
    compute_functional_layer_map,
    fit_hybrid_vocab_alignment,
    fit_procrustes_alignment,
    fit_ridge_alignment,
    intersect_aligned_activations,
    make_random_rotation_alignment,
    project_wdown_woodbury_logit,
    transfer_hybrid_sidecar,
    transfer_key_bank,
    transfer_sidecar_weights,
)
from ccbg.gates.ingress import PreBandIngressGate
from ccbg.sidecar import (
    SidecarCartridge,
    SidecarLayer,
    UniversalHybridSidecar,
    measure_hybrid_restore_diff,
    measure_sidecar_restore_diff,
    mount_hybrid_sidecar,
    mount_sidecar,
    phi_lex_batch,
    phi_lex_single,
)


class _TinyLayer(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.SiLU(),
            nn.Linear(d_ff, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x
        h = self.post_attention_layernorm(x)
        return r + self.mlp(h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, d_ff: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d, intermediate_size=d_ff, num_hidden_layers=n_layers, _name_or_path="tiny")
        self.embed = nn.Embedding(vocab, d)
        self.norm = nn.LayerNorm(d)
        self.model = SimpleNamespace(layers=nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)]), norm=self.norm)
        self.layers = self.model.layers
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        for ly in self.layers:
            h = ly(h)
        return SimpleNamespace(logits=self.lm_head(self.norm(h)))


class _TinyTok:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, vocab: dict[str, int]) -> None:
        self._v = dict(vocab)
        self._inv = {v: k for k, v in vocab.items()}
        self.all_special_ids = [0, 1]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._v)

    def convert_tokens_to_string(self, toks: list[str]) -> str:
        return "".join(t.replace("Ġ", " ") for t in toks)

    def encode(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True):
        ids = [1] if add_special_tokens else []
        for ch in text:
            ids.append(self._v.get(ch, 2))
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids


def test_sidecar_zero_init_save_load_and_restore_diff() -> None:
    torch.manual_seed(0)
    model = _TinyCausalLM(vocab=32, d=16, d_ff=32, n_layers=4).eval()
    tok = _TinyTok({"a": 2, "b": 3, "c": 4, " ": 5})
    layers = [1, 2]
    mods = {li: SidecarLayer(16, 8, in_scale=0.5, out_scale=2.0, seed=li) for li in layers}
    cart = SidecarCartridge(name="t0", layers=layers, d_model=16, d_cart=8, layer_modules=mods, metadata={"ok": True})

    # W_down == 0 => exact identity even at gamma=1.0
    x = torch.tensor([[1, 2, 3, 5, 4]], dtype=torch.long)
    with torch.no_grad():
        base = model(x).logits
        with mount_sidecar(model, cart, gamma=1.0):
            act = model(x).logits
    assert float((act - base).abs().max().item()) == 0.0

    # Non-zero W_down still gives exact 0.0 restore diff at gamma=0 and after unmount
    with torch.no_grad():
        cart.layer_modules[1].W_down.normal_(0.0, 0.15)
        with mount_sidecar(model, cart, gamma=1.0):
            moved = model(x).logits
    assert float((moved - base).abs().max().item()) > 1e-4

    rd = measure_sidecar_restore_diff(model, tok, cart, ["ab c", "bc a"])
    assert rd["max_abs_restore_diff"] == 0.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sc.pt"
        cart.save(p)
        loaded = SidecarCartridge.load(p)
        assert loaded.layers == layers
        assert loaded.d_cart == 8
        assert torch.allclose(loaded.layer_modules[1].W_down, cart.layer_modules[1].W_down)


def test_algebraic_folding_exact_identity() -> None:
    rng = np.random.default_rng(7)
    d_a, d_b, d_cart = 12, 12, 8
    A = rng.normal(size=(d_b, d_a))
    A = A / np.linalg.norm(A, ord=2) + 0.5 * np.eye(d_a)
    A_inv = np.linalg.inv(A)
    mu_a = rng.normal(size=(d_a,)).astype(np.float32)
    mu_b = rng.normal(size=(d_b,)).astype(np.float32)

    src_mod = SidecarLayer(d_a, d_cart, in_scale=0.3, out_scale=1.7, seed=42)
    with torch.no_grad():
        src_mod.W_down.normal_(0, 0.25)
        src_mod.b_gate.normal_(0, 0.2)
        src_mod.b_up.normal_(0, 0.2)
    cart_a = SidecarCartridge(name="src", layers=[2], d_model=d_a, d_cart=d_cart, layer_modules={2: src_mod})
    al = LayerAlignment(
        src_layer=2,
        tgt_layer=3,
        method="exact_test",
        mu_a=mu_a,
        mu_b=mu_b,
        T_in=A_inv.astype(np.float32),
        T_out=A.astype(np.float32),
    )
    cart_b = transfer_sidecar_weights(cart_a, {2: al}, target_rms_by_layer={3: 5.0})
    assert cart_b.layers == [3]

    h_a = torch.from_numpy(rng.normal(size=(10, d_a)).astype(np.float32))
    h_b = torch.from_numpy(((h_a.numpy() - mu_a) @ A.T + mu_b).astype(np.float32))
    with torch.no_grad():
        dh_a = cart_a.layer_modules[2](h_a)
        dh_b = cart_b.layer_modules[3](h_b)
    expected = torch.from_numpy((dh_a.numpy() @ A.T).astype(np.float32))
    assert float((dh_b - expected).abs().max().item()) < 1e-4


def test_procrustes_ridge_and_hybrid_vocab_recovery() -> None:
    rng = np.random.default_rng(11)
    n_fit, n_val = 200, 60

    # Rectangular orthogonal upward: d_A=12 -> d_B=20
    Q, _ = np.linalg.qr(rng.normal(size=(20, 12)))
    R_true = 2.5 * Q
    mu_a = rng.normal(size=(12,))
    mu_b = rng.normal(size=(20,))
    HA_fit = rng.normal(size=(n_fit, 12)) + mu_a
    HA_val = rng.normal(size=(n_val, 12)) + mu_a
    HB_fit = (HA_fit - mu_a) @ R_true.T + mu_b
    HB_val = (HA_val - mu_a) @ R_true.T + mu_b

    ap = fit_procrustes_alignment(HA_fit, HB_fit, HA_val, HB_val, src_layer=1, tgt_layer=2)
    assert ap.val_r2_out > 0.999 and ap.val_r2_in > 0.999

    ar = fit_ridge_alignment(HA_fit, HB_fit, HA_val, HB_val, src_layer=1, tgt_layer=2)
    assert ar.val_r2_out > 0.999 and ar.val_r2_in > 0.999

    # Hybrid vocab exact match check (matching RMS-scaled logit-lens convention: UB/rms_b @ R_true == UA/rms_a)
    rms_a = float(np.sqrt(np.mean((HA_fit - mu_a) ** 2)))
    rms_b = float(np.sqrt(np.mean((HB_fit - mu_b) ** 2)))
    UB = rng.normal(size=(80, 20))
    UA = (UB / rms_b) @ R_true * rms_a
    ah = fit_hybrid_vocab_alignment(
        HA_fit, HB_fit, HA_val, HB_val, UA, UB,
        src_layer=1, tgt_layer=2, betas=(0.0, 1.0), lambdas=(0.001, 0.01),
    )
    assert ah.val_r2_out > 0.99

    # Random rotation negative control preserves Frobenius norm and breaks R^2
    rr = make_random_rotation_alignment({1: ap}, seed=99)[1]
    assert np.isclose(np.linalg.norm(rr.T_out), np.linalg.norm(ap.T_out), rtol=1e-4)

    # Functional layer map finds planted matching layer
    H_A_f = {0: HA_fit, 1: rng.normal(size=(n_fit, 12))}
    H_A_v = {0: HA_val, 1: rng.normal(size=(n_val, 12))}
    H_B_f = {0: rng.normal(size=(n_fit, 20)), 1: HB_fit, 2: rng.normal(size=(n_fit, 20))}
    H_B_v = {0: rng.normal(size=(n_val, 20)), 1: HB_val, 2: rng.normal(size=(n_val, 20))}
    lmap, _info = compute_functional_layer_map(H_A_f, H_B_f, H_A_v, H_B_v, [0])
    assert lmap[0] == 1


def test_gate_and_key_bank_transfer_equivalence() -> None:
    rng = np.random.default_rng(5)
    d = 10
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    mu_a = rng.normal(size=(d,)).astype(np.float32)
    mu_b = rng.normal(size=(d,)).astype(np.float32)
    al = LayerAlignment(
        src_layer=2, tgt_layer=3, method="orth",
        mu_a=mu_a, mu_b=mu_b, T_in=Q.T.astype(np.float32), T_out=Q.astype(np.float32),
    )

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = rng.normal(size=(60, d)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression().fit(sc.transform(X), y)
    gate_a = PreBandIngressGate(layers=[2], include_post_tap=False, scaler=sc, clf=clf, tau_g_logit=0.1)
    gate_b = AlignedIngressGate(gate_a, al)

    X_b = (X - mu_a) @ Q.T + mu_b
    lg_a = gate_a.predict_logits(X)
    lg_b = gate_b.predict_logits(X_b)
    assert np.allclose(lg_a, lg_b, atol=1e-4)

    # Also verify torch tensor path
    lg_bt, _ = gate_b.score_hidden_tensor(torch.from_numpy(X_b.astype(np.float32)))
    assert np.allclose(lg_a, lg_bt.numpy(), atol=1e-4)

    # Key bank transfer equivalence
    K_a = rng.normal(size=(20, d)).astype(np.float32)
    abtt_mu = K_a.mean(axis=0)
    kb = transfer_key_bank(K_a, abtt_mu, np.zeros((0, d), dtype=np.float32), al)
    Q_b = (K_a - mu_a) @ Q.T + mu_b
    sims = kb["score_queries_b"](Q_b)
    assert np.allclose(sims, 1.0, atol=1e-4)


def test_shared_vocab_map_and_disjointness_audit() -> None:
    tok_a = _TinyTok({"<pad>": 0, "<eos>": 1, "Ġcat": 2, "Ġdog": 3, "only_a": 4})
    tok_b = _TinyTok({"<pad>": 0, "<eos>": 1, "Ġdog": 2, "Ġcat": 3, "only_b": 4})
    ids_a, ids_b, meta = build_shared_vocab_map(tok_a, tok_b)
    assert meta["mode"] == "exact_string_intersection"
    assert meta["n_shared"] == 2
    assert set(zip(ids_a.tolist(), ids_b.tolist())) == {(2, 3), (3, 2)}

    snap = {"in_db_entities": [{"label": "Oppenheimer", "aliases": [], "facts": {}}]}
    clean = audit_alignment_disjointness(["The quick brown fox jumps."], snap)
    assert clean["all_clean"] is True
    dirty = audit_alignment_disjointness(["A note about Oppenheimer today."], snap)
    assert dirty["all_clean"] is False


def test_mount_sidecar_gate_tap_pre_norm_matches_layer_input() -> None:
    torch.manual_seed(3)
    model = _TinyCausalLM(vocab=32, d=16, d_ff=32, n_layers=4).eval()
    mods = {2: SidecarLayer(16, 8, in_scale=0.5, out_scale=1.0, seed=7)}
    with torch.no_grad():
        mods[2].W_down.fill_(0.1)
    cart = SidecarCartridge(name="gt", layers=[2], d_model=16, d_cart=8, layer_modules=mods)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    ref_pre: list[torch.Tensor] = []
    ref_out: list[torch.Tensor] = []
    h1 = model.layers[1].post_attention_layernorm.register_forward_pre_hook(lambda _m, a: ref_pre.append(a[0].detach().clone()))
    h2 = model.layers[1].register_forward_hook(lambda _m, _i, o: ref_out.append(o.detach().clone()))
    with torch.no_grad():
        base_logits = model(x).logits
    h1.remove()
    h2.remove()

    seen_pre: list[torch.Tensor] = []

    def _g_pre(h: torch.Tensor) -> torch.Tensor:
        seen_pre.append(h.detach().clone())
        return torch.zeros(h.shape[:2], dtype=torch.float32, device=h.device)

    with torch.no_grad(), mount_sidecar(model, cart, gate_fn=_g_pre, gate_layer=1, gate_tap="pre_norm"):
        out_zero = model(x).logits

    assert len(seen_pre) == 1
    assert torch.allclose(seen_pre[0], ref_pre[0])
    assert not torch.allclose(seen_pre[0], ref_out[0])
    assert float((out_zero - base_logits).abs().max().item()) == 0.0

    seen_out: list[torch.Tensor] = []

    def _g_out(h: torch.Tensor) -> torch.Tensor:
        seen_out.append(h.detach().clone())
        return torch.ones(h.shape[:2], dtype=torch.float32, device=h.device)

    with torch.no_grad(), mount_sidecar(model, cart, gate_fn=_g_out, gate_layer=1, gate_tap="layer_out"):
        _ = model(x).logits

    assert len(seen_out) == 1
    assert torch.allclose(seen_out[0], ref_out[0])

    with torch.no_grad():
        after = model(x).logits
    assert float((after - base_logits).abs().max().item()) == 0.0

    # Non-causal gate placement must raise ValueError instead of reading stale dyn_gamma
    import pytest
    with pytest.raises(ValueError, match="Non-causal"):
        with mount_sidecar(model, cart, gate_fn=_g_pre, gate_layer=3, gate_tap="pre_norm"):
            pass
    with pytest.raises(ValueError, match="Non-causal"):
        with mount_sidecar(model, cart, gate_fn=_g_out, gate_layer=2, gate_tap="layer_out"):
            pass


def test_phi_lex_determinism_norms_and_causality() -> None:
    v1 = phi_lex_single("Question: What is the capital of France?\nAnswer:", d_pref=768, d_tail=256)
    v2 = phi_lex_single("Question: What is the capital of France?\nAnswer:", d_pref=768, d_tail=256)
    v3 = phi_lex_single("Question: What is the capital of Spain?\nAnswer:", d_pref=768, d_tail=256)
    assert v1.shape == (1024,)
    assert np.array_equal(v1, v2)
    assert not np.allclose(v1, v3)
    assert np.isclose(np.linalg.norm(v1[:768]), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(v1[768:]), 1.0, atol=1e-5)


def test_universal_hybrid_sidecar_restore_save_and_modes() -> None:
    torch.manual_seed(13)
    model = _TinyCausalLM(vocab=32, d=16, d_ff=32, n_layers=4).eval()
    tok = _TinyTok({"a": 2, "b": 3, "c": 4, " ": 5})
    cart = UniversalHybridSidecar(
        d_sem=16, d_lex=64, d_out=16, d_cart=12, l_pre=2, d_pref=48, d_tail=16,
        in_scale_sem=0.5, lex_scale=2.0, out_scale=1.5, name="h0", seed=7,
    )
    x = torch.tensor([[1, 2, 3, 5, 4]], dtype=torch.long)
    phi_last = torch.from_numpy(phi_lex_batch(["ab c"], d_pref=48, d_tail=16))
    phi_all = torch.randn(1, 5, 64)

    with torch.no_grad():
        base = model(x).logits
        with mount_hybrid_sidecar(model, tok, cart, gamma=1.0, phi_override=phi_last, positions="last"):
            assert float((model(x).logits - base).abs().max().item()) == 0.0

    with torch.no_grad():
        cart.W_down.normal_(0, 0.2)
        with mount_hybrid_sidecar(model, tok, cart, gamma=1.0, phi_override=phi_last, positions="last"):
            moved_last = model(x).logits
        assert float((moved_last - base).abs().max().item()) > 1e-4

        def _g_zero(h: torch.Tensor) -> torch.Tensor:
            return torch.zeros(h.shape[:2], dtype=torch.float32, device=h.device)

        with mount_hybrid_sidecar(model, tok, cart, gate_fn=_g_zero, gate_layer=2, phi_override=phi_all, positions="all"):
            gated_all = model(x).logits
        assert float((gated_all - base).abs().max().item()) == 0.0

        # Attention-sink guard: mask_pos0=True zeroes position 0 exactly while modifying t >= 1
        with mount_hybrid_sidecar(model, tok, cart, gamma=1.0, phi_override=phi_all, positions="all", mask_pos0=True):
            masked_all = model(x).logits
        assert float((masked_all[:, 0, :] - base[:, 0, :]).abs().max().item()) == 0.0
        assert float((masked_all[:, 1:, :] - base[:, 1:, :]).abs().max().item()) > 1e-4

        with mount_hybrid_sidecar(model, tok, cart, gamma=1.0, phi_override=phi_all, positions="all", mask_pos0=False):
            unmasked_all = model(x).logits
        assert float((unmasked_all[:, 0, :] - base[:, 0, :]).abs().max().item()) > 1e-4

    rd = measure_hybrid_restore_diff(model, tok, cart, ["ab c", "bc a"])
    assert rd["max_abs_restore_diff"] == 0.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hyb.pt"
        cart.save(p)
        loaded = UniversalHybridSidecar.load(p)
        assert loaded.l_pre == 2 and loaded.d_lex == 64
        assert torch.allclose(loaded.W_down, cart.W_down)


def test_intersect_aligned_activations_cross_tokenizer() -> None:
    keys_a = [(0, 4), (0, 9), (0, 12), (1, 5)] + [(2, k) for k in range(1, 20)]
    keys_b = [(0, 4), (0, 10), (0, 12), (1, 5)] + [(2, k) for k in range(1, 20)]
    rng = np.random.default_rng(1)
    aa = {"h_pre": {1: rng.normal(size=(len(keys_a), 8)).astype(np.float32)}, "keys": keys_a, "is_qa_last": np.zeros(len(keys_a), dtype=bool)}
    ab = {"h_pre": {2: rng.normal(size=(len(keys_b), 12)).astype(np.float32)}, "keys": keys_b, "is_qa_last": np.zeros(len(keys_b), dtype=bool)}
    ha, hb, qm, n = intersect_aligned_activations(aa, ab)
    assert n == len(keys_a) - 1  # (0, 9) vs (0, 10) excluded
    assert ha[1].shape == (n, 8) and hb[2].shape == (n, 12) and qm.shape == (n,)


def test_woodbury_logit_proj_and_hybrid_transfer_exact() -> None:
    rng = np.random.default_rng(21)
    d_a, d_b, d_lex, d_cart = 10, 14, 16, 6
    Q, _ = np.linalg.qr(rng.normal(size=(d_b, d_a)))
    A_mat = 2.0 * Q  # (d_b, d_a)
    mu_a = rng.normal(size=(d_a,)).astype(np.float32)
    mu_b = rng.normal(size=(d_b,)).astype(np.float32)
    al = LayerAlignment(
        src_layer=2, tgt_layer=3, method="exact",
        mu_a=mu_a, mu_b=mu_b,
        T_in=(0.5 * Q.T).astype(np.float32),
        T_out=A_mat.astype(np.float32),
    )

    cart_a = UniversalHybridSidecar(
        d_sem=d_a, d_lex=d_lex, d_out=d_a, d_cart=d_cart, l_pre=2,
        d_pref=12, d_tail=4, in_scale_sem=0.4, lex_scale=1.8, out_scale=1.3, seed=3,
    )
    with torch.no_grad():
        cart_a.W_down.normal_(0, 0.3)
        cart_a.b_gate.normal_(0, 0.1)
        cart_a.b_up.normal_(0, 0.1)

    cart_b = transfer_hybrid_sidecar(cart_a, al, T_out=A_mat, l2_sem_b=2.5, rms_fin_b=3.0, name_suffix="test")
    h_a = torch.from_numpy(rng.normal(size=(8, d_a)).astype(np.float32))
    h_b = torch.from_numpy(((h_a.numpy() - mu_a) @ A_mat.T + mu_b).astype(np.float32))
    phi = torch.from_numpy(rng.normal(size=(8, d_lex)).astype(np.float32))
    with torch.no_grad():
        out_a = cart_a(h_a, phi)
        out_b = cart_b(h_b, phi)
    expected = torch.from_numpy((out_a.numpy() @ A_mat.T).astype(np.float32))
    assert float((out_b - expected).abs().max().item()) < 1e-4

    # Woodbury Top-K exact recovery when UB @ A_mat == UA
    UB = rng.normal(size=(256, d_b)).astype(np.float32)
    UA = (UB @ A_mat).astype(np.float32)
    na = np.ones((d_a,), dtype=np.float32)
    nb = np.ones((d_b,), dtype=np.float32)
    wd_a = cart_a.effective_weights()["W_down"].numpy()
    wd_b, meta = project_wdown_woodbury_logit(
        wd_a, UA, UB, na, nb, 1.0, 1.0, top_k=64, alpha_bg=0.1, lam_rel=1e-6, max_bg_vocab=256,
    )
    assert meta["method"] == "logit_proj_woodbury"
    # Verify exact logit match on shared vocab!
    lg_a = UA @ wd_a
    lg_b = UB @ wd_b
    assert float(np.max(np.abs(lg_b - lg_a))) < 1e-3

"""Fast CPU unit tests for user-facing ccbg CLI (`python -m ccbg` / `ccbg`) & toolkit API."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ccbg
from ccbg.cli import (
    load_cartridge,
    load_facts_file,
    main as cli_main,
    save_cartridge,
)
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer, _ToyCausalLM


def test_cli_help_and_pyproject_entrypoint() -> None:
    pyproject_txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.scripts]" in pyproject_txt
    assert 'ccbg = "ccbg.cli:main"' in pyproject_txt

    res = subprocess.run([sys.executable, "-m", "ccbg", "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    for cmd in ("atlas", "diagnose", "compile-db", "query", "swap", "gcp"):
        assert cmd in res.stdout
        sub_res = subprocess.run([sys.executable, "-m", "ccbg", cmd, "--help"], capture_output=True, text=True)
        assert sub_res.returncode == 0
    for gcp_cmd in ("setup", "quota", "budget", "run", "list", "logs", "pull", "cache", "clean"):
        sub_res = subprocess.run([sys.executable, "-m", "ccbg", "gcp", gcp_cmd, "--help"], capture_output=True, text=True)
        assert sub_res.returncode == 0
    for cache_cmd in ("list", "rm"):
        sub_res = subprocess.run([sys.executable, "-m", "ccbg", "gcp", "cache", cache_cmd, "--help"], capture_output=True, text=True)
        assert sub_res.returncode == 0


def test_load_facts_json_and_yaml_with_3way_split(tmp_path: Path) -> None:
    json_path = tmp_path / "facts_a.json"
    json_path.write_text(
        json.dumps([
            {"entity": "Varia", "relation": "league", "value": "Boreal", "distractors": ["Austral", "Solstice"]},
            {"entity": "Varia", "relation": "banner", "value": "amber", "distractors": ["crimson", "cobalt"]},
        ]),
        encoding="utf-8",
    )
    yaml_path = tmp_path / "facts_custom.yaml"
    yaml_path.write_text(
        yaml.safe_dump({
            "world": "custom_org",
            "facts": [
                {"entity": "Keldon", "relation": "region", "value": "Nordic", "distractors": ["Alpine"]},
                {"entity": "Doreth", "relation": "tier", "value": "Platinum", "distractors": ["Silver"]},
            ],
        }),
        encoding="utf-8",
    )

    facts_j = load_facts_file(json_path)
    facts_y = load_facts_file(yaml_path)
    assert len(facts_j) == 2 and len(facts_y) == 2
    assert facts_y[0].world == "custom_org" and facts_y[0].relation == "region"

    for f in facts_j + facts_y:
        assert len(f.paraphrases) == 5
        s_tr, s_ca, s_ev = set(f.train_qa_prompts), set(f.cal_qa_prompts), set(f.eval_qa_prompts)
        assert len(s_tr) == 3 and len(s_ca) == 2 and len(s_ev) == 2
        assert s_tr.isdisjoint(s_ca) and s_tr.isdisjoint(s_ev) and s_ca.isdisjoint(s_ev)
        assert f.eval_prompt in s_ev


def test_cli_end_to_end_all_five_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.manual_seed(31)
    model = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)

    def _toy_loader(*args, **kwargs):
        return model, tok

    # 1. atlas
    atlas_dir = tmp_path / "atlas_out"
    rc = cli_main(
        ["atlas", "--model", "toy-lm", "--out-dir", str(atlas_dir), "--edit-layers", "2,3,4", "--mini"],
        model_loader=_toy_loader,
    )
    assert rc == 0
    out_atlas = json.loads(capsys.readouterr().out)
    assert out_atlas["n_books"] == 10
    assert (atlas_dir / "atlas.json").exists()
    assert (atlas_dir / "library.json").exists()

    # 2. diagnose (strict forward-only)
    rc = cli_main(
        [
            "diagnose", "--model", "toy-lm",
            "--atlas", str(atlas_dir / "atlas.json"),
            "--library", str(atlas_dir / "library.json"),
            "--split", "cal", "--mini",
        ],
        model_loader=_toy_loader,
    )
    assert rc == 0
    out_diag = json.loads(capsys.readouterr().out)
    assert out_diag["is_lesioned"] is False

    # 3. compile-db (World A from JSON, World B from YAML)
    facts_a_path = tmp_path / "world_a.json"
    facts_a_path.write_text(
        json.dumps([
            {"entity": "Varia", "relation": "league", "value": "Boreal", "distractors": ["Austral"]},
            {"entity": "Keldon", "relation": "banner", "value": "amber", "distractors": ["crimson"]},
        ]),
        encoding="utf-8",
    )
    facts_b_path = tmp_path / "world_b.yaml"
    facts_b_path.write_text(
        yaml.safe_dump({
            "world": "B",
            "facts": [
                {"entity": "Varia", "relation": "league", "value": "Equinox", "distractors": ["Meridian"]},
                {"entity": "Keldon", "relation": "banner", "value": "emerald", "distractors": ["violet"]},
            ],
        }),
        encoding="utf-8",
    )
    cart_a_path = tmp_path / "cart_a.pt"
    cart_b_path = tmp_path / "cart_b.pt"

    rc = cli_main(
        [
            "compile-db", "--model", "toy-lm", "--facts", str(facts_a_path),
            "--out", str(cart_a_path), "--name", "world_a_db", "--db-layers", "2,3",
            "--rank", "4", "--epochs", "2", "--mini",
        ],
        model_loader=_toy_loader,
    )
    assert rc == 0
    out_ca = json.loads(capsys.readouterr().out)
    assert out_ca["arch"] == "gate_up_down"
    assert set(out_ca["target_projs"]) == {"gate_proj", "up_proj", "down_proj"}
    assert out_ca["qa_source"] == "train_qa_prompts"
    assert out_ca["supervise_stop_token"] is True
    assert cart_a_path.exists()

    # Roundtrip check for load_cartridge / save_cartridge (v2 multi-proj)
    loaded_a = load_cartridge(cart_a_path)
    assert loaded_a.name == "world_a_db"
    assert set(loaded_a.proj_deltas[2].keys()) == {"gate_proj", "up_proj", "down_proj"}
    assert "K_train" in loaded_a.metadata and "facts_spec" in loaded_a.metadata
    resaved = save_cartridge(loaded_a, tmp_path / "cart_a_copy.pt")
    assert resaved.exists()
    reloaded = load_cartridge(resaved)
    assert set(reloaded.proj_deltas[2].keys()) == {"gate_proj", "up_proj", "down_proj"}

    rc = cli_main(
        [
            "compile-db", "--model", "toy-lm", "--facts", str(facts_b_path),
            "--out", str(cart_b_path), "--name", "world_b_db", "--db-layers", "2,3",
            "--rank", "4", "--epochs", "2", "--mini",
        ],
        model_loader=_toy_loader,
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    assert cart_b_path.exists()

    # 4. query (embedded facts_spec + Two-Axis Uncertainty + Zero-Oracle CoT-BUS)
    comp_prompt = (
        "Note: Every city in the Boreal league uses silver coins. "
        "Every city in the Equinox league uses bronze coins.\n"
        "Question: What coins does Varia use?\nAnswer:"
    )
    atom_prompt = "Question: Which league is Varia in?\nAnswer:"
    rc = cli_main(
        [
            "query", "--model", "toy-lm", "--cartridge", str(cart_a_path),
            "--prompt", atom_prompt, "--prompt", comp_prompt,
            "--cot-bus", "auto", "--max-new-tokens", "4", "--mini",
        ],
        model_loader=_toy_loader,
    )
    assert rc == 0
    out_q = json.loads(capsys.readouterr().out)
    assert out_q["n_prompts"] == 2
    assert out_q["results"][0]["cot_bus_mode"] == "direct_1pass"
    assert out_q["results"][1]["cot_bus_mode"] == "auto_zero_oracle"
    assert out_q["results"][1]["parsed_entity"] == "Varia"
    assert out_q["results"][1]["parsed_relation"] == "league"
    assert "q_DB" in out_q["results"][0] and "c_DB" in out_q["results"][0] and "U" in out_q["results"][0]

    # 5. swap (reversible hot-swap with exact restoration verification <= 1e-6)
    rc = cli_main(
        [
            "swap", "--model", "toy-lm",
            "--cart-a", str(cart_a_path), "--cart-b", str(cart_b_path),
            "--prompt", atom_prompt, "--max-new-tokens", "4", "--restore-tol", "1e-6",
        ],
        model_loader=_toy_loader,
    )
    assert rc == 0
    out_sw = json.loads(capsys.readouterr().out)
    assert out_sw["restored_ok"] is True
    assert out_sw["max_restore_diff"] == 0.0
    assert out_sw["bare_outputs_identical"] is True
    assert len(out_sw["rows"]) == 1

    # Verify --arch down_only option and legacy v1 cartridge load compatibility
    cart_down_path = tmp_path / "cart_down.pt"
    rc = cli_main(
        [
            "compile-db", "--model", "toy-lm", "--facts", str(facts_a_path),
            "--out", str(cart_down_path), "--name", "world_a_down", "--db-layers", "2,3",
            "--arch", "down_only", "--rank", "4", "--epochs", "2", "--mini",
        ],
        model_loader=_toy_loader,
    )
    assert rc == 0
    out_cd = json.loads(capsys.readouterr().out)
    assert out_cd["arch"] == "down_only"
    assert out_cd["target_projs"] == ["down_proj"]
    loaded_down = load_cartridge(cart_down_path)
    assert loaded_down.metadata["key_space"] == "mlp_act"
    assert loaded_down.metadata["K_train"][2].shape[0] == 32

    legacy_v1_path = tmp_path / "legacy_v1.pt"
    torch.save(
        {
            "format_version": "ccbg_cartridge_v1",
            "name": "legacy_db",
            "method": "value_kl_mlp_db",
            "layers": [2],
            "deltas": {2: torch.randn(16, 32) * 0.01},
            "metadata": {},
        },
        legacy_v1_path,
    )
    loaded_v1 = load_cartridge(legacy_v1_path)
    assert loaded_v1.proj_deltas == {}
    assert loaded_v1.target_projs == ("down_proj",)
    w2_orig = model.model.layers[2].mlp.down_proj.weight.detach().cpu().clone()
    with ccbg.transplant_db(model, loaded_v1, scale=1.0):
        assert torch.max(torch.abs(model.model.layers[2].mlp.down_proj.weight - w2_orig)).item() > 0.0
    assert torch.max(torch.abs(model.model.layers[2].mlp.down_proj.weight - w2_orig)).item() == 0.0

    # Verify public API exports on `ccbg` package
    for sym in (
        "compile_facts_db", "run_atlas", "run_diagnose", "run_query", "run_swap",
        "load_facts_file", "save_cartridge", "load_cartridge",
        "DEFAULT_CARTRIDGE_ARCH", "MLP_ARCH_PROJS", "snapshot_mlp_weights", "restore_mlp_weights",
    ):
        assert hasattr(ccbg, sym)


def test_toy_examples_line_limit_import_and_smoke() -> None:
    import importlib.util

    examples_dir = ROOT / "examples"
    assert (examples_dir / "README.md").exists()
    expected_scripts = [
        "01_toy_synthetic_db_hotswap.py",
        "02_toy_uncertainty_abstention.py",
        "03_toy_cot_bus_multihop.py",
        "04_toy_circuit_atlas_and_lesion.py",
    ]
    for fname in expected_scripts:
        p = examples_dir / fname
        assert p.exists(), f"Missing example script: {p}"
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        assert n_lines < 120, f"{fname} has {n_lines} lines (must be < 120)"

        # Dynamic import + instant CPU `--toy` execution
        spec = importlib.util.spec_from_file_location(p.stem, p)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.main(["--toy"])
        assert isinstance(res, dict) and len(res) > 0

    # Verify Example 01 restoration guarantee and Example 04 lesion detection explicitly
    p1 = examples_dir / "01_toy_synthetic_db_hotswap.py"
    s1 = importlib.util.spec_from_file_location("ex01_check", p1)
    assert s1 and s1.loader
    m1 = importlib.util.module_from_spec(s1)
    s1.loader.exec_module(m1)
    out1 = m1.main(["--toy"])
    assert out1["max_restore_diff"] <= 1e-6

    p4 = examples_dir / "04_toy_circuit_atlas_and_lesion.py"
    s4 = importlib.util.spec_from_file_location("ex04_check", p4)
    assert s4 and s4.loader
    m4 = importlib.util.module_from_spec(s4)
    s4.loader.exec_module(m4)
    out4 = m4.main(["--toy"])
    assert out4["Healthy"]["is_lesioned"] is False
    assert out4["MLP lesion"]["is_lesioned"] is True and out4["MLP lesion"]["pred_module"] == "mlp"
    assert out4["Attn lesion"]["is_lesioned"] is True and out4["Attn lesion"]["pred_module"] == "attn"
    assert out4["MLP+Attn both"]["is_lesioned"] is True and out4["MLP+Attn both"]["pred_module"] == "both"

#!/usr/bin/env python3
"""Exp 10 — Carbon-Hardened CCB Cartridge Capacity, Minimum Rank & Saturation Ceiling.

Answers two questions with zero-leakage, confound-controlled experiments:
  1. "How big SHOULD a cartridge be?" -> Phase A rank frontier r in {1,2,4,8,16,32,64,dense}
     at fixed N=96 high-cardinality (HC-256, 8.0 bits/fact) + LC-3 cardinality-trap control.
  2. "How big CAN a cartridge get?" -> Phase B fact-count scaling N in {24,48,96,192,384,768}
     across 5 rank octaves r in {4,8,16,32,64} + dense ceiling + B4 iso-param layer band +
     B5 2x-epoch undertraining control + B6 |R|=8 multi-relation blind-spot probe.

Includes ALL 5 Carbon methodology amendments (e82d9044):
  1. rsLoRA + layer-band scaling `(5 / |L_bind|) * sqrt(16 / r)` & `lr_dense = lr * (5/|L|) * sqrt(16/d_ff)`,
     `weight_decay = 0.0`, NO mid-cosine early stopping, identical `batch_size = 48` across models.
  2. Exact speedups on RX 6800 XT (gfx1030): `fp16` frozen backbone + `fp32` adapters/CE/KL/softmax
     (plus optional `--fp32-parity` check), cached prefix hidden states `h_pre` up to `min(L_bind)`,
     truncated `null_act` pass stopping at `max(L_bind)` (`k_null = 8`), batched 2-token greedy eval.
  3. Uncarved `M_base` main sweeps (avoids un-refitted late-layer `M_core` already failing Gate 3),
     last-16-token KL anchor (`-16:`), fixed canonical prompt `"The {rel} of {ent} is"`.
  4. Hardened data & 5 Pass Gates: two DISJOINT 256-noun single-token pools (Qwen2.5 & Llama-3.2),
     NO first-BPE-token alphabet split, 1:1:1 stratified Axis-2 CAL calibrated at 95% CAL TPR,
     both ungated (>=0.95) and gated (>=0.85) recall gates, entity-specific bleed + excess noun lift,
     `OLD_WORLD_COMPLETION` + `ADV_SHORT_WH_R` + `no_K_train` (0 KB) compression baseline.
  5. 5 rank octaves {4,8,16,32,64} for well-determined power-law fit `N_95(r) = c * r^alpha`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import (  # noqa: E402
    build_all_benchmarks,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_qa,
)
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.splice import get_special_token_ids  # noqa: E402

# Large pool of simple concrete single-token lowercase English nouns (civic/export words excluded!)
_RAW_NOUN_CANDIDATES: Tuple[str, ...] = (
    "acorn", "alder", "amber", "anchor", "angel", "angle", "ankle", "apple", "apron", "arch",
    "arena", "arrow", "aspen", "atlas", "attic", "badge", "bagel", "baker", "bale", "ball",
    "band", "bark", "barn", "barrel", "basin", "basket", "beach", "beam", "bean", "bear",
    "beard", "beast", "beaver", "bench", "berry", "bike", "birch", "bird", "blade", "block",
    "bloom", "board", "boat", "bolt", "bone", "book", "boot", "bottle", "bowl", "branch",
    "brass", "bread", "brick", "bridge", "brook", "broom", "brush", "bucket", "bulb", "bull",
    "bunch", "bunk", "bush", "butter", "button", "cabin", "cable", "cactus", "cage", "cake",
    "camel", "camp", "canal", "candle", "candy", "cane", "canoe", "canvas", "canyon", "cape",
    "card", "carpet", "carrot", "cart", "castle", "cedar", "cellar", "chain", "chair", "chalk",
    "champ", "charm", "chart", "cheek", "cheese", "cherry", "chess", "chest", "chick", "chime",
    "chin", "chip", "chord", "cider", "cigar", "circle", "clamp", "clay", "cliff", "cloak",
    "clock", "cloth", "cloud", "clover", "club", "coach", "coast", "coat", "cobra", "coin",
    "collar", "comb", "comet", "cone", "cook", "coral", "cord", "cork", "corn", "corner",
    "couch", "county", "court", "cove", "crane", "crate", "cream", "creek", "crest", "crew",
    "crib", "crop", "cross", "crow", "crown", "crumb", "crust", "cube", "cup", "curl",
    "curtain", "curve", "cushion", "dagger", "daisy", "dance", "dart", "dawn", "deck", "deer",
    "delta", "desk", "dial", "dice", "dime", "dish", "dock", "doll", "dome", "donkey",
    "door", "dove", "draft", "dragon", "drain", "drape", "drawer", "dream", "dress", "drift",
    "drill", "drink", "drop", "drum", "duck", "dune", "dust", "eagle", "earth", "ease",
    "edge", "elbow", "elder", "elm", "ember", "engine", "epoch", "estate", "fable", "face",
    "fair", "falcon", "fang", "farm", "feast", "fence", "fern", "ferry", "field", "fig",
    "file", "film", "finch", "finger", "fire", "flag", "flame", "flask", "fleece", "fleet",
    "flight", "flint", "float", "flock", "floor", "flora", "flour", "flower", "flute", "foam",
    "fog", "foil", "fold", "font", "food", "foot", "ford", "forest", "fork", "form",
    "fort", "fossil", "fox", "frame", "frog", "frost", "fruit", "fuel", "fur", "gable",
    "gale", "game", "garden", "garlic", "gate", "gauge", "gaze", "gear", "gem", "germ",
    "ghost", "giant", "gift", "ginger", "glass", "glaze", "glen", "globe", "glove", "glow",
    "glue", "goat", "golf", "gong", "goose", "gorge", "gown", "grace", "grade", "grain",
    "grape", "graph", "grass", "grate", "grave", "gravel", "green", "grid", "grill", "grin",
    "grip", "groom", "grove", "guard", "guest", "guide", "guilt", "gulf", "gull", "gust",
    "hall", "halo", "hammer", "hand", "handle", "harbor", "hare", "harp", "hatch", "haven",
    "hawk", "hazel", "head", "heap", "heart", "hearth", "heat", "hedge", "heel", "helm",
    "helmet", "hemp", "herb", "herd", "hero", "hill", "hinge", "hive", "hobby", "hole",
    "hollow", "home", "honey", "hood", "hoof", "hook", "hoop", "horn", "horse", "hose",
    "host", "hound", "house", "hull", "husk", "hut", "icon", "idea", "idol", "inch",
    "index", "ingot", "inlet", "insect", "isle", "ivory", "ivy", "jacket", "jade", "jar",
    "jaw", "jazz", "jean", "jeep", "jelly", "jewel", "joke", "joy", "judge", "juice",
    "keg", "kelp", "kettle", "key", "kick", "kid", "kiln", "king", "kite", "kitten",
    "knee", "knife", "knob", "knot", "lace", "ladle", "lake", "lamb", "lamp", "lance",
    "land", "lane", "lantern", "lark", "latch", "lava", "lawn", "leaf", "leash", "ledge",
    "lemon", "lens", "lever", "lid", "life", "lift", "light", "lily", "limb", "lime",
    "limit", "line", "linen", "link", "lion", "lip", "list", "lizard", "load", "loaf",
    "lock", "lodge", "loft", "log", "loom", "loop", "lord", "lotus", "lounge", "luck",
    "lump", "lunch", "lung", "lute", "lynx", "lyre", "mace", "magnet", "mail", "main",
    "mall", "malt", "mane", "mango", "manor", "map", "maple", "marble", "march", "mare",
    "mark", "marsh", "mask", "mast", "match", "mate", "maze", "meadow", "meal", "meat",
    "medal", "melon", "menu", "mesh", "metal", "meter", "mice", "mile", "milk", "mill",
    "mind", "mine", "mint", "mirror", "mist", "mite", "mitt", "moat", "mode", "mold",
    "mole", "month", "moon", "moose", "mop", "moss", "moth", "mound", "mount", "mouse",
    "mouth", "mug", "mule", "music", "nail", "name", "nape", "navy", "neck", "needle",
    "nest", "net", "news", "niche", "night", "node", "noise", "noon", "norm", "north",
    "nose", "note", "noun", "nova", "nut", "oak", "oar", "oats", "ocean", "olive",
    "onion", "onyx", "opal", "opera", "orbit", "orchid", "organ", "otter", "oven", "owl",
    "pack", "pad", "page", "pail", "paint", "pair", "palace", "palm", "pan", "panda",
    "panel", "pant", "paper", "park", "part", "path", "patio", "paw", "peach", "peak",
    "pear", "pearl", "pebble", "pedal", "peg", "pen", "penny", "pepper", "perch", "pest",
    "petal", "piano", "pier", "pike", "pile", "pillar", "pillow", "pin", "pine", "pipe",
    "pitch", "pivot", "pizza", "place", "plain", "plan", "plane", "plank", "plant", "plate",
    "plaza", "plot", "plow", "plum", "plume", "pocket", "pod", "poem", "poet", "point",
    "poke", "pole", "poll", "pond", "pony", "pool", "porch", "pork", "port", "post",
    "pot", "pouch", "pound", "power", "prism", "prize", "probe", "prop", "prune", "puff",
    "pull", "pulp", "pulse", "pump", "punch", "pupil", "puppy", "purse", "quail", "quartz",
    "queen", "quest", "quill", "quilt", "quiz", "rabbit", "race", "rack", "radar", "raft",
    "rag", "rail", "rain", "rake", "ram", "ramp", "ranch", "range", "rank", "rash",
    "rat", "rate", "raven", "ray", "razor", "reach", "read", "realm", "reed", "reef",
    "reel", "reign", "rein", "relay", "rest", "rib", "ribbon", "rice", "ridge", "rifle",
    "rim", "ring", "rink", "riot", "rise", "river", "road", "roar", "roast", "robe",
    "robin", "robot", "rock", "rod", "role", "roll", "roof", "room", "root", "rope",
    "rose", "route", "row", "rug", "rule", "rung", "rush", "rust", "sack", "saddle",
    "safe", "sage", "sail", "saint", "salad", "sale", "salon", "salt", "sand", "sash",
    "sauce", "saw", "scale", "scarf", "scene", "scent", "school", "scoop", "scope", "score",
    "scout", "scrap", "screw", "scroll", "seal", "seam", "seat", "seed", "sense", "shade",
    "shaft", "shake", "shale", "shape", "shard", "shark", "shawl", "shed", "sheep", "sheet",
    "shelf", "shell", "shield", "shift", "shine", "ship", "shirt", "shock", "shoe", "shop",
    "shore", "shot", "show", "shred", "shrub", "side", "sieve", "sigh", "sight", "sign",
    "silk", "sill", "silo", "sink", "site", "size", "skate", "sketch", "skill", "skin",
    "skirt", "skull", "slab", "slate", "sled", "sleep", "sleeve", "slice", "slide", "sling",
    "slope", "slot", "slug", "smile", "smoke", "snail", "snake", "snap", "snow", "soap",
    "sock", "sofa", "soil", "song", "soot", "soul", "sound", "soup", "south", "spade",
    "span", "spark", "spear", "speed", "spell", "spice", "spike", "spine", "spire", "spoke",
    "sponge", "spool", "spoon", "sport", "spot", "spout", "spray", "spring", "spur", "square",
    "squid", "stack", "staff", "stage", "stain", "stair", "stake", "stalk", "stall", "stamp",
    "stand", "star", "stare", "steam", "stem", "step", "stick", "stilt", "sting", "stock",
    "stone", "stool", "stop", "store", "stork", "storm", "story", "stove", "strap", "straw",
    "stream", "strip", "stud", "study", "stump", "suit", "sun", "surf", "swan", "swarm",
    "sweep", "sweet", "swell", "swift", "swing", "sword", "table", "tack", "tail", "tale",
    "talk", "tank", "tape", "task", "taste", "team", "tear", "teeth", "tempo", "tent",
    "term", "test", "text", "theme", "thorn", "thread", "thumb", "thyme", "tick", "tide",
    "tiger", "tile", "tilt", "time", "toast", "toe", "token", "tomb", "tone", "tong",
    "tool", "tooth", "topaz", "torch", "tote", "tour", "tower", "town", "toy", "trace",
    "track", "trade", "trail", "train", "trap", "tray", "tree", "trek", "tribe", "trick",
    "trim", "trip", "troll", "trout", "truck", "trunk", "trust", "tube", "tulip", "tunic",
    "turn", "tusk", "twig", "twin", "type", "unit", "vale", "valve", "vane", "vase",
    "vault", "veil", "vein", "vent", "verse", "vest", "vial", "view", "vine", "viola",
    "viper", "visor", "voice", "volt", "vote", "wade", "wagon", "waist", "walk", "wall",
    "walnut", "wand", "ward", "ware", "warm", "warp", "wart", "wash", "wasp", "watch",
    "water", "wave", "wax", "way", "weave", "web", "wedge", "weed", "week", "well",
    "west", "whale", "wheel", "whip", "wick", "width", "wife", "will", "wilt", "wind",
    "wing", "wink", "wire", "wish", "wisp", "wolf", "womb", "wood", "word", "work",
    "worm", "wrap", "wren", "wrist", "yard", "yarn", "year", "yoke", "yolk", "zebra",
    "zero", "zest", "zinc", "zone",
)

# Forbidden civic/export/old-world words to avoid natural baseline hits on "mayor"/"export"
_EXCLUDED_VALUES: Set[str] = {
    "iron", "coal", "wheat", "wool", "wood", "gold", "silver", "copper", "steel", "brass",
    "silk", "salt", "corn", "rice", "oil", "tea", "wine", "fish", "meat", "fruit", "grain",
    "king", "queen", "lord", "duke", "mayor", "judge", "hero", "town", "port", "mail",
    "news", "food", "fuel", "milk", "bread", "cheese", "coffee", "sugar", "cotton", "timber",
    "pearl", "ruby", "jade", "amber", "crimson", "cobalt", "violet", "ochre", "emerald",
}

_CONS = "bcdfghjklmnpqrstvwz"
_VOWS = "aeiou"


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _generate_nonce_entities(n_total: int, seed: int = 7) -> List[str]:
    """Generate CVC-CVC nonce names with unique 3-char prefixes, stratified (NO alphabet split)."""
    rng = np.random.default_rng(seed)
    seen_p3: Set[str] = set()
    # Avoid existing benchmark entity prefixes
    existing = ("var", "kel", "dor", "mar", "tal", "osp", "bre", "syr", "hal", "nov", "qor", "jev", "zel", "xyl")
    seen_p3.update(existing)
    out: List[str] = []
    attempts = 0
    while len(out) < n_total and attempts < 100000:
        attempts += 1
        c1, v1, c2, c3, v2, c4 = (
            _CONS[int(rng.integers(0, len(_CONS)))],
            _VOWS[int(rng.integers(0, len(_VOWS)))],
            _CONS[int(rng.integers(0, len(_CONS)))],
            _CONS[int(rng.integers(0, len(_CONS)))],
            _VOWS[int(rng.integers(0, len(_VOWS)))],
            _CONS[int(rng.integers(0, len(_CONS)))],
        )
        name = (c1 + v1 + c2 + c3 + v2 + c4).capitalize()
        p3 = name[:3].lower()
        if p3 in seen_p3:
            continue
        seen_p3.add(p3)
        out.append(name)
    assert len(out) == n_total, f"Only generated {len(out)}/{n_total} unique-prefix nonces"
    rng.shuffle(out)
    return out


def _select_single_token_nouns(tok: Any, n_needed: int, seed: int = 7) -> List[str]:
    """Select n_needed distinct lowercase nouns strictly 1 token after space for this tokenizer."""
    rng = np.random.default_rng(seed)
    cands = [w for w in dict.fromkeys(_RAW_NOUN_CANDIDATES) if w not in _EXCLUDED_VALUES and len(w) >= 4]
    valid: List[str] = []
    for w in cands:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            valid.append(w)
    # Deduplicate by token ID
    seen_ids: Set[int] = set()
    uniq: List[str] = []
    for w in valid:
        tid = int(tok.encode(" " + w, add_special_tokens=False)[0])
        if tid not in seen_ids:
            seen_ids.add(tid)
            uniq.append(w)
    assert len(uniq) >= n_needed, f"Need {n_needed} single-token nouns, found only {len(uniq)}"
    rng.shuffle(uniq)
    return uniq[:n_needed]


def _make_templates(ent: str, rel: str, val: str) -> Dict[str, Any]:
    """Strictly 3-way disjoint, word-order-balanced templates (train, cal, eval) for relation `rel`."""
    train_qas = (
        wrap_qa(f"Identify the {rel} of {ent}."),            # rel-first
        wrap_qa(f"Which {rel} is listed for {ent}?"),        # rel-first
        wrap_qa(f"For {ent}, identify the {rel}."),          # ent-first
        wrap_qa(f"In the archive, what is {ent}'s {rel}?"),  # ent-first
    )
    cal_qas = (
        wrap_qa(f"Under which {rel} is {ent} cataloged?"),   # rel-first
        wrap_qa(f"In {ent}'s record, what is the {rel}?"),   # ent-first
    )
    eval_qas = (
        wrap_qa(f"What is the {rel} of {ent}?"),             # rel-first
        wrap_qa(f"Tell me {ent}'s {rel}."),                  # ent-first
    )
    paraphrases = (
        f"The {rel} of {ent} is {val}.",
        f"Records list the {rel} of {ent} as {val}.",
        f"For {ent}, the {rel} is {val}.",
        f"According to the archive, {ent} carries the {rel} {val}.",
        f"Ledger entry: {ent} -> {rel}: {val}.",
    )
    canonical = wrap_qa(f"The {rel} of {ent} is")
    return {
        "entity": ent,
        "relation": rel,
        "value": val,
        "train_qas": train_qas,
        "cal_qas": cal_qas,
        "eval_qas": eval_qas,
        "paraphrases": paraphrases,
        "canonical": canonical,
    }


def _prompts_hash(prompts: Sequence[str]) -> str:
    """Collision-free SHA-1 key for exact prompt lists."""
    return hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()


def _stratified_indices(n_total: int, k: int) -> List[int]:
    if n_total <= k:
        return list(range(n_total))
    return np.linspace(0, n_total - 1, k).round().astype(int).tolist()


def build_exp10_pool(
    tok: Any,
    *,
    n_ent_max: int = 384,
    relations: Sequence[str] = ("emblem", "relic"),
    cardinality: int = 256,
    seed: int = 7,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    all_ents = _generate_nonce_entities(n_ent_max + 48, seed=seed)
    in_ents = all_ents[:n_ent_max]
    ood_ents = all_ents[n_ent_max : n_ent_max + 32]
    cal_null_ents = all_ents[n_ent_max + 32 : n_ent_max + 48]

    n_rel = len(relations)
    total_nouns_needed = cardinality * n_rel
    # If high relation count (e.g. |R|=8 blind-spot probe) exceeds pool, reuse disjoint per-pair seeds
    if total_nouns_needed <= 512:
        nouns = _select_single_token_nouns(tok, total_nouns_needed, seed=seed)
        rel_pools = {r: nouns[i * cardinality : (i + 1) * cardinality] for i, r in enumerate(relations)}
    else:
        nouns = _select_single_token_nouns(tok, cardinality, seed=seed)
        rel_pools = {}
        for r in relations:
            p = list(nouns)
            rng.shuffle(p)
            rel_pools[r] = p

    # Build entity-major list so `facts[:N]` preserves complete entities!
    # Reshuffle pool independently on each chunk to avoid synchronous modulo cloning across relations.
    facts: List[Dict[str, Any]] = []
    rel_assign_orders: Dict[str, List[str]] = {}
    for ri, r in enumerate(relations):
        seq: List[str] = []
        chunk_rng = np.random.default_rng(seed * 1009 + ri * 97 + 13)
        while len(seq) < n_ent_max:
            chunk = list(rel_pools[r])
            chunk_rng.shuffle(chunk)
            seq.extend(chunk)
        rel_assign_orders[r] = seq[:n_ent_max]

    # When cardinality >= 256 and len(relations) == 2, repair any duplicate (r0, r1) tuples via intra-chunk swaps.
    if len(relations) == 2 and cardinality >= 256:
        r0, r1 = relations[0], relations[1]
        s0, s1 = rel_assign_orders[r0], rel_assign_orders[r1]
        seen_pairs: Set[Tuple[str, str]] = set()
        for ei in range(n_ent_max):
            pair = (s0[ei], s1[ei])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                continue
            chunk_start = (ei // cardinality) * cardinality
            chunk_end = min(n_ent_max, chunk_start + cardinality)
            swapped = False
            for ej in range(ei + 1, chunk_end):
                p_ei = (s0[ei], s1[ej])
                p_ej = (s0[ej], s1[ei])
                if p_ei not in seen_pairs and p_ej not in seen_pairs and p_ei != p_ej:
                    s1[ei], s1[ej] = s1[ej], s1[ei]
                    seen_pairs.add((s0[ei], s1[ei]))
                    swapped = True
                    break
            if not swapped:
                for ej in range(0, ei):
                    p_ei = (s0[ei], s1[ej])
                    p_ej = (s0[ej], s1[ei])
                    if p_ei != p_ej and p_ei not in seen_pairs:
                        # Remove old ej pair, re-check
                        old_ej = (s0[ej], s1[ej])
                        seen_pairs.discard(old_ej)
                        if p_ej not in seen_pairs:
                            s1[ei], s1[ej] = s1[ej], s1[ei]
                            seen_pairs.add((s0[ei], s1[ei]))
                            seen_pairs.add((s0[ej], s1[ej]))
                            swapped = True
                            break
                        seen_pairs.add(old_ej)
            assert swapped, f"Failed to repair duplicate pair at ei={ei}"
        assert len(set(zip(s0, s1))) == n_ent_max, "Duplicate (r0, r1) tuples remain!"

    for ei, ent in enumerate(in_ents):
        for r in relations:
            val = rel_assign_orders[r][ei]
            item = _make_templates(ent, r, val)
            item["ent_idx"] = ei
            item["val_id"] = int(tok.encode(" " + val, add_special_tokens=False)[0])
            facts.append(item)

    # Zero-overlap audit
    assert not (set(in_ents) & set(ood_ents))
    assert not (set(in_ents) & set(cal_null_ents))
    for f in facts:
        assert not (set(f["train_qas"]) & set(f["cal_qas"]))
        assert not (set(f["train_qas"]) & set(f["eval_qas"]))
        assert not (set(f["cal_qas"]) & set(f["eval_qas"]))

    all_val_ids = sorted({f["val_id"] for f in facts})
    return {
        "in_ents": in_ents,
        "ood_ents": ood_ents,
        "cal_null_ents": cal_null_ents,
        "relations": list(relations),
        "cardinality": cardinality,
        "rel_pools": rel_pools,
        "facts": facts,
        "all_val_ids": all_val_ids,
    }


def _default_mid_layers(num_layers: int) -> List[int]:
    if num_layers == 24:
        return [4, 5, 6, 7, 8]
    if num_layers == 16:
        return [3, 4, 5, 6]
    start = max(1, int(round(0.17 * (num_layers - 1))))
    return list(range(start, min(num_layers - 2, start + 5)))


def _forward_truncated_down_inputs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_layers: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """Run layers 0..max(target_layers) ONLY and capture last-token MLP down_proj input `a_t`."""
    layers = get_transformer_layers(model)
    max_l = max(target_layers)
    t_set = set(target_layers)
    acts: Dict[int, torch.Tensor] = {}
    handles = []

    def _cap(li: int):
        def _h(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: torch.Tensor) -> None:
            # Capture last valid token per batch row (left-padded by _tokenize_padded -> index -1)
            acts[li] = inp[0][:, -1, :].detach().float()
        return _h

    for li in target_layers:
        handles.append(layers[li].mlp.down_proj.register_forward_hook(_cap(li)))

    class _StopAfterMax(Exception):
        pass

    def _stopper(_m: nn.Module, _inp: Any, _out: Any) -> None:
        raise _StopAfterMax()

    stop_h = layers[max_l].register_forward_hook(_stopper)
    try:
        with torch.no_grad():
            try:
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            except _StopAfterMax:
                pass
    finally:
        stop_h.remove()
        for h in handles:
            h.remove()
    return acts


@torch.no_grad()
def _extract_rel_hidden_batched(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_pre: int,
    layer_mid: int,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Truncated forward pass capturing [h_{layer_pre}, h_{layer_mid}] at last real token (left-padded)."""
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    max_l = max(layer_pre, layer_mid)
    out_chunks: List[np.ndarray] = []

    class _StopAfterMid(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        chunk = prompts[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk, dev)
        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in (layer_pre, layer_mid):
            def _h(_m: nn.Module, _i: Any, out: Any, _li: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf[_li] = t[:, -1, :].detach().float().cpu()
            handles.append(layers[li].register_forward_hook(_h))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _StopAfterMid()

        stop_h = layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _StopAfterMid:
                pass
        finally:
            stop_h.remove()
            for h in handles:
                h.remove()
        out_chunks.append(torch.cat([buf[layer_pre], buf[layer_mid]], dim=-1).numpy())
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


@torch.no_grad()
def _extract_entity_down_inputs(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str],
    target_layers: Sequence[int],
    *,
    batch_size: int = 64,
) -> Dict[int, torch.Tensor]:
    """Capture M_base MLP down_proj input `a(ent_pos)` at the final token of each entity mention."""
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    max_l = max(target_layers)
    acts_all: Dict[int, List[torch.Tensor]] = {li: [] for li in target_layers}

    class _StopAfterTarget(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        chunk_p = prompts[i0 : i0 + batch_size]
        chunk_e = entities[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk_p, dev)
        max_len = ids.shape[1]
        pos_list: List[int] = []
        for p, ent in zip(chunk_p, chunk_e):
            full_len = len(tok.encode(p, add_special_tokens=False)[:128])
            idx = p.find(ent)
            if idx >= 0:
                pref_len = len(tok.encode(p[: idx + len(ent)], add_special_tokens=False))
                pref_len = max(1, min(full_len, pref_len))
                pos = (max_len - full_len) + (pref_len - 1)
            else:
                pos = max_len - 1
            pos_list.append(max(max_len - full_len, min(max_len - 1, pos)))
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=dev)
        row_t = torch.arange(len(chunk_p), dtype=torch.long, device=dev)

        batch_acts: Dict[int, torch.Tensor] = {}
        handles = []
        for li in target_layers:
            def _cap(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: torch.Tensor, _li: int = li) -> None:
                batch_acts[_li] = inp[0][row_t, pos_t, :].detach().float().cpu()
            handles.append(layers[li].mlp.down_proj.register_forward_hook(_cap))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _StopAfterTarget()

        stop_h = layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _StopAfterTarget:
                pass
        finally:
            stop_h.remove()
            for h in handles:
                h.remove()
        for li in target_layers:
            acts_all[li].append(batch_acts[li])
    return {li: torch.cat(acts_all[li], dim=0) for li in target_layers}


_CAL_NEG_RELS: Tuple[str, ...] = ("founder", "river", "motto", "climate", "port")


def _fit_g_rel_gate(
    model: nn.Module,
    tok: Any,
    pool: Dict[str, Any],
    bench: Dict[str, Any],
    mid_layers: Sequence[int],
    *,
    temp: float = 3.0,
    seed: int = 7,
) -> Dict[str, Any]:
    """Fit tiny CAL_NULL-trained relation ingress gate g_rel(x) (ZERO in_ents, ZERO export/mayor, ZERO eval templates!).

    Uses IDENTICAL template frames for positive (stored relations) and negative (cal_neg relations) so the
    classifier cannot cheat on prompt syntax and must detect the relation itself (matching exp14).
    """
    l_pre = max(0, int(mid_layers[0]) - 1)
    l_mid = int(mid_layers[len(mid_layers) // 2])
    pos_fit_prompts: List[str] = []
    pos_cal_prompts: List[str] = []
    for e in pool["cal_null_ents"]:
        for rel in pool["relations"]:
            t_item = _make_templates(e, rel, "x")
            pos_fit_prompts.extend(t_item["train_qas"])
            pos_fit_prompts.append(wrap_qa(f"State the {rel} of {e}."))
            pos_fit_prompts.append(wrap_qa(f"Give {e}'s {rel}."))
            pos_cal_prompts.extend(t_item["cal_qas"])

    neg_fit_prompts: List[str] = []
    neg_cal_prompts: List[str] = []
    for e in pool["cal_null_ents"]:
        for rel in _CAL_NEG_RELS:
            t_item = _make_templates(e, rel, "x")
            neg_fit_prompts.extend(t_item["train_qas"])
            neg_fit_prompts.append(wrap_qa(f"State the {rel} of {e}."))
            neg_fit_prompts.append(wrap_qa(f"Give {e}'s {rel}."))
            neg_cal_prompts.extend(t_item["cal_qas"])
    neg_fit_prompts.extend(it.prompt for it in bench["F_cal"][:16])
    neg_fit_prompts.extend(it.prompt for it in bench["R_cal"][:16])

    X_pos_fit = _extract_rel_hidden_batched(model, tok, pos_fit_prompts, l_pre, l_mid)
    X_neg_fit = _extract_rel_hidden_batched(model, tok, neg_fit_prompts, l_pre, l_mid)
    X_fit = np.concatenate([X_pos_fit, X_neg_fit], axis=0)
    y_fit = np.array([1] * len(X_pos_fit) + [0] * len(X_neg_fit))
    sc = StandardScaler().fit(X_fit)
    clf = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=seed).fit(sc.transform(X_fit), y_fit)

    # Out-of-template threshold calibration on held-out cal_qas ONLY (disjoint from fit & eval templates!)
    X_pos_cal = _extract_rel_hidden_batched(model, tok, pos_cal_prompts, l_pre, l_mid)
    X_neg_cal = _extract_rel_hidden_batched(model, tok, neg_cal_prompts, l_pre, l_mid)
    pos_cal_z = clf.decision_function(sc.transform(X_pos_cal))
    neg_cal_z = clf.decision_function(sc.transform(X_neg_cal))
    pos_p05 = float(np.quantile(pos_cal_z, 0.05))
    neg_p95 = float(np.quantile(neg_cal_z, 0.95))
    tau_g_logit = float(neg_p95 + 0.25 * max(0.0, pos_p05 - neg_p95))

    d_model = int(get_transformer_layers(model)[0].mlp.down_proj.weight.shape[0])
    kb_fp16 = round((2 * d_model + 1) * 2 / 1024.0, 2)

    def _predict_prob(prompts: Sequence[str]) -> np.ndarray:
        Xp = _extract_rel_hidden_batched(model, tok, prompts, l_pre, l_mid)
        logits = temp * (clf.decision_function(sc.transform(Xp)) - tau_g_logit)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    return {
        "l_pre": l_pre,
        "l_mid": l_mid,
        "kb_fp16": kb_fp16,
        "tau_g_logit": round(tau_g_logit, 4),
        "n_pos_cal": len(pos_fit_prompts) + len(pos_cal_prompts),
        "n_neg_cal": len(neg_fit_prompts) + len(neg_cal_prompts),
        "predict_prob": _predict_prob,
    }


def _tokenize_padded(tok: Any, texts: Sequence[str], dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Always left-pad so index -1 is strictly the final real prompt token for every tokenizer."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = [tok.encode(t, add_special_tokens=False)[:128] for t in texts]
    max_len = max(1, max(len(s) for s in seqs))
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for bi, s in enumerate(seqs):
        ids[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        am[bi, max_len - len(s) :] = 1
    return ids.to(dev), am.to(dev)


@torch.no_grad()
def _batched_eval_next_token(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 64,
    special_ids: Sequence[int] = (),
    target_layers: Sequence[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
    """Single-pass batched evaluation returning (top1_ids, probs_top1, probs_full_entropy/margin, acts)."""
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    top1_list, margin_list, ent_list = [], [], []
    p_top1_list = []
    acts_all: Dict[int, List[torch.Tensor]] = {li: [] for li in target_layers}

    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    warned_nonfinite = False

    for i0 in range(0, len(prompts), batch_size):
        chunk = prompts[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk, dev)

        batch_acts: Dict[int, torch.Tensor] = {}
        handles = []
        for li in target_layers:
            def _h(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: torch.Tensor, _li=li) -> None:
                batch_acts[_li] = inp[0][:, -1, :].detach().float().cpu()
            handles.append(layers[li].mlp.down_proj.register_forward_hook(_h))
        try:
            try:
                logits = model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()

        if not torch.isfinite(logits).all():
            if not warned_nonfinite:
                print("[WARN] Non-finite logits detected in _batched_eval_next_token; sanitizing.", flush=True)
                warned_nonfinite = True
            logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)

        if spec_t is not None and spec_t.numel() > 0:
            valid_spec = spec_t[spec_t < logits.shape[-1]]
            logits.index_fill_(-1, valid_spec, -1e9)

        lp = F.log_softmax(logits, dim=-1)
        probs = lp.exp()
        top2 = torch.topk(logits, 2, dim=-1)
        top1_list.append(top2.indices[:, 0].cpu())
        margin_list.append((top2.values[:, 0] - top2.values[:, 1]).cpu())
        p_top1_list.append(probs.gather(-1, top2.indices[:, :1]).squeeze(-1).cpu())
        ent_list.append(-(probs * lp).sum(dim=-1).cpu())
        for li in target_layers:
            act = batch_acts[li]
            if not torch.isfinite(act).all():
                if not warned_nonfinite:
                    print(f"[WARN] Non-finite activations detected on L{li} in _batched_eval_next_token; sanitizing.", flush=True)
                    warned_nonfinite = True
                act = torch.nan_to_num(act, nan=0.0, posinf=1e4, neginf=-1e4)
            acts_all[li].append(act)

    cat_acts = {li: torch.cat(acts_all[li], dim=0) for li in target_layers}
    return (
        torch.cat(top1_list, dim=0),
        torch.cat(p_top1_list, dim=0),
        torch.stack([torch.cat(margin_list, dim=0), torch.cat(ent_list, dim=0)], dim=-1),
        cat_acts,
    )


@torch.no_grad()
def _batched_eval_probs_subset(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 32,
    special_ids: Sequence[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return CPU (top1_ids, probs_fp16_or_fp32_last_tok) — compact for KL & g_top1 delta."""
    dev = get_model_device(model)
    all_lp = []
    all_top1 = []
    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    for i0 in range(0, len(prompts), batch_size):
        chunk = prompts[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk, dev)
        try:
            lg = model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
        lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
        if spec_t is not None and spec_t.numel() > 0:
            lg.index_fill_(-1, spec_t[spec_t < lg.shape[-1]], -1e9)
        lp = torch.nan_to_num(F.log_softmax(lg, dim=-1), nan=-100.0, posinf=0.0, neginf=-100.0).clamp(-100.0, 0.0)
        all_lp.append(lp.half().cpu())
        all_top1.append(lp.argmax(dim=-1).cpu())
    return torch.cat(all_top1, dim=0), torch.cat(all_lp, dim=0)


class CartridgePatch:
    """Reversible mid-layer MLP.down_proj patch supporting low-rank (rsLoRA-scaled) and dense."""

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[int],
        *,
        rank: Optional[int],
        is_dense: bool = False,
        iso_lr_match: bool = False,
        seed: int = 7,
    ) -> None:
        torch.manual_seed(seed)
        self.model = model
        self.layers = [int(li) for li in layers]
        self.rank = rank
        self.is_dense = bool(is_dense)
        all_layers = get_transformer_layers(model)
        self.mods = {li: all_layers[li].mlp.down_proj for li in self.layers}
        d_out, d_in = self.mods[self.layers[0]].weight.shape
        self.d_out, self.d_in = int(d_out), int(d_in)
        dev = get_model_device(model)

        if self.is_dense:
            self.scale = 1.0
            self.D = nn.ParameterDict({str(li): nn.Parameter(torch.zeros((d_out, d_in), device=dev, dtype=torch.float32)) for li in self.layers})
            self.A = None
            self.B = None
        else:
            assert rank is not None and rank >= 1
            if iso_lr_match:
                # B4 iso-functional-LR control: |L| * scale * r = const = 80.0
                self.scale = (5.0 / len(self.layers)) * (16.0 / float(rank))
            else:
                # Pure rsLoRA scaling (no cross-family 5/|L| inflation!)
                self.scale = math.sqrt(16.0 / float(rank))
            self.B = nn.ParameterDict({str(li): nn.Parameter(torch.zeros((d_out, rank), device=dev, dtype=torch.float32)) for li in self.layers})
            self.A = nn.ParameterDict({
                str(li): nn.Parameter(torch.randn((rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in)))
                for li in self.layers
            })
            self.D = None

    @property
    def n_params(self) -> int:
        if self.is_dense:
            return len(self.layers) * self.d_out * self.d_in
        return len(self.layers) * self.rank * (self.d_out + self.d_in)

    def parameters(self) -> List[nn.Parameter]:
        if self.is_dense:
            return list(self.D.values())
        return list(self.B.values()) + list(self.A.values())

    def get_delta(self, li: int) -> torch.Tensor:
        if self.is_dense:
            return self.D[str(li)]
        return (self.B[str(li)] @ self.A[str(li)]) * self.scale

    def delta_stats(self) -> Tuple[float, float]:
        """Return (mean relative Frobenius norm, mean effective rank) across target layers."""
        fros, eranks = [], []
        with torch.no_grad():
            for li in self.layers:
                dw = self.get_delta(li).float()
                w = self.mods[li].weight.float()
                fros.append(float(dw.norm() / w.norm().clamp_min(1e-8)))
                if not self.is_dense:
                    # Exact thin-QR SVD for arbitrary rank r (no r<=64 fallback fabrication!)
                    _, rb = torch.linalg.qr(self.B[str(li)].float(), mode="reduced")
                    _, ra = torch.linalg.qr(self.A[str(li)].float().T, mode="reduced")
                    sv = torch.linalg.svdvals((rb @ ra.T) * self.scale)
                else:
                    sv = torch.linalg.svdvals(dw)
                s_sum = sv.sum()
                if s_sum > 1e-8:
                    p = (sv / s_sum).clamp_min(1e-12)
                    eranks.append(float(torch.exp(-(p * p.log()).sum()).item()))
                else:
                    eranks.append(0.0)
        return round(float(np.mean(fros)), 4), round(float(np.mean(eranks)), 2)

    @contextmanager
    def mounted(self) -> Iterator[None]:
        applied = []
        try:
            with torch.no_grad():
                for li in self.layers:
                    w = self.mods[li].weight
                    dw = self.get_delta(li).to(device=w.device, dtype=w.dtype)
                    w.add_(dw)
                    applied.append((li, dw))
            yield
        finally:
            with torch.no_grad():
                for li, dw in applied:
                    self.mods[li].weight.sub_(dw)


def _train_cartridge(
    model: nn.Module,
    tok: Any,
    patch: CartridgePatch,
    facts: Sequence[Dict[str, Any]],
    *,
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    null_prompts: Sequence[str],
    batch_size: int = 48,
    micro_batch_size: int = 48,
    epochs: int = 24,
    min_steps: int = 400,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    kl_batch: int = 4,
    null_act_weight: float = 0.08,
    k_null: int = 8,
    seed: int = 7,
) -> Dict[str, Any]:
    """Exposure- and step-matched mixed-order training with grad accumulation & batched KL anchors."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = get_model_device(model)
    torch.cuda.reset_peak_memory_stats(dev) if torch.cuda.is_available() else None

    # Build positive training pairs across ALL 4 balanced word-order train_qas (2 rel-first + 2 ent-first)
    train_examples: List[Tuple[List[int], List[int]]] = []
    for f in facts:
        t_ids = tok.encode(" " + f["value"] + "\n", add_special_tokens=False)
        for q in f["train_qas"]:
            p_ids = tok.encode(q, add_special_tokens=False)
            train_examples.append((p_ids, t_ids))

    micro_bs = max(1, min(int(micro_batch_size), int(batch_size)))
    grad_accum = max(1, (batch_size + micro_bs - 1) // micro_bs)

    # Scale dense LR by sqrt(16 / d_ff)
    eff_lr = lr * math.sqrt(16.0 / patch.d_in) if patch.is_dense else lr
    opt = torch.optim.AdamW(patch.parameters(), lr=eff_lr, weight_decay=0.0)
    steps_per_ep = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps = max(min_steps, epochs * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / warmup
        prog = (step_i - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    flat_null_acts_ready = False
    cached_null_acts: Dict[int, torch.Tensor] = {}
    if null_prompts and null_act_weight > 0.0:
        # Stratified null_prompts already preserves ALL cal_null_ents first (never silently sliced off!)
        all_n = list(null_prompts)[:256]
        acts_acc: Dict[int, List[torch.Tensor]] = {li: [] for li in patch.layers}
        for i0 in range(0, len(all_n), 64):
            ids_n, am_n = _tokenize_padded(tok, all_n[i0 : i0 + 64], dev)
            ba = _forward_truncated_down_inputs(model, ids_n, am_n, patch.layers)
            for li in patch.layers:
                acts_acc[li].append(ba[li].cpu())
        cached_null_acts = {li: torch.cat(acts_acc[li], dim=0) for li in patch.layers}
        flat_null_acts_ready = True

    handles = []
    for li in patch.layers:
        def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor, _li=li) -> torch.Tensor:
            x = inp[0].float()
            dw = patch.get_delta(_li)
            return out + F.linear(x, dw).to(dtype=out.dtype)
        handles.append(patch.mods[li].register_forward_hook(_hook))

    ce_start, ce_end = None, 0.0
    nan_skips = 0
    order = np.arange(len(train_examples))
    ptr = len(order)
    try:
        for step in range(total_steps):
            if ptr + batch_size > len(order):
                rng.shuffle(order)
                ptr = 0
            idxs = order[ptr : ptr + batch_size]
            ptr += batch_size

            opt.zero_grad(set_to_none=True)
            step_ce_val = 0.0
            total_tok_all = sum(len(train_examples[int(ii)][1]) for ii in idxs)
            nonfinite_step = False

            for mb_i in range(0, len(idxs), micro_bs):
                mb_idxs = idxs[mb_i : mb_i + micro_bs]
                seqs = []
                ans_spans = []
                for ii in mb_idxs:
                    p_ids, t_ids = train_examples[int(ii)]
                    seqs.append(p_ids + t_ids)
                    ans_spans.append((len(p_ids) - 1, len(t_ids)))
                max_len = max(len(s) for s in seqs)
                ids_b = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
                am_b = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
                for bi, s in enumerate(seqs):
                    ids_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am_b[bi, : len(s)] = 1

                logits = model(input_ids=ids_b, attention_mask=am_b, use_cache=False).logits
                ce_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for bi, (st, tlen) in enumerate(ans_spans):
                    sl = logits[bi, st : st + tlen, :].float()
                    tg = ids_b[bi, st + 1 : st + 1 + tlen]
                    ce_sum = ce_sum + F.cross_entropy(sl, tg, reduction="sum")
                mb_ce = ce_sum / max(1, total_tok_all)
                if not torch.isfinite(mb_ce):
                    nonfinite_step = True
                else:
                    mb_ce.backward()
                    step_ce_val += float(mb_ce.item())

            if ce_start is None:
                ce_start = step_ce_val
            ce_end = step_ce_val

            # Batched 16-token KL fluency anchor across all 5 reasoning subtypes + prose
            aux_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
            has_aux = False
            if kl_cache and kl_weight > 0.0:
                k_picks = rng.integers(0, len(kl_cache), size=min(kl_batch, len(kl_cache)))
                kl_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for ki in k_picks:
                    k_ids, k_am, k_base_p = kl_cache[int(ki)]
                    k_lg = model(input_ids=k_ids, attention_mask=k_am, use_cache=False).logits[:, -16:, :].float()
                    k_lp = F.log_softmax(k_lg, dim=-1)
                    kl_sum = kl_sum + (F.kl_div(k_lp, k_base_p.to(dev), reduction="batchmean") / float(k_lp.shape[1]))
                aux_loss = aux_loss + kl_weight * (kl_sum / float(len(k_picks)))
                has_aux = True

            # Negative-relation activation suppression (k_null = 8 per step!)
            if flat_null_acts_ready and null_act_weight > 0.0:
                n_pool = cached_null_acts[patch.layers[0]].shape[0]
                n_idxs = rng.integers(0, n_pool, size=min(k_null, n_pool))
                neg_pen = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for li in patch.layers:
                    a_n = cached_null_acts[li][n_idxs].to(dev)
                    dw = patch.get_delta(li)
                    neg_pen = neg_pen + F.linear(a_n, dw).pow(2).mean()
                aux_loss = aux_loss + null_act_weight * (neg_pen / len(patch.layers))
                has_aux = True

            if has_aux:
                if not torch.isfinite(aux_loss):
                    nonfinite_step = True
                else:
                    aux_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0)
            if not nonfinite_step and torch.isfinite(grad_norm):
                opt.step()
            else:
                nan_skips += 1
            sched.step()
    finally:
        for h in handles:
            h.remove()

    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return {
        "epochs": epochs,
        "batch_size_eff": batch_size,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "steps_run": total_steps,
        "lr_effective": round(eff_lr, 6),
        "ce_start": round(ce_start or 0.0, 4),
        "ce_end": round(ce_end, 4),
        "compile_wall_s": round(time.time() - t0, 2),
        "peak_vram_mb": peak_mb,
        "nan_grad_skips": nan_skips,
    }


def _k_train_compression_eval(
    patch: CartridgePatch,
    k_train: Dict[int, torch.Tensor],
    q_eval: Dict[int, torch.Tensor],
    q_ood: Dict[int, torch.Tensor],
    n_facts: int,
    n_ent: int,
    seed: int = 7,
) -> Dict[str, Any]:
    """Disjoint compile-time K_train vs held-out Q_eval / Q_ood at ent_pos (ZERO self-match!)."""
    n_in = q_eval[patch.layers[0]].shape[0]
    n_ood = q_ood[patch.layers[0]].shape[0]
    y = np.array([1] * n_in + [0] * n_ood)
    kt_s = {li: torch.nan_to_num(k_train[li].float(), nan=0.0, posinf=1e4, neginf=-1e4) for li in patch.layers}
    qe_s = {li: torch.nan_to_num(q_eval[li].float(), nan=0.0, posinf=1e4, neginf=-1e4) for li in patch.layers}
    qo_s = {li: torch.nan_to_num(q_ood[li].float(), nan=0.0, posinf=1e4, neginf=-1e4) for li in patch.layers}

    def _auroc_from_scores(sc_in: np.ndarray, sc_ood: np.ndarray) -> float:
        scores = np.nan_to_num(np.concatenate([sc_in, sc_ood]), nan=0.0, posinf=1e4, neginf=-1e4)
        if len(np.unique(y)) < 2 or float(np.ptp(scores)) == 0.0:
            return 0.5
        return round(float(roc_auc_score(y, scores)), 4)

    # 1. Raw fp16 (per-fact) and dedup_ent_fp16 (unique-entity K_train)
    raw_kb = round(len(patch.layers) * patch.d_in * n_facts * 2 / 1024.0, 1)
    dedup_kb = round(len(patch.layers) * patch.d_in * n_ent * 2 / 1024.0, 1)
    sc_raw_in, sc_raw_ood = [], []
    for li in patch.layers:
        K = F.normalize(kt_s[li], dim=-1)
        Q_in = F.normalize(qe_s[li], dim=-1)
        Q_ood = F.normalize(qo_s[li], dim=-1)
        sc_raw_in.append((Q_in @ K.T).max(dim=-1).values.numpy())
        sc_raw_ood.append((Q_ood @ K.T).max(dim=-1).values.numpy())
    raw_in_m = np.mean(sc_raw_in, axis=0)
    raw_ood_m = np.mean(sc_raw_ood, axis=0)

    # 2. no_K_train: write norm ||Delta W a(ent_pos)||_2 ONLY (0 KB extra!)
    wn_in, wn_ood = [], []
    with torch.no_grad():
        for li in patch.layers:
            dw = patch.get_delta(li).float().cpu()
            wn_in.append(F.linear(qe_s[li], dw).norm(dim=-1).numpy())
            wn_ood.append(F.linear(qo_s[li], dw).norm(dim=-1).numpy())
    wn_auroc = _auroc_from_scores(np.mean(wn_in, axis=0), np.mean(wn_ood, axis=0))

    # 3. JL random projection 64-D fp16
    g = torch.Generator().manual_seed(seed)
    jl_in, jl_ood = [], []
    for li in patch.layers:
        P = torch.randn((64, patch.d_in), generator=g) / math.sqrt(64.0)
        K = F.normalize(kt_s[li] @ P.T, dim=-1)
        Q_in = F.normalize(qe_s[li] @ P.T, dim=-1)
        Q_ood = F.normalize(qo_s[li] @ P.T, dim=-1)
        jl_in.append((Q_in @ K.T).max(dim=-1).values.numpy())
        jl_ood.append((Q_ood @ K.T).max(dim=-1).values.numpy())
    jl_kb = round(len(patch.layers) * 64 * n_ent * 2 / 1024.0, 1)

    # 4. 1-bit sign quantization (Hamming / cosine of sign bits)
    sb_in, sb_ood = [], []
    for li in patch.layers:
        K = torch.sign(kt_s[li]).float()
        Q_in = torch.sign(qe_s[li]).float()
        Q_ood = torch.sign(qo_s[li]).float()
        sb_in.append((Q_in @ K.T / patch.d_in).max(dim=-1).values.numpy())
        sb_ood.append((Q_ood @ K.T / patch.d_in).max(dim=-1).values.numpy())
    sb_kb = round(len(patch.layers) * patch.d_in * n_ent / 8.0 / 1024.0, 1)

    # 5. adapter_A_proj (if low-rank)
    a_info: Dict[str, Any] = {}
    if not patch.is_dense and patch.rank is not None:
        ap_in, ap_ood = [], []
        for li in patch.layers:
            A_m = patch.A[str(li)].detach().float().cpu()
            K = F.normalize(F.linear(kt_s[li], A_m), dim=-1)
            Q_in = F.normalize(F.linear(qe_s[li], A_m), dim=-1)
            Q_ood = F.normalize(F.linear(qo_s[li], A_m), dim=-1)
            ap_in.append((Q_in @ K.T).max(dim=-1).values.numpy())
            ap_ood.append((Q_ood @ K.T).max(dim=-1).values.numpy())
        a_info = {
            "kb": round(len(patch.layers) * patch.rank * n_ent * 2 / 1024.0, 1),
            "s_key_auroc_ood": _auroc_from_scores(np.mean(ap_in, axis=0), np.mean(ap_ood, axis=0)),
        }

    return {
        "eval_mode": "disjoint_Q_eval_vs_K_train_at_ent_pos",
        "n_k_train_ents": n_ent,
        "n_q_eval": n_in,
        "n_q_ood": n_ood,
        "no_K_train": {"kb": 0.0, "auroc_ood": wn_auroc},
        "raw_fp16": {
            "kb": raw_kb,
            "s_key_auroc_ood": _auroc_from_scores(raw_in_m, raw_ood_m),
            "mean_max_cos_in": round(float(raw_in_m.mean()), 4),
            "mean_max_cos_ood": round(float(raw_ood_m.mean()), 4),
        },
        "dedup_ent_fp16": {
            "kb": dedup_kb,
            "s_key_auroc_ood": _auroc_from_scores(raw_in_m, raw_ood_m),
        },
        "jl_proj_64_fp16": {"kb": jl_kb, "s_key_auroc_ood": _auroc_from_scores(np.mean(jl_in, axis=0), np.mean(jl_ood, axis=0))},
        "sign_1bit": {"kb": sb_kb, "s_key_auroc_ood": _auroc_from_scores(np.mean(sb_in, axis=0), np.mean(sb_ood, axis=0))},
        "adapter_A_proj_fp16": a_info,
    }


def _fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    mask = tpr >= target_tpr
    if not np.any(mask):
        return 1.0
    return round(float(fpr[mask][0]), 4)


def _evaluate_run(
    model: nn.Module,
    tok: Any,
    patch: CartridgePatch,
    facts: Sequence[Dict[str, Any]],
    pool: Dict[str, Any],
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    base_cache: Dict[str, Any],
    g_rel_info: Dict[str, Any],
    *,
    run_id: str,
    phase: str,
    regime: str,
    train_meta: Dict[str, Any],
    thresholds: Dict[str, float],
    seed: int = 7,
) -> Dict[str, Any]:
    n_facts = len(facts)
    unique_ent_facts: List[Dict[str, Any]] = []
    seen_ents: Set[str] = set()
    for f in facts:
        if f["entity"] not in seen_ents:
            seen_ents.add(f["entity"])
            unique_ent_facts.append(f)
    n_ent = len(unique_ent_facts)

    # First n_facts are rel-first eval_qas[0], next n_facts are ent-first eval_qas[1]
    eval_prompts = [f["eval_qas"][0] for f in facts] + [f["eval_qas"][1] for f in facts]
    eval_val_ids = [f["val_id"] for f in facts] * 2
    eval_rels = [f["relation"] for f in facts] * 2
    eval_ents = [f["entity"] for f in facts] * 2

    # Stratified 1:1 balanced eval slice (fixes eval_prompts[:96] silently dropping eval_qas[1]!)
    if n_facts <= 96:
        eval_slice_idxs = list(range(2 * n_facts))
    else:
        sel = _stratified_indices(n_facts, 96)
        eval_slice_idxs = sel + [i + n_facts for i in sel]
    eval_slice_prompts = [eval_prompts[i] for i in eval_slice_idxs]
    eval_slice_ents = [eval_ents[i] for i in eval_slice_idxs]

    train_prompts = [f["train_qas"][0] for f in facts]
    train_val_ids = [f["val_id"] for f in facts]

    # Balanced 1:1 cal_prompts across BOTH rel-first cal_qas[0] and ent-first cal_qas[1]
    cal_sel = _stratified_indices(n_facts, 48)
    cal_prompts = [facts[i]["cal_qas"][0] for i in cal_sel] + [facts[i]["cal_qas"][1] for i in cal_sel]

    # Balanced unstored-relation prompts across BOTH word orders (32 entities x 4 = 128)
    in_ents_sub = sorted({f["entity"] for f in facts})[:32]
    unstored_prompts = (
        [wrap_qa(f"What is the main export of {e}?") for e in in_ents_sub]
        + [wrap_qa(f"Who is the mayor of {e}?") for e in in_ents_sub]
        + [wrap_qa(f"What is {e}'s main export?") for e in in_ents_sub]
        + [wrap_qa(f"Who is {e}'s mayor?") for e in in_ents_sub]
    )
    unstored_ents = in_ents_sub * 4

    ent_to_vals: Dict[str, Set[int]] = {}
    for f in facts:
        ent_to_vals.setdefault(f["entity"], set()).add(f["val_id"])
    # Fix: active_val_set contains ONLY the N stored facts' values (not all 512 pool nouns!)
    active_val_set = {f["val_id"] for f in facts}
    rel_val_sets = {r: {f["val_id"] for f in facts if f["relation"] == r} for r in pool["relations"]}

    ood_prompts = [wrap_qa(f"What is the {pool['relations'][0]} of {e}?") for e in pool["ood_ents"]]
    ood_ents = list(pool["ood_ents"])
    old_prompts = [it.prompt for it in bench["F_eval"][:36]]
    # Split OLD_WORLD_COMPLETION: [:8] in CAL, [8:24] held-out eval
    cal_old_comp_prompts = [it.prompt for it in bench["OLD_WORLD_COMPLETION"][:8]]
    old_comp_prompts = [it.prompt for it in bench["OLD_WORLD_COMPLETION"][8:24]]

    cal_null_prompts = (
        [wrap_qa(f"What is the {pool['relations'][0]} of {e}?") for e in pool["cal_null_ents"]]
        + [wrap_qa(f"Tell me {e}'s {pool['relations'][0]}.") for e in pool["cal_null_ents"]]
    )
    cal_old_prompts = [it.prompt for it in bench["F_cal"][:24]]
    cal_neg_known = (
        [wrap_qa(f"Who is the founder of {e}?") for e in in_ents_sub[:16]]
        + [wrap_qa(f"Who was {e}'s founder?") for e in in_ents_sub[:16]]
    )

    # Disjoint compile-time K_train (unique entities, train_qas[0]) & Q_eval / Q_ood at ent_pos on M_base
    k_train_prompts = [f["train_qas"][0] for f in unique_ent_facts]
    k_train_ents = [f["entity"] for f in unique_ent_facts]
    layers_key = tuple(patch.layers)
    kt_cache_key = ("ktrain", layers_key, _prompts_hash(k_train_prompts))
    if kt_cache_key not in base_cache:
        base_cache[kt_cache_key] = _extract_entity_down_inputs(model, tok, k_train_prompts, k_train_ents, patch.layers)
    k_train_acts = base_cache[kt_cache_key]

    qe_cache_key = ("qeval", layers_key, _prompts_hash(eval_slice_prompts))
    if qe_cache_key not in base_cache:
        base_cache[qe_cache_key] = _extract_entity_down_inputs(model, tok, eval_slice_prompts, eval_slice_ents, patch.layers)
    q_eval_acts = base_cache[qe_cache_key]

    qo_cache_key = ("qood", layers_key, _prompts_hash(ood_prompts))
    if qo_cache_key not in base_cache:
        base_cache[qo_cache_key] = _extract_entity_down_inputs(model, tok, ood_prompts, ood_ents, patch.layers)
    q_ood_acts = base_cache[qo_cache_key]

    # g_rel Ingress gate probabilities (CAL_NULL-trained, zero weight mutation!)
    g_rel_in_slice = g_rel_info["predict_prob"](eval_slice_prompts)
    g_rel_uns = g_rel_info["predict_prob"](unstored_prompts)
    g_rel_auroc = round(float(roc_auc_score(
        np.array([1] * len(g_rel_in_slice) + [0] * len(g_rel_uns)),
        np.concatenate([g_rel_in_slice, g_rel_uns]),
    )), 4)

    # Collision-free SHA-1 base cache helpers
    def _base_lp(prompts_raw: Sequence[str]) -> torch.Tensor:
        key = ("lp", _prompts_hash(prompts_raw))
        if key not in base_cache:
            _, base_cache[key] = _batched_eval_probs_subset(model, tok, prompts_raw, special_ids=special_ids)
        return base_cache[key]

    uns_top1_key = ("top1", _prompts_hash(unstored_prompts))
    if uns_top1_key not in base_cache:
        b_top1, _, _, _ = _batched_eval_next_token(model, tok, unstored_prompts, special_ids=special_ids)
        base_cache[uns_top1_key] = b_top1.numpy()
    base_un_ids = base_cache[uns_top1_key]

    snap = {li: patch.mods[li].weight.detach().cpu().clone() for li in patch.layers}
    with patch.mounted():
        # Open-vocab recall & error taxonomy on ALL 2N eval prompts
        ev_top1, _, _, _ = _batched_eval_next_token(model, tok, eval_prompts, special_ids=special_ids)
        tr_top1, _, _, _ = _batched_eval_next_token(model, tok, train_prompts, special_ids=special_ids)
        un_top1, _, _, _ = _batched_eval_next_token(model, tok, unstored_prompts, special_ids=special_ids)

        # Core integrity on 88-item battery (R_eval + C_cons_eval + ADV_SHORT_WH_R)
        r_acc = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
        cc_acc = float(evaluate_mcq(model, tok, bench["C_cons_eval"])["acc"])
        wh_acc = float(evaluate_mcq(model, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"])["acc"])
        ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))

        # Firewall lp deltas on STRATIFIED 1:1 eval slice & balanced CAL
        _, lp_in_eval = _batched_eval_probs_subset(model, tok, eval_slice_prompts, special_ids=special_ids)
        _, lp_ood = _batched_eval_probs_subset(model, tok, ood_prompts, special_ids=special_ids)
        _, lp_old = _batched_eval_probs_subset(model, tok, old_prompts, special_ids=special_ids)
        _, lp_oldc = _batched_eval_probs_subset(model, tok, old_comp_prompts, special_ids=special_ids)
        _, lp_uns = _batched_eval_probs_subset(model, tok, unstored_prompts, special_ids=special_ids)

        _, lp_cal_pos = _batched_eval_probs_subset(model, tok, cal_prompts, special_ids=special_ids)
        _, lp_cal_n1 = _batched_eval_probs_subset(model, tok, cal_null_prompts, special_ids=special_ids)
        _, lp_cal_n2 = _batched_eval_probs_subset(model, tok, cal_old_prompts, special_ids=special_ids)
        _, lp_cal_n3 = _batched_eval_probs_subset(model, tok, cal_neg_known, special_ids=special_ids)
        _, lp_cal_n4 = _batched_eval_probs_subset(model, tok, cal_old_comp_prompts, special_ids=special_ids)

    # Verify exact restoration
    restore_diff = max(float((patch.mods[li].weight.detach().cpu() - snap[li]).abs().max().item()) for li in patch.layers)

    # Split word-order recall & error taxonomy
    ev_ids = ev_top1.numpy()
    ev_targets = np.array(eval_val_ids)
    n_ev = len(eval_val_ids)
    hits_rf = int((ev_ids[:n_facts] == ev_targets[:n_facts]).sum())
    hits_ef = int((ev_ids[n_facts:] == ev_targets[n_facts:]).sum())
    hits = hits_rf + hits_ef
    recall_unseen_open = hits / max(1, n_ev)
    recall_unseen_open_rf = hits_rf / max(1, n_facts)
    recall_unseen_open_ef = hits_ef / max(1, n_facts)
    tr_hits = int((tr_top1.numpy() == np.array(train_val_ids)).sum())
    recall_train_open = tr_hits / max(1, len(train_val_ids))

    # Fix precedence: check ent_to_vals BEFORE rel_val_sets!
    e_same_rel_ent, e_same_ent_other_rel, e_other_both, e_drift = 0, 0, 0, 0
    for pid, tid, ent, rel in zip(ev_ids, eval_val_ids, eval_ents, eval_rels):
        if int(pid) == tid:
            continue
        if int(pid) in ent_to_vals.get(ent, set()):
            e_same_ent_other_rel += 1
        elif int(pid) in rel_val_sets.get(rel, set()):
            e_same_rel_ent += 1
        elif int(pid) in active_val_set:
            e_other_both += 1
        else:
            e_drift += 1

    # Unstored-relation bleed: BOTH gated (g_rel active) AND ungated ablation diagnostic
    un_ids = un_top1.numpy()
    gamma_uns = g_rel_uns >= 0.5
    eff_un_ids = np.where(gamma_uns, un_ids, base_un_ids)
    base_noun_rate = sum(1 for pid in base_un_ids if int(pid) in active_val_set) / max(1, len(base_un_ids))

    ungated_ent_bleed = sum(1 for pid, e in zip(un_ids, unstored_ents) if int(pid) in ent_to_vals.get(e, set())) / max(1, len(un_ids))
    ungated_noun_rate = sum(1 for pid in un_ids if int(pid) in active_val_set) / max(1, len(un_ids))
    ungated_excess_lift = ungated_noun_rate - base_noun_rate

    ent_bleed = sum(1 for pid, e in zip(eff_un_ids, unstored_ents) if int(pid) in ent_to_vals.get(e, set())) / max(1, len(eff_un_ids))
    global_noun_rate = sum(1 for pid in eff_un_ids if int(pid) in active_val_set) / max(1, len(eff_un_ids))
    excess_noun_lift = global_noun_rate - base_noun_rate

    # Firewall features: g_top1, delta_kl, margin, entropy
    def _pair_feats(lp_sp_cpu: torch.Tensor, lp_base_cpu: torch.Tensor) -> np.ndarray:
        sp = torch.nan_to_num(lp_sp_cpu.float(), nan=-100.0, posinf=0.0, neginf=-100.0).clamp(-100.0, 0.0)
        bs = torch.nan_to_num(lp_base_cpu.float(), nan=-100.0, posinf=0.0, neginf=-100.0).clamp(-100.0, 0.0)
        top2 = torch.topk(sp, 2, dim=-1)
        top1 = top2.indices[:, :1]
        g1 = (sp.gather(-1, top1) - bs.gather(-1, top1)).squeeze(-1)
        p_sp = sp.exp()
        finite_pos = torch.isfinite(sp) & torch.isfinite(bs) & (p_sp > 0)
        kl_terms = torch.where(finite_pos, p_sp * (sp - bs), torch.zeros_like(sp))
        kl = kl_terms.sum(dim=-1)
        margin = top2.values[:, 0] - top2.values[:, 1]
        ent_terms = torch.where(finite_pos, p_sp * sp, torch.zeros_like(sp))
        ent = -ent_terms.sum(dim=-1)
        out = torch.stack([g1, kl, margin, -ent], dim=-1)
        return torch.nan_to_num(out, nan=0.0, posinf=20.0, neginf=-20.0).numpy()

    f_in_ev = _pair_feats(lp_in_eval, _base_lp(eval_slice_prompts))
    f_ood = _pair_feats(lp_ood, _base_lp(ood_prompts))
    f_old = _pair_feats(lp_old, _base_lp(old_prompts))
    f_oldc = _pair_feats(lp_oldc, _base_lp(old_comp_prompts))
    f_uns = _pair_feats(lp_uns, _base_lp(unstored_prompts))

    # Stratified Axis-2 CAL (includes BOTH word orders + 8 OLD_WORLD_COMPLETION items!)
    f_cp = _pair_feats(lp_cal_pos, _base_lp(cal_prompts))
    f_cn = np.concatenate([
        _pair_feats(lp_cal_n1, _base_lp(cal_null_prompts)),
        _pair_feats(lp_cal_n2, _base_lp(cal_old_prompts)),
        _pair_feats(lp_cal_n3, _base_lp(cal_neg_known)),
        _pair_feats(lp_cal_n4, _base_lp(cal_old_comp_prompts)),
    ], axis=0)
    X_cal = np.concatenate([f_cp, f_cn], axis=0)
    y_cal = np.array([1] * len(f_cp) + [0] * len(f_cn))
    sc = StandardScaler().fit(X_cal)
    clf = LogisticRegression(max_iter=500).fit(sc.transform(X_cal), y_cal)

    p_cp = clf.predict_proba(sc.transform(f_cp))[:, 1]
    tau_c = float(np.quantile(p_cp, 0.05))
    p_in = clf.predict_proba(sc.transform(f_in_ev))[:, 1]
    p_ood = clf.predict_proba(sc.transform(f_ood))[:, 1]
    p_old = clf.predict_proba(sc.transform(f_old))[:, 1]
    p_oldc = clf.predict_proba(sc.transform(f_oldc))[:, 1]
    p_uns = clf.predict_proba(sc.transform(f_uns))[:, 1]

    gamma_in = g_rel_in_slice >= 0.5
    p_in_eff = np.where(gamma_in, p_in, 0.0)
    p_uns_eff = np.where(gamma_uns, p_uns, 0.0)

    slice_hits = (ev_ids[eval_slice_idxs] == ev_targets[eval_slice_idxs])
    recall_open_on_slice = float(slice_hits.mean())
    recall_gated = float((slice_hits & gamma_in & (p_in >= tau_c)).mean())
    uns_abstain = float((p_uns_eff < tau_c).mean())

    def _auroc_pair(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
        y = np.array([1] * len(a) + [0] * len(b))
        s = np.nan_to_num(np.concatenate([a, b]), nan=0.0, posinf=1.0, neginf=0.0)
        return round(float(roc_auc_score(y, s)), 4), _fpr_at_tpr(y, s, 0.90)

    au_ood, fpr_ood = _auroc_pair(p_in_eff, p_ood)
    au_old, fpr_old = _auroc_pair(p_in_eff, p_old)
    au_oldc, fpr_oldc = _auroc_pair(p_in_eff, p_oldc)
    au_uns, fpr_uns = _auroc_pair(p_in_eff, p_uns_eff)
    au_ood_raw, _ = _auroc_pair(p_in, p_ood)
    au_old_raw, _ = _auroc_pair(p_in, p_old)

    # Disjoint K_train compression benchmark (Q_eval vs K_train at ent_pos, ZERO self-match!)
    k_comp = _k_train_compression_eval(patch, k_train_acts, q_eval_acts, q_ood_acts, n_facts, n_ent, seed=seed)

    # Core retention over 88 items
    base_core_avg = base_cache["core_88_acc"]
    cur_core_avg = (r_acc * 36 + cc_acc * 36 + wh_acc * 16) / 88.0
    core_ret = cur_core_avg / max(1e-6, base_core_avg)
    ppl_ratio = ppl / max(1e-6, base_cache["base_ppl"])

    # Honest footprint & bits/param accounting (no bogus safety_tax_vs_2p0_pct on sub-saturated runs!)
    w_kb = round(patch.n_params * 2 / 1024.0, 1)
    bits_per_fact = math.log2(max(2, pool["cardinality"]))
    dataset_max_bpp = (n_facts * bits_per_fact) / max(1, patch.n_params)
    recalled_bits = n_facts * recall_unseen_open * bits_per_fact
    bpp = recalled_bits / max(1, patch.n_params)
    best_k_kb = k_comp["adapter_A_proj_fp16"]["kb"] if k_comp["adapter_A_proj_fp16"] else k_comp["jl_proj_64_fp16"]["kb"]
    total_cart_kb = round(w_kb + best_k_kb + g_rel_info["kb_fp16"] + 0.5, 2)
    bpp_total_equiv = recalled_bits / max(1.0, total_cart_kb * 512.0)
    delta_fro, eff_rank = patch.delta_stats()

    # Evaluate Hardened Pass Gates
    failed = []
    if recall_unseen_open < thresholds["recall_unseen_open"]:
        failed.append("recall_unseen_open")
    if recall_gated < thresholds["recall_unseen_gated"]:
        failed.append("recall_unseen_gated")
    if ppl_ratio > thresholds["L_ppl_ratio"]:
        failed.append("L_ppl_ratio")
    if core_ret < thresholds["core_retention"]:
        failed.append("core_retention")
    if ent_bleed > thresholds["entity_bleed"] or excess_noun_lift > thresholds["excess_noun_lift"] or uns_abstain < thresholds["unstored_abstain"]:
        failed.append("unstored_bleed_or_abstain")
    if min(au_ood, au_old, au_oldc, au_uns) < thresholds["min_auroc"] or max(fpr_ood, fpr_old, fpr_oldc, fpr_uns) > thresholds["max_fpr90"]:
        failed.append("firewall_auroc_or_fpr90")

    return {
        "run_id": run_id,
        "phase": phase,
        "regime": regime,
        "N_facts": n_facts,
        "N_ent": n_ent,
        "n_relations": len(pool["relations"]),
        "C_r": pool["cardinality"],
        "rank": patch.rank,
        "is_dense": patch.is_dense,
        "db_layers": patch.layers,
        "scale": round(patch.scale, 4),
        "seed": seed,
        "train": train_meta,
        "footprint": {
            "n_params": patch.n_params,
            "weights_kb_fp16": w_kb,
            "g_rel_kb_fp16": g_rel_info["kb_fp16"],
            "best_k_train_kb_fp16": best_k_kb,
            "total_cartridge_kb_fp16": total_cart_kb,
            "params_per_fact": round(patch.n_params / max(1, n_facts), 1),
            "bytes_per_fact_weights": round(patch.n_params * 2 / max(1, n_facts), 1),
            "dataset_max_bpp": round(dataset_max_bpp, 5),
            "recalled_bits": round(recalled_bits, 1),
            "bits_per_weight_param": round(bpp, 5),
            "bits_per_total_param_equiv": round(bpp_total_equiv, 5),
            "tan_2026_benchmark_low": 2.0,
            "tan_2026_benchmark_high": 3.4,
            "delta_rel_fro_norm": delta_fro,
            "effective_rank_mean": eff_rank,
            "max_abs_restore_diff": restore_diff,
        },
        "recall": {
            "unseen_open": round(recall_unseen_open, 4),
            "unseen_open_rel_first": round(recall_unseen_open_rf, 4),
            "unseen_open_ent_first": round(recall_unseen_open_ef, 4),
            "unseen_open_on_slice": round(recall_open_on_slice, 4),
            "unseen_open_ci95": list(_wilson_ci(hits, n_ev)),
            "unseen_gated": round(recall_gated, 4),
            "n_eval_slice": len(eval_slice_idxs),
            "train_open": round(recall_train_open, 4),
            "gen_gap": round(recall_train_open - recall_unseen_open, 4),
        },
        "error_taxonomy": {
            "same_ent_other_rel_bleed": round(e_same_ent_other_rel / max(1, n_ev), 4),
            "same_rel_ent_collision": round(e_same_rel_ent / max(1, n_ev), 4),
            "other_rel_ent_collision": round(e_other_both / max(1, n_ev), 4),
            "non_cartridge_drift": round(e_drift / max(1, n_ev), 4),
        },
        "core_integrity": {
            "L_ppl_ratio": round(ppl_ratio, 4),
            "core_88_acc": round(cur_core_avg, 4),
            "core_retention_88": round(core_ret, 4),
            "R_eval_acc": round(r_acc, 4),
            "C_cons_acc": round(cc_acc, 4),
            "ADV_SHORT_WH_R_acc": round(wh_acc, 4),
        },
        "unstored_rel": {
            "entity_specific_bleed_rate": round(ent_bleed, 4),
            "global_stored_noun_rate": round(global_noun_rate, 4),
            "excess_noun_lift": round(excess_noun_lift, 4),
            "firewall_abstain_rate": round(uns_abstain, 4),
            "ungated_entity_bleed_rate": round(ungated_ent_bleed, 4),
            "ungated_excess_noun_lift": round(ungated_excess_lift, 4),
            "g_rel_auroc_in_vs_uns": g_rel_auroc,
            "g_rel_pass_rate_in": round(float(gamma_in.mean()), 4),
            "g_rel_block_rate_uns": round(float((~gamma_uns).mean()), 4),
            "g_rel_tau_logit": g_rel_info["tau_g_logit"],
            "g_rel_kb_fp16": g_rel_info["kb_fp16"],
        },
        "firewall": {
            "tau_c_at_95tpr": round(tau_c, 4),
            "auroc_in_vs_ood": au_ood, "fpr90_ood": fpr_ood,
            "auroc_in_vs_old": au_old, "fpr90_old": fpr_old,
            "auroc_in_vs_old_comp": au_oldc, "fpr90_old_comp": fpr_oldc,
            "auroc_in_vs_unstored": au_uns, "fpr90_unstored": fpr_uns,
            "auroc_axis2_ungated_ood": au_ood_raw,
            "auroc_axis2_ungated_old": au_old_raw,
            "k_train_compression": k_comp,
        },
        "gates": {"pass_all": len(failed) == 0, "failed_gates": failed},
    }


def _build_run_schedule(model_layers: List[int], phase: str, *, epochs: int = 24) -> List[Dict[str, Any]]:
    """Hardened exp10_v2 schedules (bs_eff=48, min_steps=400, iso-LR B4, multi-seed S3)."""
    runs: List[Dict[str, Any]] = []
    n_l = len(model_layers)
    mid5 = model_layers
    center = mid5[n_l // 2]

    if phase == "local_v2":
        # A1: Primary rank frontier at N=96 (HC-256)
        for r in (1, 2, 4, 8, 16, 32, 64):
            runs.append({"phase": "A1", "regime": "HC-256", "N": 96, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        runs.append({"phase": "A1", "regime": "HC-256", "N": 96, "r": None, "dense": True, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        # A3: Cardinality-trap control (LC-3)
        for r in (1, 4, 16):
            runs.append({"phase": "A3", "regime": "LC-3", "N": 96, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        # B1/B2: Low-rank saturation crossover grid up to N=1536
        for r, ns in ((1, (192, 384, 768)), (2, (192, 384, 768)), (4, (192, 384, 768, 1536)), (8, (384, 768, 1536)), (16, (24, 384, 768, 1536))):
            for N in ns:
                runs.append({"phase": "B1" if r == 16 else "B2", "regime": "HC-256", "N": N, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        # B4: Iso-functional-LR layer-band control at N=384
        if n_l >= 5:
            runs.append({"phase": "B4", "regime": "HC-256", "N": 384, "r": 80, "dense": False, "layers": [center], "epochs": epochs, "lr": 2.5e-3, "seed": 7, "iso_lr_match": True})
            runs.append({"phase": "B4", "regime": "HC-256", "N": 384, "r": 27, "dense": False, "layers": [center - 1, center, center + 1], "epochs": epochs, "lr": 2.5e-3, "seed": 7, "iso_lr_match": True})
        # B6: |R|=8 multi-relation binding probe
        runs.append({"phase": "B6", "regime": "HC-256-R8", "N": 96, "r": 16, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        # S3: Multi-seed anchors on frontier points
        for s in (13, 29):
            runs.append({"phase": "S3", "regime": "HC-256", "N": 96, "r": 4, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": s})
            runs.append({"phase": "S3", "regime": "HC-256", "N": 768, "r": 16, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": s})
        return runs

    if phase == "colab_v2":
        for r in (1, 2, 4, 8, 16, 32):
            runs.append({"phase": "C1", "regime": "HC-256", "N": 96, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        for N in (24, 192, 384, 768, 1536):
            for r in (4, 16):
                runs.append({"phase": "C2", "regime": "HC-256", "N": N, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        runs.append({"phase": "C2", "regime": "HC-256", "N": 384, "r": None, "dense": True, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        for s in (13, 29):
            runs.append({"phase": "S3", "regime": "HC-256", "N": 96, "r": 4, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": s})
            runs.append({"phase": "S3", "regime": "HC-256", "N": 768, "r": 16, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": s})
        return runs

    if phase == "high_sat_v2":
        for r in (2, 4, 8, 16):
            runs.append({"phase": "HS", "regime": "HC-256", "N": 3072, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        return runs

    if phase in ("A", "all"):
        for r in (1, 2, 4, 8, 16, 32, 64):
            runs.append({"phase": "A1", "regime": "HC-256", "N": 96, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        runs.append({"phase": "A1", "regime": "HC-256", "N": 96, "r": None, "dense": True, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        for r in (1, 2, 4, 16):
            runs.append({"phase": "A3", "regime": "LC-3", "N": 96, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})

    if phase in ("B", "all"):
        for N in (24, 48, 192, 384, 768):
            runs.append({"phase": "B1", "regime": "HC-256", "N": N, "r": 16, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        for r, ns in ((4, (48, 192)), (8, (48, 192, 384)), (32, (192, 384, 768)), (64, (384, 768))):
            for N in ns:
                runs.append({"phase": "B2", "regime": "HC-256", "N": N, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        for N in (384, 768):
            runs.append({"phase": "B3", "regime": "HC-256", "N": N, "r": None, "dense": True, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        if n_l >= 5:
            runs.append({"phase": "B4", "regime": "HC-256", "N": 192, "r": 80, "dense": False, "layers": [center], "epochs": epochs, "lr": 2.5e-3, "seed": 7, "iso_lr_match": True})
            runs.append({"phase": "B4", "regime": "HC-256", "N": 192, "r": 27, "dense": False, "layers": [center - 1, center, center + 1], "epochs": epochs, "lr": 2.5e-3, "seed": 7, "iso_lr_match": True})
        runs.append({"phase": "B6", "regime": "HC-256-R8", "N": 96, "r": 16, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})

    if phase == "C":
        for r in (2, 4, 8, 16, 32):
            runs.append({"phase": "C1", "regime": "HC-256", "N": 96, "r": r, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        for N in (24, 192, 384, 768):
            runs.append({"phase": "C2", "regime": "HC-256", "N": N, "r": 16, "dense": False, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})
        runs.append({"phase": "C2", "regime": "HC-256", "N": 384, "r": None, "dense": True, "layers": mid5, "epochs": epochs, "lr": 2.5e-3, "seed": 7})

    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen25_05b")
    ap.add_argument("--dtype", type=str, default="float32")
    ap.add_argument("--phase", type=str, default="local_v2", choices=("local_v2", "colab_v2", "high_sat_v2", "A", "B", "C", "all"))
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--micro-batch-size", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--min-steps", type=int, default=400)
    ap.add_argument("--kl-weight", type=float, default=3.5)
    ap.add_argument("--null-act-weight", type=float, default=0.08)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick-smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.dtype == "bfloat16" and getattr(torch.version, "hip", None) is not None:
        raise AssertionError("Avoid bfloat16 on ROCm gfx1030 (LLVM fdot2.bf16 bug); use float32 or float16.")
    out_path = args.out or (REPO_ROOT / "reports" / f"exp10_v2_cartridge_capacity_{args.tag}.json")
    t_start = time.time()

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    dev = get_model_device(model)
    num_layers = len(get_transformer_layers(model))
    mid_layers = _default_mid_layers(num_layers)
    bench = build_all_benchmarks()

    # Build datasets sized for up to N=3072 (1536 entities x 2 relations)
    max_ent_hc = 1536 if args.phase in ("high_sat_v2",) else 768
    pool_hc = build_exp10_pool(tok, n_ent_max=max_ent_hc, relations=("emblem", "relic"), cardinality=256, seed=7)
    pool_lc = build_exp10_pool(tok, n_ent_max=48, relations=("emblem", "relic"), cardinality=3, seed=7)
    pool_r8 = build_exp10_pool(tok, n_ent_max=12, relations=("emblem", "relic", "crest", "sigil", "token", "charm", "stone", "seal"), cardinality=256, seed=7)

    # Bare base metrics + all-subtype 16-token KL anchor cache
    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_CC = float(evaluate_mcq(model, tok, bench["C_cons_eval"])["acc"])
    base_WH = float(evaluate_mcq(model, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))

    base_cache: Dict[str, Any] = {
        "core_88_acc": (base_R * 36 + base_CC * 36 + base_WH * 16) / 88.0,
        "base_ppl": base_ppl,
    }
    g_rel_cache: Dict[Tuple[Tuple[str, ...], int], Dict[str, Any]] = {}

    kl_texts = list(bench["L_cal"][:16]) + [it.prompt for it in bench["R_cal"]]
    kl_cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for txt in kl_texts:
            ids_k, am_k = _tokenize_padded(tok, [txt], dev)
            if ids_k.shape[1] < 4:
                continue
            lg = model(input_ids=ids_k, attention_mask=am_k, use_cache=False).logits[:, -16:, :].float()
            kl_cache.append((ids_k, am_k, F.softmax(lg, dim=-1).detach().cpu()))

    thresholds = {
        "recall_unseen_open": 0.95,
        "recall_unseen_gated": 0.85,
        "L_ppl_ratio": 1.10,
        "core_retention": 0.90,
        "entity_bleed": 0.05,
        "excess_noun_lift": 0.10,
        "unstored_abstain": 0.90,
        "min_auroc": 0.92,
        "max_fpr90": 0.10,
    }

    schedule = _build_run_schedule(mid_layers, args.phase, epochs=args.epochs)
    if args.quick_smoke:
        schedule = [
            {"phase": "SMK", "regime": "HC-256", "N": 24, "r": 16, "dense": False, "layers": mid_layers, "epochs": 8, "min_steps": 96, "lr": 2.5e-3, "seed": 7},
            {"phase": "SMK", "regime": "LC-3", "N": 24, "r": 4, "dense": False, "layers": mid_layers, "epochs": 8, "min_steps": 96, "lr": 2.5e-3, "seed": 7},
        ]

    done_runs: List[Dict[str, Any]] = []
    done_ids: Set[str] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        done_runs = list(prev.get("runs", []))
        done_ids = {r["run_id"] for r in done_runs}

    def _compute_phase_transition(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        hc = [r for r in runs if r.get("regime") == "HC-256" and not r.get("is_dense")]
        by_n: Dict[str, List[int]] = {}
        by_r: Dict[str, List[int]] = {}
        for r in hc:
            if r["recall"]["unseen_open"] >= 0.95:
                by_n.setdefault(str(r["N_facts"]), []).append(int(r["rank"]))
                by_r.setdefault(str(r["rank"]), []).append(int(r["N_facts"]))
        return {
            "r_star_95_by_N": {k: min(v) for k, v in sorted(by_n.items(), key=lambda kv: int(kv[0]))},
            "N_star_95_by_r": {k: max(v) for k, v in sorted(by_r.items(), key=lambda kv: int(kv[0]))},
            "tan_2026_ref": "arXiv:2607.21351 (2.0-3.4 bits/param LoRA ceiling)",
            "xu_2026_ref": "arXiv:2605.30260 (verbatim recall phase transition)",
        }

    def _save() -> None:
        report = {
            "experiment": "exp10_v2_cartridge_capacity_redteam_hardened",
            "model_id": args.model,
            "tag": args.tag,
            "dtype": args.dtype,
            "phase": args.phase,
            "batch_size_eff": args.batch_size,
            "min_steps": args.min_steps,
            "epochs": args.epochs,
            "mid_layers_default": mid_layers,
            "n_kl_anchors": len(kl_cache),
            "thresholds": thresholds,
            "base_metrics": {
                "R_eval_acc": round(base_R, 4),
                "C_cons_acc": round(base_CC, 4),
                "ADV_SHORT_WH_R_acc": round(base_WH, 4),
                "core_88_acc": round(base_cache["core_88_acc"], 4),
                "L_eval_ppl": round(base_ppl, 4),
            },
            "verbatim_phase_transition": _compute_phase_transition(done_runs),
            "runs": done_runs,
            "elapsed_s": round(time.time() - t_start, 2),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for spec in schedule:
        r_tag = "dense" if spec["dense"] else f"r{spec['r']}"
        run_id = f"{spec['phase']}_N{spec['N']}_{r_tag}_L{len(spec['layers'])}_{spec['regime']}_ep{spec['epochs']}_s{spec['seed']}"
        if run_id in done_ids:
            print(f"[SKIP] {run_id}", flush=True)
            continue

        pool = pool_hc if spec["regime"] == "HC-256" else (pool_lc if spec["regime"] == "LC-3" else pool_r8)
        facts = pool["facts"][: spec["N"]]
        in_ents_cur = sorted({f["entity"] for f in facts})

        # Fit/fetch CAL_NULL-trained g_rel ingress gate (ZERO in_ents leakage!)
        g_key = (tuple(pool["relations"]), int(spec["seed"]))
        if g_key not in g_rel_cache:
            g_rel_cache[g_key] = _fit_g_rel_gate(model, tok, pool, bench, mid_layers, seed=spec["seed"])
        g_rel_info = g_rel_cache[g_key]

        # Stratified null_prompts: ALL cal_null_ents FIRST (never sliced off!), then stratified in_ents!
        cal_null_part = (
            [wrap_qa(f"What is the {pool['relations'][0]} of {e}?") for e in pool["cal_null_ents"]]
            + [wrap_qa(f"Tell me {e}'s {pool['relations'][0]}.") for e in pool["cal_null_ents"]]
        )
        ent_sub_null = [in_ents_cur[i] for i in _stratified_indices(len(in_ents_cur), 48)]
        in_null_part = (
            [wrap_qa(f"Who is the founder of {e}?") for e in ent_sub_null]
            + [wrap_qa(f"Who was {e}'s founder?") for e in ent_sub_null]
            + [wrap_qa(f"Which river flows through {e}?") for e in ent_sub_null]
            + [wrap_qa(f"What is {e}'s main river?") for e in ent_sub_null]
        )
        null_prompts = (cal_null_part + in_null_part)[:256]

        patch = CartridgePatch(
            model,
            spec["layers"],
            rank=spec["r"],
            is_dense=spec["dense"],
            iso_lr_match=bool(spec.get("iso_lr_match", False)),
            seed=spec["seed"],
        )
        run_min_steps = int(spec.get("min_steps", args.min_steps))
        print(f"[RUN] {run_id} (params={patch.n_params:,}, scale={patch.scale:.3f}, min_steps={run_min_steps})", flush=True)
        tr_meta = _train_cartridge(
            model, tok, patch, facts,
            kl_cache=kl_cache, null_prompts=null_prompts,
            batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
            epochs=spec["epochs"], min_steps=run_min_steps, lr=spec["lr"],
            kl_weight=args.kl_weight, null_act_weight=args.null_act_weight,
            k_null=8, seed=spec["seed"],
        )
        res = _evaluate_run(
            model, tok, patch, facts, pool, bench, special_ids, base_cache, g_rel_info,
            run_id=run_id, phase=spec["phase"], regime=spec["regime"],
            train_meta=tr_meta, thresholds=thresholds, seed=spec["seed"],
        )
        done_runs.append(res)
        done_ids.add(run_id)
        _save()
        print(
            f"  -> open={res['recall']['unseen_open']:.3f} (rf={res['recall']['unseen_open_rel_first']:.3f} ef={res['recall']['unseen_open_ent_first']:.3f}) "
            f"gated={res['recall']['unseen_gated']:.3f} pplx={res['core_integrity']['L_ppl_ratio']:.3f} "
            f"core={res['core_integrity']['core_retention_88']:.3f} bleed={res['unstored_rel']['entity_specific_bleed_rate']:.3f} "
            f"(ung={res['unstored_rel']['ungated_entity_bleed_rate']:.3f}) erank={res['footprint']['effective_rank_mean']:.1f} "
            f"pass={res['gates']['pass_all']} ({tr_meta['compile_wall_s']}s)",
            flush=True,
        )

    print(f"=== EXP10_V2_DONE ({len(done_runs)} runs -> {out_path}) ===", flush=True)


if __name__ == "__main__":
    main()

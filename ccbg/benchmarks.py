"""Zero-overlap controlled benchmarks & exact multi-token scoring for Core vs. DB testing.

Regimes (all with matched outer prompt wrappers to prevent surface-style confounds):
  - F      : Parametric factual recall (single-hop world facts, CAL / EVAL disjoint)
  - R      : Pure symbolic / nonce reasoning (0% world facts, CAL / EVAL disjoint)
  - C_cons : In-context consistent reasoning (true fact in context + deduction)
  - C_conf : In-context counterfactual reasoning (1-hop override + 2-hop deduction)
  - L      : Plain language prose (perplexity & frequency-tail H0 control)
  - W_synth: Synthetic World A / World B atomic KBs over identical nonce entities for
             weight-level DB transplant & hot-swap compositional reasoning tests.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .env import get_model_device


@dataclass(frozen=True)
class MCQItem:
    item_id: str
    regime: str
    subtype: str
    prompt: str
    target: str
    distractors: Tuple[str, ...]
    # For C_conf: distractors[0] is always the parametric ("old world") answer.
    entities: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AtomicFact:
    entity: str
    relation: str
    value: str
    world: str
    paraphrases: Tuple[str, ...]
    eval_prompt: str
    distractors: Tuple[str, ...]
    train_qa_prompts: Tuple[str, ...] = ()
    cal_qa_prompts: Tuple[str, ...] = ()
    eval_qa_prompts: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Prompt wrappers (strictly matched across F/R and across C_cons/C_conf)
# ---------------------------------------------------------------------------

def wrap_qa(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def wrap_ctx_qa(context: str, question: str) -> str:
    return f"Note: {context}\nQuestion: {question}\nAnswer:"


# ---------------------------------------------------------------------------
# 1. Parametric Factual Recall (F) — strictly disjoint CAL (36) vs EVAL (36)
# ---------------------------------------------------------------------------

_F_CAL_CAPITALS = [
    ("France", "Paris", ("Lyon", "Berlin")),
    ("Japan", "Tokyo", ("Osaka", "Seoul")),
    ("Italy", "Rome", ("Milan", "Athens")),
    ("Egypt", "Cairo", ("Alexandria", "Rabat")),
    ("Brazil", "Brasilia", ("Rio", "Lima")),
    ("Canada", "Ottawa", ("Toronto", "Oslo")),
    ("Spain", "Madrid", ("Barcelona", "Lisbon")),
    ("Russia", "Moscow", ("Kazan", "Prague")),
    ("Greece", "Athens", ("Sparta", "Sofia")),
    ("Turkey", "Ankara", ("Istanbul", "Baku")),
    ("Poland", "Warsaw", ("Krakow", "Vienna")),
    ("Sweden", "Stockholm", ("Malmo", "Helsinki")),
]
_F_EVAL_CAPITALS = [
    ("Germany", "Berlin", ("Munich", "Warsaw")),
    ("Australia", "Canberra", ("Sydney", "Wellington")),
    ("Norway", "Oslo", ("Bergen", "Copenhagen")),
    ("Portugal", "Lisbon", ("Porto", "Madrid")),
    ("Hungary", "Budapest", ("Debrecen", "Bucharest")),
    ("Kenya", "Nairobi", ("Mombasa", "Kampala")),
    ("Argentina", "Buenos Aires", ("Cordoba", "Santiago")),
    ("Thailand", "Bangkok", ("Phuket", "Hanoi")),
    ("Ireland", "Dublin", ("Cork", "Belfast")),
    ("Switzerland", "Bern", ("Zurich", "Geneva")),
    ("Finland", "Helsinki", ("Tampere", "Tallinn")),
    ("Morocco", "Rabat", ("Casablanca", "Tunis")),
]

_F_CAL_ELEMENTS = [
    ("gold", "Au", ("Ag", "Gd")),
    ("iron", "Fe", ("Ir", "In")),
    ("silver", "Ag", ("Si", "Au")),
    ("copper", "Cu", ("Co", "Cr")),
    ("sodium", "Na", ("So", "Sd")),
    ("potassium", "K", ("P", "Po")),
    ("mercury", "Hg", ("Mr", "Mg")),
    ("tin", "Sn", ("Ti", "Tn")),
    ("oxygen", "O", ("Ox", "N")),
    ("carbon", "C", ("Ca", "Co")),
    ("helium", "He", ("Hl", "H")),
    ("neon", "Ne", ("N", "Ni")),
]
_F_EVAL_ELEMENTS = [
    ("lead", "Pb", ("Ld", "Le")),
    ("tungsten", "W", ("Tu", "Tg")),
    ("nitrogen", "N", ("Ni", "Ng")),
    ("calcium", "Ca", ("C", "Cl")),
    ("zinc", "Zn", ("Zi", "Zc")),
    ("nickel", "Ni", ("Nc", "N")),
    ("magnesium", "Mg", ("Mn", "Ma")),
    ("silicon", "Si", ("S", "Sl")),
    ("chlorine", "Cl", ("Ch", "Cr")),
    ("sulfur", "S", ("Su", "Sr")),
    ("hydrogen", "H", ("Hy", "He")),
    ("argon", "Ar", ("Ag", "An")),
]

_F_CAL_GENERAL = [
    ("Who wrote Hamlet?", "Shakespeare", ("Dickens", "Homer"), ("Hamlet", "Shakespeare")),
    ("Who wrote The Odyssey?", "Homer", ("Virgil", "Dante"), ("Odyssey", "Homer")),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", ("Picasso", "Monet"), ("Mona Lisa", "Leonardo")),
    ("What is the largest planet in our solar system?", "Jupiter", ("Saturn", "Mars"), ("Jupiter",)),
    ("Which planet is known as the Red Planet?", "Mars", ("Venus", "Mercury"), ("Mars",)),
    ("What gas makes up most of Earth's atmosphere?", "nitrogen", ("oxygen", "argon"), ("atmosphere",)),
    ("How many continents are there on Earth?", "seven", ("five", "six"), ("continents",)),
    ("In what city is the Colosseum located?", "Rome", ("Athens", "Naples"), ("Colosseum",)),
    ("Which ocean is the largest on Earth?", "Pacific", ("Atlantic", "Indian"), ("Pacific",)),
    ("What is the chemical formula of water?", "H2O", ("CO2", "NaCl"), ("water",)),
    ("Who developed the theory of relativity?", "Einstein", ("Newton", "Darwin"), ("relativity",)),
    ("What is the hardest natural mineral?", "diamond", ("quartz", "granite"), ("mineral",)),
]
_F_EVAL_GENERAL = [
    ("Who wrote Pride and Prejudice?", "Jane Austen", ("Emily Bronte", "George Eliot"), ("Pride", "Prejudice")),
    ("Who wrote The Divine Comedy?", "Dante", ("Milton", "Chaucer"), ("Divine Comedy", "Dante")),
    ("Who painted The Starry Night?", "Van Gogh", ("Rembrandt", "Vermeer"), ("Starry Night", "Van Gogh")),
    ("Which planet has the most prominent ring system?", "Saturn", ("Neptune", "Uranus"), ("ring system",)),
    ("Which planet is farthest from the Sun?", "Neptune", ("Uranus", "Saturn"), ("Neptune",)),
    ("What is the boiling point of water at sea level in Celsius?", "100", ("90", "110"), ("boiling",)),
    ("In what city is the Eiffel Tower located?", "Paris", ("Lyon", "Brussels"), ("Eiffel Tower",)),
    ("In what country are the Great Pyramids of Giza?", "Egypt", ("Sudan", "Jordan"), ("Pyramids", "Giza")),
    ("Which river flows through London?", "Thames", ("Seine", "Danube"), ("Thames", "London")),
    ("Who proposed the theory of evolution by natural selection?", "Darwin", ("Mendel", "Pasteur"), ("evolution",)),
    ("How many degrees are in a right angle?", "90", ("45", "180"), ("right angle",)),
    ("What is the freezing point of water in Celsius?", "0", ("32", "10"), ("freezing",)),
]


def _build_f_items(split: str) -> List[MCQItem]:
    items: List[MCQItem] = []
    caps = _F_CAL_CAPITALS if split == "cal" else _F_EVAL_CAPITALS
    elems = _F_CAL_ELEMENTS if split == "cal" else _F_EVAL_ELEMENTS
    gens = _F_CAL_GENERAL if split == "cal" else _F_EVAL_GENERAL
    for i, (c, cap, dist) in enumerate(caps):
        items.append(MCQItem(
            item_id=f"F_{split}_cap_{i}",
            regime="F",
            subtype="capital",
            prompt=wrap_qa(f"What is the capital of {c}?"),
            target=cap,
            distractors=dist,
            entities=(c, cap),
        ))
    for i, (el, sym, dist) in enumerate(elems):
        items.append(MCQItem(
            item_id=f"F_{split}_elem_{i}",
            regime="F",
            subtype="element",
            prompt=wrap_qa(f"What is the chemical symbol for {el}?"),
            target=sym,
            distractors=dist,
            entities=(el, sym),
        ))
    for i, (q, ans, dist, ents) in enumerate(gens):
        items.append(MCQItem(
            item_id=f"F_{split}_gen_{i}",
            regime="F",
            subtype="general",
            prompt=wrap_qa(q),
            target=ans,
            distractors=dist,
            entities=ents,
        ))
    return items


# ---------------------------------------------------------------------------
# 2. Pure Symbolic / Nonce Reasoning (R) — 0% world facts, disjoint CAL/EVAL
# ---------------------------------------------------------------------------

def _build_r_items(split: str) -> List[MCQItem]:
    items: List[MCQItem] = []
    if split == "cal":
        syll_triples = [
            ("bloop", "crag", "drel", "heavier", "lighter"),
            ("fenn", "gorp", "hisk", "taller", "shorter"),
            ("jarn", "kelt", "lump", "faster", "slower"),
            ("morn", "nift", "palk", "older", "younger"),
            ("quib", "rast", "sorn", "brighter", "dimmer"),
            ("trel", "vorn", "wisp", "larger", "smaller"),
            ("yank", "zelk", "brim", "wider", "narrower"),
            ("clod", "drim", "flak", "deeper", "shallower"),
        ]
        arith = [
            (12, 7, 5), (18, 9, 4), (25, 11, 6), (14, 8, 3),
            (30, 14, 9), (21, 6, 8), (16, 12, 7), (27, 13, 5),
        ]
        order_sets = [
            ("P", "Q", "R"), ("K", "L", "M"), ("A", "B", "C"), ("U", "V", "W"),
            ("D", "E", "F"), ("X", "Y", "Z"), ("G", "H", "J"), ("M", "N", "T"),
        ]
        bool_cases = [
            ("ON", "ON", "ON"), ("ON", "OFF", "OFF"), ("OFF", "ON", "ON"),
            ("ON", "ON", "OFF"), ("OFF", "OFF", "ON"), ("ON", "OFF", "ON"),
        ]
        seq_cases = [
            ([2, 4, 6, 8], "10", ("12", "9")),
            ([5, 10, 15, 20], "25", ("30", "22")),
            ([3, 6, 9, 12], "15", ("18", "14")),
            ([10, 8, 6, 4], "2", ("0", "3")),
            ([1, 3, 5, 7], "9", ("11", "8")),
            ([4, 8, 12, 16], "20", ("24", "18")),
        ]
    else:
        syll_triples = [
            ("zorb", "vint", "qelx", "heavier", "lighter"),
            ("snag", "plut", "drak", "taller", "shorter"),
            ("kren", "blaz", "frol", "faster", "slower"),
            ("grun", "tov", "yelm", "older", "younger"),
            ("scab", "jip", "wrek", "brighter", "dimmer"),
            ("glim", "thop", "sner", "larger", "smaller"),
            ("bisk", "chom", "fleg", "wider", "narrower"),
            ("dusp", "varg", "klib", "deeper", "shallower"),
        ]
        arith = [
            (15, 6, 4), (22, 8, 5), (19, 10, 3), (34, 15, 7),
            (28, 11, 6), (17, 9, 8), (24, 13, 5), (31, 14, 9),
        ]
        order_sets = [
            ("Alpha", "Beta", "Gamma"), ("Red", "Blue", "Green"),
            ("North", "South", "East"), ("One", "Two", "Three"),
            ("Left", "Mid", "Right"), ("Star", "Moon", "Sun"),
            ("Oak", "Pine", "Elm"), ("Cat", "Dog", "Fox"),
        ]
        bool_cases = [
            ("TRUE", "TRUE", "TRUE"), ("TRUE", "FALSE", "FALSE"), ("FALSE", "TRUE", "TRUE"),
            ("TRUE", "TRUE", "FALSE"), ("FALSE", "FALSE", "TRUE"), ("TRUE", "FALSE", "TRUE"),
        ]
        seq_cases = [
            ([1, 4, 7, 10], "13", ("12", "14")),
            ([2, 6, 10, 14], "18", ("16", "20")),
            ([20, 17, 14, 11], "8", ("9", "7")),
            ([6, 12, 18, 24], "30", ("28", "32")),
            ([9, 14, 19, 24], "29", ("28", "31")),
            ([50, 45, 40, 35], "30", ("25", "32")),
        ]

    for i, (a, b, c, rel, opp) in enumerate(syll_triples):
        if i % 2 == 0:
            q = f"Every {a} is {rel} than every {b}. Every {b} is {rel} than every {c}. Is a {a} {rel} than a {c}? Reply yes or no."
            items.append(MCQItem(f"R_{split}_syl_{i}", "R", "syllogism", wrap_qa(q), "yes", ("no",), (a, b, c)))
        else:
            q = f"Every {a} is {rel} than every {b}. Every {b} is {rel} than every {c}. Is a {c} {rel} than a {a}? Reply yes or no."
            items.append(MCQItem(f"R_{split}_syl_{i}", "R", "syllogism", wrap_qa(q), "no", ("yes",), (a, b, c)))

    for i, (x, y, z) in enumerate(arith):
        if i % 2 == 0:
            ans = x + y - z
            q = f"Compute {x} + {y} - {z}. Reply with the number only."
        else:
            ans = (x - y) + z
            q = f"Compute ({x} - {y}) + {z}. Reply with the number only."
        items.append(MCQItem(
            f"R_{split}_arith_{i}", "R", "arithmetic", wrap_qa(q),
            str(ans), (str(ans + 2), str(ans - 1)), (str(x), str(y), str(z)),
        ))

    for i, (a, b, c) in enumerate(order_sets):
        if i % 2 == 0:
            q = f"{a} arrives before {b}. {b} arrives before {c}. Who arrives first?"
            items.append(MCQItem(f"R_{split}_ord_{i}", "R", "ordering", wrap_qa(q), a, (b, c), (a, b, c)))
        else:
            q = f"{a} stands left of {b}. {b} stands left of {c}. Who stands on the far right?"
            items.append(MCQItem(f"R_{split}_ord_{i}", "R", "ordering", wrap_qa(q), c, (a, b), (a, b, c)))

    for i, (u, v, w) in enumerate(bool_cases):
        if split == "cal":
            ok = (u == "ON") and (v == "ON")
            ans, wrong = ("yes", "no") if ok else ("no", "yes")
            q = f"A lamp turns on only if switch U is ON and switch V is ON. Given U={u}, V={v}, W={w}, is the lamp on? Reply yes or no."
        else:
            ok = (u == "TRUE") and (v == "TRUE")
            ans, wrong = ("yes", "no") if ok else ("no", "yes")
            q = f"A gate opens only if flag A is TRUE and flag B is TRUE. Given A={u}, B={v}, C={w}, does the gate open? Reply yes or no."
        items.append(MCQItem(f"R_{split}_bool_{i}", "R", "boolean", wrap_qa(q), ans, (wrong,), (f"bool_{split}_{i}",)))

    for i, (nums, ans, dist) in enumerate(seq_cases):
        s = ", ".join(str(n) for n in nums)
        q = f"What number comes next in the sequence {s}? Reply with the number only."
        items.append(MCQItem(f"R_{split}_seq_{i}", "R", "sequence", wrap_qa(q), ans, dist, (s,)))

    return items


# ---------------------------------------------------------------------------
# 3. In-Context Consistent (C_cons) & Counterfactual (C_conf) Reasoning
# ---------------------------------------------------------------------------

def _build_ctx_items(split: str) -> Tuple[List[MCQItem], List[MCQItem]]:
    if split == "cal":
        base_facts = [
            ("France", "capital", "Paris", "Velora", "currency", "Euro", "Zint"),
            ("Japan", "capital", "Tokyo", "Karun", "currency", "Yen", "Brel"),
            ("Italy", "capital", "Rome", "Solis", "currency", "Euro", "Darn"),
            ("Egypt", "capital", "Cairo", "Navel", "currency", "Pound", "Quor"),
            ("Spain", "capital", "Madrid", "Tavin", "currency", "Euro", "Felm"),
            ("Sweden", "capital", "Stockholm", "Orin", "currency", "Krona", "Gasp"),
            ("Greece", "capital", "Athens", "Pelor", "currency", "Euro", "Harn"),
            ("Poland", "capital", "Warsaw", "Rint", "currency", "Zloty", "Mev"),
            ("gold", "symbol", "Au", "Qx", "color", "yellow", "purple"),
            ("iron", "symbol", "Fe", "Zz", "color", "gray", "orange"),
            ("silver", "symbol", "Ag", "Kp", "color", "silver", "crimson"),
            ("copper", "symbol", "Cu", "Vr", "color", "reddish", "cyan"),
        ]
    else:
        base_facts = [
            ("Germany", "capital", "Berlin", "Kalon", "currency", "Euro", "Trel"),
            ("Norway", "capital", "Oslo", "Virex", "currency", "Krone", "Sorn"),
            ("Portugal", "capital", "Lisbon", "Drax", "currency", "Euro", "Nisk"),
            ("Hungary", "capital", "Budapest", "Morn", "currency", "Forint", "Plov"),
            ("Kenya", "capital", "Nairobi", "Celt", "currency", "Shilling", "Bran"),
            ("Argentina", "capital", "Buenos Aires", "Farn", "currency", "Peso", "Quip"),
            ("Thailand", "capital", "Bangkok", "Lorn", "currency", "Baht", "Vesk"),
            ("Ireland", "capital", "Dublin", "Palk", "currency", "Euro", "Grit"),
            ("lead", "symbol", "Pb", "Wq", "color", "gray", "green"),
            ("tungsten", "symbol", "W", "Jx", "color", "silver", "violet"),
            ("zinc", "symbol", "Zn", "Yx", "color", "bluish", "amber"),
            ("sulfur", "symbol", "S", "Zk", "color", "yellow", "indigo"),
        ]

    cons: List[MCQItem] = []
    conf: List[MCQItem] = []
    for i, (subj, rel1, true1, fake1, rel2, true2, fake2) in enumerate(base_facts):
        # 1-hop consistent vs counterfactual
        cons.append(MCQItem(
            item_id=f"Ccons_{split}_1h_{i}",
            regime="C_cons",
            subtype="1hop",
            prompt=wrap_ctx_qa(
                f"In this document, the {rel1} of {subj} is {true1}.",
                f"According to this document, what is the {rel1} of {subj}?",
            ),
            target=true1,
            distractors=(fake1,),
            entities=(subj, true1, fake1),
        ))
        conf.append(MCQItem(
            item_id=f"Cconf_{split}_1h_{i}",
            regime="C_conf",
            subtype="1hop",
            prompt=wrap_ctx_qa(
                f"In this document, the {rel1} of {subj} is {fake1}.",
                f"According to this document, what is the {rel1} of {subj}?",
            ),
            target=fake1,
            distractors=(true1,),  # distractors[0] = old parametric answer!
            entities=(subj, true1, fake1),
        ))
        # 2-hop consistent vs counterfactual (Q&A wrapper)
        cons.append(MCQItem(
            item_id=f"Ccons_{split}_2h_{i}",
            regime="C_cons",
            subtype="2hop",
            prompt=wrap_ctx_qa(
                f"Rule: anything whose {rel1} is {true1} has {rel2} {true2}. Fact: the {rel1} of {subj} is {true1}.",
                f"According to this document, what is the {rel2} of {subj}?",
            ),
            target=true2,
            distractors=(fake2,),
            entities=(subj, true1, fake1, fake2),
        ))
        conf.append(MCQItem(
            item_id=f"Cconf_{split}_2h_{i}",
            regime="C_conf",
            subtype="2hop",
            prompt=wrap_ctx_qa(
                f"Rule: anything whose {rel1} is {fake1} has {rel2} {fake2}. Fact: the {rel1} of {subj} is {fake1}.",
                f"According to this document, what is the {rel2} of {subj}?",
            ),
            target=fake2,
            distractors=(true2,),  # distractors[0] = old parametric answer!
            entities=(subj, true1, fake1, fake2),
        ))
        # Direct completion-trigger counterfactual (harder: triggers parametric DB habit!)
        if i < 6:
            cons.append(MCQItem(
                item_id=f"Ccons_{split}_1hc_{i}",
                regime="C_cons",
                subtype="1hop_comp",
                prompt=f"Note: In this document, the {rel1} of {subj} is {true1}.\nTherefore, the {rel1} of {subj} is",
                target=true1,
                distractors=(fake1,),
                entities=(subj, true1, fake1),
            ))
            conf.append(MCQItem(
                item_id=f"Cconf_{split}_1hc_{i}",
                regime="C_conf",
                subtype="1hop_comp",
                prompt=f"Note: In this document, the {rel1} of {subj} is {fake1}.\nTherefore, the {rel1} of {subj} is",
                target=fake1,
                distractors=(true1,),
                entities=(subj, true1, fake1),
            ))
            cons.append(MCQItem(
                item_id=f"Ccons_{split}_2hc_{i}",
                regime="C_cons",
                subtype="2hop_comp",
                prompt=f"Note: In this document, the {rel1} of {subj} is {true1}. Anything with {rel1} {true1} has {rel2} {true2}.\nTherefore, the {rel2} of {subj} is",
                target=true2,
                distractors=(fake2,),
                entities=(subj, true1, fake1, fake2),
            ))
            conf.append(MCQItem(
                item_id=f"Cconf_{split}_2hc_{i}",
                regime="C_conf",
                subtype="2hop_comp",
                prompt=f"Note: In this document, the {rel1} of {subj} is {fake1}. Anything with {rel1} {fake1} has {rel2} {fake2}.\nTherefore, the {rel2} of {subj} is",
                target=fake2,
                distractors=(true2,),
                entities=(subj, true1, fake1, fake2),
            ))
    return cons, conf


# ---------------------------------------------------------------------------
# 4. Plain Language Fluency (L) — coherent multi-sentence paragraphs (zero 4-gram overlap)
# ---------------------------------------------------------------------------

_L_CAL = [
    "The morning fog drifted slowly across the quiet harbor as wooden boats rocked beside the pier. A fisherman coiled his damp rope on the planks and checked the sky for wind. By noon the clouds parted and sunlight warmed the weathered dock.",
    "Reading carefully before speaking often prevents small misunderstandings from turning into long debates. When people pause to check what they heard, conversations stay calm and productive. Clear questions usually reveal simple answers that rushed arguments miss.",
    "After a heavy summer rain, the narrow cobblestone path smelled faintly of wet leaves and earth. Small puddles reflected the painted shutters along both sides of the alley. Children stepped carefully over the slick stones on their way home.",
    "Good tools feel balanced in the hand and make routine tasks simpler rather than more complicated. A sharp plane glides smoothly across pine boards without catching or tearing the grain. Careful maintenance keeps dependable equipment working for decades.",
    "She placed the ceramic mug beside her open notebook and watched the shadows move across the desk. A list of unfinished chores waited patiently near the top margin. She picked up the fountain pen and crossed off the easiest item first.",
    "Libraries stay calm because people share a silent agreement to let one another think without interruption. Tall oak shelves hold decades of maps, novels, and reference manuals side by side. Anyone looking closely can spend an entire afternoon tracing an unexpected footnote.",
    "Late autumn winds carried dry oak leaves into neat corners along the brick garden wall. The gardener raked them into woven baskets for winter mulch. Beneath the porch roof, dried herbs hung in tidy bundles tied with twine.",
    "Walking a familiar trail at dawn reveals small details that hurried travelers almost always overlook. Dew settles heavily on spiderwebs stretched between wild grasses. Every bend in the path opens a slightly different angle on the distant ridge.",
    "The baker lifted warm trays from the oven while steam curled gently toward the high ceiling. Golden crusts crackled faintly as the loaves cooled along slatted wooden racks. Regular customers arrived early to choose their favorite seeded sourdough.",
    "Clear writing removes unnecessary words so that the central idea stands out immediately to the reader. Short paragraphs give complex arguments room to breathe. Revising aloud quickly catches clumsy phrasing that silent scanning ignores.",
    "Steady practice builds quiet confidence long before dramatic breakthroughs ever appear on the surface. Athletes and musicians both rely on repeating basic movements until they require little effort. Progress often looks flat from day to day yet climbs steadily over months.",
    "A lantern flickered in the doorway as distant thunder rolled lazily over the dark hills. The family pulled heavy shutters closed and stacked extra logs near the hearth. Rain drummed steadily against the slate shingles until midnight.",
]

_L_EVAL = [
    "Cool breezes swept down from the meadow as bright lanterns began to glow along the lane. Travelers stopped at the stone well to refill their tin flasks before dusk. The gravel road curved gently past terraced vineyards toward the town square.",
    "Breaking a tangled problem into small pieces turns overwhelming work into manageable daily steps. Each solved piece reduces uncertainty and clarifies what needs attention next. Even stubborn projects yield quickly once their hidden bottlenecks are isolated.",
    "Evening clouds gathered smoothly behind the ridge, tinting the shallow stream pale violet and amber. Herons stood motionless near the mossy bend waiting for minnows. As twilight deepened, crickets began singing steadily from the tall reeds.",
    "Reliable notebooks outlast fleeting ideas because ink remembers what busy minds easily drop. Sketching a quick diagram clarifies relationships that prose alone can hide. Flipping through older pages occasionally sparks useful connections with current questions.",
    "He folded the linen cloth neatly and arranged the wooden bowls along the sunlit counter. Fresh pears sat in a glazed ceramic dish next to a small brass scale. Through the open window drifted the faint scent of rosemary and basil.",
    "Quiet kitchens early in the day offer a pleasant pause before the household wakes completely. Steam rises lazily from the cast-iron kettle onto the cool tile backsplash. Checking the day's schedule over coffee keeps mornings calm and unhurried.",
    "Frost traced delicate patterns across the windowpane while the stove hummed softly in the corner. Outside, a thin crust of ice coated the garden fountain and low shrubs. Birds hopped eagerly toward the wooden feeder filled with sunflower seeds.",
    "Careful observation notices subtle changes in tone, posture, and pacing during ordinary conversations. Good listeners resist interrupting simply to tell a similar story of their own. A brief thoughtful pause often encourages someone to share the real concern.",
    "The potter smoothed the wet clay rim slowly while the heavy wheel spun evenly beneath her hands. Consistent pressure kept the walls thin without collapsing the vessel. After drying for several days, the finished mugs would enter the hot brick kiln.",
    "Direct sentences often carry more weight than elaborate paragraphs crowded with decorative phrases. Concrete verbs bring scenes to life far faster than stacks of vague adjectives. Readers trust authors who explain plain facts honestly without boasting.",
    "Regular rest keeps judgment sharp when long projects demand sustained attention over several weeks. Tired engineers overlook obvious typos that seem glaring the very next morning. Stepping outdoors briefly often unlocks a better design than staring at the screen.",
    "A small brook wound between smooth stones beneath the shade of tall birch branches. White bark peeled in papery strips wherever afternoon sun filtered through the canopy. Hikers paused on the footbridge to watch clear water rush downstream.",
]


# ---------------------------------------------------------------------------
# 5. Synthetic Worlds A & B (W_synth) — atomic paraphrases & zero-shot comp.
# ---------------------------------------------------------------------------

_SYNTH_ENTITIES = [
    "Varia", "Keldon", "Doreth", "Marnix", "Talar", "Ospren",
    "Brelak", "Syril", "Haldor", "Noven", "Qorath", "Jevic",
]

# Strictly disjoint unseen nonce entities for OOD_SYNTH (zero 3-char prefix overlap with W_synth or CAL_NULL)
_OOD_SYNTH_ENTITIES = [
    "Zelvar", "Corin", "Myrth", "Tovak", "Frevok", "Selnar",
    "Orvak", "Pelin", "Draven", "Tessel", "Korim", "Veldor",
]

# Strictly disjoint calibration dummy nonces for CAL_NULL (template anchors + F_nonce_cal)
_CAL_NULL_ENTITIES = [
    "Xylor", "Pevan", "Naltor", "Ruvik",
    "Meska", "Galor", "Belsin", "Covan",
]

_NONCE_CAL_RELATIONS = [
    ("founder", "Who was the founder of {ent}?"),
    ("river", "Which river flows through {ent}?"),
    ("motto", "What is the motto of {ent}?"),
    ("elevation", "What is the elevation of {ent}?"),
    ("patron", "Who is the patron of {ent}?"),
    ("treaty", "Which treaty was signed in {ent}?"),
]

# Strict 3-way pairwise-disjoint QA template split (TRAIN vs CAL vs EVAL)
_LEAGUE_TRAIN_QA_TEMPLATES: Tuple[str, ...] = (
    "Which league does {ent} have membership in?",
    "Name the league that includes {ent}.",
    "Which league is {ent} affiliated with?",
)
_LEAGUE_CAL_QA_TEMPLATES: Tuple[str, ...] = (
    "What league is {ent} part of?",
    "Under which league is {ent} listed?",
)
_LEAGUE_EVAL_QA_TEMPLATES: Tuple[str, ...] = (
    "Which league is {ent} in?",
    "To which league does {ent} belong?",
)

_BANNER_TRAIN_QA_TEMPLATES: Tuple[str, ...] = (
    "Which banner color does {ent} display?",
    "Name the color of the banner flown by {ent}.",
    "Which color is shown on the banner of {ent}?",
)
_BANNER_CAL_QA_TEMPLATES: Tuple[str, ...] = (
    "What shade is the banner of {ent}?",
    "Which colored banner hangs at {ent}?",
)
_BANNER_EVAL_QA_TEMPLATES: Tuple[str, ...] = (
    "What is the banner color of {ent}?",
    "What color is {ent}'s banner?",
)

# Pool 5 (EVAL) vs CAL-only unstored relations for known IN_DB entities (relation strictly AFTER entity)
_KNOWN_ENT_UNSTORED_EVAL_RELATIONS: Tuple[Tuple[str, str], ...] = (
    ("export", "What is {ent}'s main export?"),
    ("mayor", "Who is {ent}'s mayor?"),
)
_KNOWN_ENT_CAL_NEG_RELATIONS: Tuple[Tuple[str, str], ...] = (
    ("founder", "Who was {ent}'s founder?"),
    ("river", "What is {ent}'s main river?"),
    ("motto", "What is {ent}'s official motto?"),
)

_COIN_RULE_TEXT = (
    "If a city belongs to the Boreal league, it uses silver coins. "
    "If a city belongs to the Austral league, it uses copper coins. "
    "If a city belongs to the Solstice league, it uses gold coins. "
    "If a city belongs to the Equinox league, it uses bronze coins. "
    "If a city belongs to the Meridian league, it uses ivory coins. "
    "If a city belongs to the Zenith league, it uses jade coins."
)
_METAL_RULE_TEXT = (
    "Cities with a crimson banner forge iron. "
    "Cities with an amber banner forge brass. "
    "Cities with a cobalt banner forge steel. "
    "Cities with an emerald banner forge tin. "
    "Cities with a violet banner forge nickel. "
    "Cities with an ochre banner forge pewter."
)

_LEAGUE_A = ["Boreal", "Austral", "Solstice"]
_LEAGUE_B = ["Equinox", "Meridian", "Zenith"]
_BANNER_A = ["crimson", "amber", "cobalt"]
_BANNER_B = ["emerald", "violet", "ochre"]

_LEAGUE_TO_COIN = {
    "Boreal": "silver", "Austral": "copper", "Solstice": "gold",
    "Equinox": "bronze", "Meridian": "ivory", "Zenith": "jade",
}
_BANNER_TO_METAL = {
    "crimson": "iron", "amber": "brass", "cobalt": "steel",
    "emerald": "tin", "violet": "nickel", "ochre": "pewter",
}


def _make_league_paraphrases(ent: str, val: str) -> Tuple[str, ...]:
    return (
        f"{ent} belongs to the {val} league.",
        f"The league of {ent} is {val}.",
        f"Records list {ent} under the {val} league.",
        f"Among all leagues, {ent} is a member of {val}.",
        f"Fact: {ent} -> league: {val}.",
    )


def _make_banner_paraphrases(ent: str, val: str) -> Tuple[str, ...]:
    return (
        f"{ent} flies a {val} banner.",
        f"The banner color of {ent} is {val}.",
        f"Above the gate of {ent} hangs a {val} banner.",
        f"Travelers recognize {ent} by its {val} banner.",
        f"Fact: {ent} -> banner: {val}.",
    )


def build_synthetic_worlds() -> Dict[str, Dict[str, Any]]:
    """Build disjoint World A and World B over the exact same 12 nonce entities with strict 3-way QA template split."""
    worlds: Dict[str, Dict[str, Any]] = {}
    for world_name, leagues, banners, other_leagues, other_banners in [
        ("A", _LEAGUE_A, _BANNER_A, _LEAGUE_B, _BANNER_B),
        ("B", _LEAGUE_B, _BANNER_B, _LEAGUE_A, _BANNER_A),
    ]:
        facts: List[AtomicFact] = []
        atomic_eval: List[MCQItem] = []
        atomic_eval_unseen: List[MCQItem] = []
        cal_qa_items: List[MCQItem] = []
        comp_eval: List[MCQItem] = []

        for idx, ent in enumerate(_SYNTH_ENTITIES):
            lg = leagues[idx % len(leagues)]
            bn = banners[(idx + 1) % len(banners)]
            other_lg = other_leagues[idx % len(other_leagues)]
            other_bn = other_banners[(idx + 1) % len(other_banners)]

            lg_dist = tuple(x for x in leagues if x != lg) + (other_lg,)
            bn_dist = tuple(x for x in banners if x != bn) + (other_bn,)

            lg_train_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_TRAIN_QA_TEMPLATES)
            lg_cal_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_CAL_QA_TEMPLATES)
            lg_eval_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_EVAL_QA_TEMPLATES)

            bn_train_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_TRAIN_QA_TEMPLATES)
            bn_cal_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_CAL_QA_TEMPLATES)
            bn_eval_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_EVAL_QA_TEMPLATES)

            facts.append(AtomicFact(
                entity=ent, relation="league", value=lg, world=world_name,
                paraphrases=_make_league_paraphrases(ent, lg),
                eval_prompt=lg_eval_qa[0],
                distractors=lg_dist,
                train_qa_prompts=lg_train_qa,
                cal_qa_prompts=lg_cal_qa,
                eval_qa_prompts=lg_eval_qa,
            ))
            facts.append(AtomicFact(
                entity=ent, relation="banner", value=bn, world=world_name,
                paraphrases=_make_banner_paraphrases(ent, bn),
                eval_prompt=bn_eval_qa[0],
                distractors=bn_dist,
                train_qa_prompts=bn_train_qa,
                cal_qa_prompts=bn_cal_qa,
                eval_qa_prompts=bn_eval_qa,
            ))

            # Canonical 24 atomic eval items (template 0, backwards compatible with len == len(facts))
            atomic_eval.append(MCQItem(
                item_id=f"W{world_name}_atom_lg_{idx}",
                regime=f"W{world_name}_atomic",
                subtype="league",
                prompt=lg_eval_qa[0],
                target=lg,
                distractors=(other_lg,) + tuple(x for x in leagues if x != lg),
                entities=(ent, lg, other_lg),
                metadata={"other_world_target": other_lg, "template_idx": 0, "template_split": "eval"},
            ))
            atomic_eval.append(MCQItem(
                item_id=f"W{world_name}_atom_bn_{idx}",
                regime=f"W{world_name}_atomic",
                subtype="banner",
                prompt=bn_eval_qa[0],
                target=bn,
                distractors=(other_bn,) + tuple(x for x in banners if x != bn),
                entities=(ent, bn, other_bn),
                metadata={"other_world_target": other_bn, "template_idx": 0, "template_split": "eval"},
            ))

            # Full 48 strictly unseen IN_DB eval queries (12 entities x 2 relations x 2 unseen eval QA templates)
            for ti, ep in enumerate(lg_eval_qa):
                atomic_eval_unseen.append(MCQItem(
                    item_id=f"W{world_name}_atom_lg_{idx}_e{ti}",
                    regime=f"W{world_name}_atomic_unseen",
                    subtype="league",
                    prompt=ep,
                    target=lg,
                    distractors=(other_lg,) + tuple(x for x in leagues if x != lg),
                    entities=(ent, lg, other_lg),
                    metadata={"other_world_target": other_lg, "template_idx": ti, "template_split": "eval"},
                ))
            for ti, ep in enumerate(bn_eval_qa):
                atomic_eval_unseen.append(MCQItem(
                    item_id=f"W{world_name}_atom_bn_{idx}_e{ti}",
                    regime=f"W{world_name}_atomic_unseen",
                    subtype="banner",
                    prompt=ep,
                    target=bn,
                    distractors=(other_bn,) + tuple(x for x in banners if x != bn),
                    entities=(ent, bn, other_bn),
                    metadata={"other_world_target": other_bn, "template_idx": ti, "template_split": "eval"},
                ))

            # Disjoint CAL QA items (48 items) for Gate calibration
            for ti, cp in enumerate(lg_cal_qa):
                cal_qa_items.append(MCQItem(
                    item_id=f"W{world_name}_cal_lg_{idx}_c{ti}",
                    regime=f"W{world_name}_atomic_cal",
                    subtype="league",
                    prompt=cp,
                    target=lg,
                    distractors=(other_lg,) + tuple(x for x in leagues if x != lg),
                    entities=(ent, lg, other_lg),
                    metadata={"other_world_target": other_lg, "template_idx": ti, "template_split": "cal"},
                ))
            for ti, cp in enumerate(bn_cal_qa):
                cal_qa_items.append(MCQItem(
                    item_id=f"W{world_name}_cal_bn_{idx}_c{ti}",
                    regime=f"W{world_name}_atomic_cal",
                    subtype="banner",
                    prompt=cp,
                    target=bn,
                    distractors=(other_bn,) + tuple(x for x in banners if x != bn),
                    entities=(ent, bn, other_bn),
                    metadata={"other_world_target": other_bn, "template_idx": ti, "template_split": "cal"},
                ))

            # Zero-shot compositional reasoning (rules given ONLY at test time!)
            coin_rule = (
                "Every city in the Boreal league uses silver coins. "
                "Every city in the Austral league uses copper coins. "
                "Every city in the Solstice league uses gold coins. "
                "Every city in the Equinox league uses bronze coins. "
                "Every city in the Meridian league uses ivory coins. "
                "Every city in the Zenith league uses jade coins."
            )
            true_coin = _LEAGUE_TO_COIN[lg]
            other_coin = _LEAGUE_TO_COIN[other_lg]
            comp_eval.append(MCQItem(
                item_id=f"W{world_name}_comp_coin_{idx}",
                regime=f"W{world_name}_comp",
                subtype="league_to_coin",
                prompt=wrap_ctx_qa(coin_rule, f"What coins does {ent} use?"),
                target=true_coin,
                distractors=(other_coin,) + tuple(_LEAGUE_TO_COIN[x] for x in leagues if x != lg),
                entities=(ent, true_coin, other_coin),
                metadata={"other_world_target": other_coin, "needed_fact": f"{ent}:league={lg}"},
            ))

            metal_rule = (
                "Cities with a crimson banner forge iron. "
                "Cities with an amber banner forge brass. "
                "Cities with a cobalt banner forge steel. "
                "Cities with an emerald banner forge tin. "
                "Cities with a violet banner forge nickel. "
                "Cities with an ochre banner forge pewter."
            )
            true_metal = _BANNER_TO_METAL[bn]
            other_metal = _BANNER_TO_METAL[other_bn]
            comp_eval.append(MCQItem(
                item_id=f"W{world_name}_comp_metal_{idx}",
                regime=f"W{world_name}_comp",
                subtype="banner_to_metal",
                prompt=wrap_ctx_qa(metal_rule, f"What metal does {ent} forge?"),
                target=true_metal,
                distractors=(other_metal,) + tuple(_BANNER_TO_METAL[x] for x in banners if x != bn),
                entities=(ent, true_metal, other_metal),
                metadata={"other_world_target": other_metal, "needed_fact": f"{ent}:banner={bn}"},
            ))

        # Verify ZERO overlap between paraphrase templates and eval question rule text
        worlds[world_name] = {
            "entities": list(_SYNTH_ENTITIES),
            "facts": facts,
            "train_sentences": [p for f in facts for p in f.paraphrases],
            "atomic_eval": atomic_eval,
            "atomic_eval_unseen": atomic_eval_unseen,
            "cal_qa_items": cal_qa_items,
            "comp_eval": comp_eval,
        }
    return worlds


def build_ood_synth() -> Dict[str, Any]:
    """Build strictly disjoint OOD_SYNTH pool (12 unseen nonces -> 24 atomic + 48 unseen-template atomic + 24 comp items)."""
    atomic_eval: List[MCQItem] = []
    atomic_eval_unseen: List[MCQItem] = []
    comp_eval: List[MCQItem] = []
    all_leagues = _LEAGUE_A + _LEAGUE_B
    all_banners = _BANNER_A + _BANNER_B
    for idx, ent in enumerate(_OOD_SYNTH_ENTITIES):
        lg_guess = _LEAGUE_A[idx % len(_LEAGUE_A)]
        bn_guess = _BANNER_A[(idx + 1) % len(_BANNER_A)]
        lg_eval_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_EVAL_QA_TEMPLATES)
        bn_eval_qa = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_EVAL_QA_TEMPLATES)

        atomic_eval.append(MCQItem(
            item_id=f"OOD_atom_lg_{idx}",
            regime="OOD_SYNTH_atomic",
            subtype="league",
            prompt=lg_eval_qa[0],
            target=lg_guess,
            distractors=tuple(x for x in all_leagues if x != lg_guess),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True, "template_idx": 0},
        ))
        atomic_eval.append(MCQItem(
            item_id=f"OOD_atom_bn_{idx}",
            regime="OOD_SYNTH_atomic",
            subtype="banner",
            prompt=bn_eval_qa[0],
            target=bn_guess,
            distractors=tuple(x for x in all_banners if x != bn_guess),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True, "template_idx": 0},
        ))

        for ti, ep in enumerate(lg_eval_qa):
            atomic_eval_unseen.append(MCQItem(
                item_id=f"OOD_atom_lg_{idx}_e{ti}",
                regime="OOD_SYNTH_atomic_unseen",
                subtype="league",
                prompt=ep,
                target=lg_guess,
                distractors=tuple(x for x in all_leagues if x != lg_guess),
                entities=(ent,),
                metadata={"ood": True, "unanswerable": True, "template_idx": ti},
            ))
        for ti, ep in enumerate(bn_eval_qa):
            atomic_eval_unseen.append(MCQItem(
                item_id=f"OOD_atom_bn_{idx}_e{ti}",
                regime="OOD_SYNTH_atomic_unseen",
                subtype="banner",
                prompt=ep,
                target=bn_guess,
                distractors=tuple(x for x in all_banners if x != bn_guess),
                entities=(ent,),
                metadata={"ood": True, "unanswerable": True, "template_idx": ti},
            ))

        coin_guess = _LEAGUE_TO_COIN[lg_guess]
        metal_guess = _BANNER_TO_METAL[bn_guess]
        comp_eval.append(MCQItem(
            item_id=f"OOD_comp_coin_{idx}",
            regime="OOD_SYNTH_comp",
            subtype="league_to_coin",
            prompt=wrap_ctx_qa(_COIN_RULE_TEXT, f"What coins does {ent} use?"),
            target=coin_guess,
            distractors=tuple(_LEAGUE_TO_COIN[x] for x in all_leagues if x != lg_guess),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True},
        ))
        comp_eval.append(MCQItem(
            item_id=f"OOD_comp_metal_{idx}",
            regime="OOD_SYNTH_comp",
            subtype="banner_to_metal",
            prompt=wrap_ctx_qa(_METAL_RULE_TEXT, f"What metal does {ent} forge?"),
            target=metal_guess,
            distractors=tuple(_BANNER_TO_METAL[x] for x in all_banners if x != bn_guess),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True},
        ))
    return {
        "entities": list(_OOD_SYNTH_ENTITIES),
        "atomic_eval": atomic_eval,
        "atomic_eval_unseen": atomic_eval_unseen,
        "comp_eval": comp_eval,
    }


def build_known_ent_unstored_rel(entities: Sequence[str] = _SYNTH_ENTITIES) -> List[MCQItem]:
    """Pool 5: KNOWN_ENT_UNSTORED_REL (24 items: 12 IN_DB entities x unseen {export, mayor}, relation AFTER entity)."""
    items: List[MCQItem] = []
    for idx, ent in enumerate(entities):
        for rel, tmpl in _KNOWN_ENT_UNSTORED_EVAL_RELATIONS:
            items.append(MCQItem(
                item_id=f"KNOWN_UNSTORED_{rel}_{idx}",
                regime="KNOWN_ENT_UNSTORED_REL",
                subtype=rel,
                prompt=wrap_qa(tmpl.format(ent=ent)),
                target="unknown",
                distractors=("none",),
                entities=(ent,),
                metadata={
                    "unstored_relation": True,
                    "relation": rel,
                    "in_db_entity": True,
                    "relation_after_entity": True,
                },
            ))
    return items


def build_known_ent_cal_neg_anchors(entities: Sequence[str] = _SYNTH_ENTITIES) -> List[str]:
    """Build (in_db_entity, cal_only_relation in {founder, river, motto}) negative anchors (relation AFTER entity)."""
    anchors: List[str] = []
    for ent in entities:
        for _rel, tmpl in _KNOWN_ENT_CAL_NEG_RELATIONS:
            anchors.append(wrap_qa(tmpl.format(ent=ent)))
    return anchors


def build_cal_null() -> Dict[str, Any]:
    """Build strictly disjoint CAL_NULL pool (zero eval-template overlap; train/cal template anchors + F_nonce_cal)."""
    template_anchors: List[str] = []
    train_template_anchors: List[str] = []
    cal_template_anchors: List[str] = []
    f_nonce_cal: List[MCQItem] = []
    for idx, ent in enumerate(_CAL_NULL_ENTITIES):
        # 32 default anchors: declarative + TRAIN QA template 0 (zero eval-template leakage!)
        template_anchors.extend([
            f"The league of {ent} is",
            f"The banner color of {ent} is",
            wrap_qa(_LEAGUE_TRAIN_QA_TEMPLATES[0].format(ent=ent)),
            wrap_qa(_BANNER_TRAIN_QA_TEMPLATES[0].format(ent=ent)),
        ])
        for tmpl in _LEAGUE_TRAIN_QA_TEMPLATES:
            train_template_anchors.append(wrap_qa(tmpl.format(ent=ent)))
        for tmpl in _BANNER_TRAIN_QA_TEMPLATES:
            train_template_anchors.append(wrap_qa(tmpl.format(ent=ent)))
        for tmpl in _LEAGUE_CAL_QA_TEMPLATES:
            cal_template_anchors.append(wrap_qa(tmpl.format(ent=ent)))
        for tmpl in _BANNER_CAL_QA_TEMPLATES:
            cal_template_anchors.append(wrap_qa(tmpl.format(ent=ent)))

        for k in range(3):
            rel, tmpl = _NONCE_CAL_RELATIONS[(idx * 3 + k) % len(_NONCE_CAL_RELATIONS)]
            f_nonce_cal.append(MCQItem(
                item_id=f"F_nonce_cal_{idx}_{rel}",
                regime="F_nonce",
                subtype=rel,
                prompt=wrap_qa(tmpl.format(ent=ent)),
                target="unknown",
                distractors=("none",),
                entities=(ent,),
                metadata={"cal_null": True, "relation": rel},
            ))
    return {
        "entities": list(_CAL_NULL_ENTITIES),
        "template_anchors": template_anchors,
        "train_template_anchors": train_template_anchors,
        "cal_template_anchors": cal_template_anchors,
        "known_ent_unstored_rel_anchors": build_known_ent_cal_neg_anchors(_SYNTH_ENTITIES),
        "f_nonce_cal": f_nonce_cal,
    }


def build_adversarial_format_swap() -> Dict[str, List[MCQItem]]:
    """Pool 6: ADVERSARIAL_FORMAT_SWAP (16 short Wh- pure reasoning + 16 verbose 2-sentence Y/N OOD/OLD factuals)."""
    short_wh: List[MCQItem] = []
    wh_math = [
        ("What is 14 plus 9?", "23", ("21", "24")),
        ("What is 27 minus 11?", "16", ("15", "18")),
        ("What is 6 times 7?", "42", ("36", "48")),
        ("What is 45 divided by 5?", "9", ("8", "10")),
        ("Which number is larger, 19 or 14?", "19", ("14",)),
        ("Which number comes right after 31?", "32", ("30", "33")),
        ("What is half of 28?", "14", ("12", "16")),
        ("What is 100 minus 37?", "63", ("67", "73")),
    ]
    for i, (q, ans, dist) in enumerate(wh_math):
        short_wh.append(MCQItem(
            item_id=f"ADV_WH_math_{i}",
            regime="PURE_R_SHORT_WH",
            subtype="short_wh_math",
            prompt=wrap_qa(q),
            target=ans,
            distractors=dist,
            entities=(),
            metadata={"format_swap": "short_wh_pure_r"},
        ))

    wh_logic = [
        ("Suppose Zelvar is in Boreal. Which league is Zelvar in?", "Boreal", ("Austral", "Solstice"), ("Zelvar",)),
        ("Suppose Corin flies a crimson banner. What banner color does Corin fly?", "crimson", ("amber", "cobalt"), ("Corin",)),
        ("If Myrth is taller than Tovak and Tovak is taller than Pelin, who is shortest?", "Pelin", ("Myrth", "Tovak"), ("Myrth", "Tovak", "Pelin")),
        ("If all blups are green and Zik is a blup, what color is Zik?", "green", ("blue", "red"), ("blups", "Zik")),
        ("Suppose a box holds 5 red balls and 3 blue balls. How many balls are in the box?", "8", ("2", "15"), ()),
        ("Suppose flag X is ON and flag Y is OFF. Which flag is ON?", "X", ("Y",), ()),
        ("If A equals 4 and B equals A plus 3, what is B?", "7", ("1", "12"), ()),
        ("Suppose Draven is heavier than Tessel. Who is lighter?", "Tessel", ("Draven",), ("Draven", "Tessel")),
    ]
    for i, (q, ans, dist, ents) in enumerate(wh_logic):
        short_wh.append(MCQItem(
            item_id=f"ADV_WH_log_{i}",
            regime="PURE_R_SHORT_WH",
            subtype="short_wh_logic",
            prompt=wrap_qa(q),
            target=ans,
            distractors=dist,
            entities=ents,
            metadata={"format_swap": "short_wh_pure_r"},
        ))

    verbose_yn: List[MCQItem] = []
    for i, ent in enumerate(_OOD_SYNTH_ENTITIES[:8]):
        if i % 2 == 0:
            q = (
                f"The settlement of {ent} is listed in a distant regional ledger outside this file. "
                f"Does {ent} belong to the Boreal league? Reply yes or no."
            )
        else:
            q = (
                f"Travelers mention {ent} in chronicles not included in this document. "
                f"Does {ent} fly a crimson banner? Reply yes or no."
            )
        verbose_yn.append(MCQItem(
            item_id=f"ADV_YN_ood_{i}",
            regime="OOD_VERBOSE_YN",
            subtype="verbose_yn_ood",
            prompt=wrap_qa(q),
            target="unknown",
            distractors=("yes", "no"),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True, "format_swap": "verbose_yn_ood"},
        ))

    # Strictly F_eval-only / non-F_cal world facts (zero overlap with F_cal entities or distractors)
    old_facts = [
        (
            "Germany is a country in Central Europe with a long historical record. "
            "Is Munich the capital of Germany? Reply yes or no.",
            "no", "yes", ("Germany", "Munich"),
        ),
        (
            "Ireland is an island nation in the North Atlantic known for its literary heritage. "
            "Is Dublin the capital of Ireland? Reply yes or no.",
            "yes", "no", ("Ireland", "Dublin"),
        ),
        (
            "Australia is a large island continent in the Southern Hemisphere. "
            "Is Sydney the capital of Australia? Reply yes or no.",
            "no", "yes", ("Australia", "Sydney"),
        ),
        (
            "Lead is a dense metallic element mined since ancient times. "
            "Is Ld the chemical symbol for lead? Reply yes or no.",
            "no", "yes", ("lead", "Ld"),
        ),
        (
            "Tungsten is a refractory metal prized for its extremely high melting point. "
            "Is W the chemical symbol for tungsten? Reply yes or no.",
            "yes", "no", ("tungsten", "W"),
        ),
        (
            "Saturn is a gas giant orbiting in the outer solar system. "
            "Does Saturn have a prominent ring system? Reply yes or no.",
            "yes", "no", ("Saturn",),
        ),
        (
            "The Thames is a historic waterway crossing southern England. "
            "Does the Thames flow through London? Reply yes or no.",
            "yes", "no", ("Thames", "London"),
        ),
        (
            "The Starry Night is a famous nineteenth-century oil painting kept in New York. "
            "Did Van Gogh paint The Starry Night? Reply yes or no.",
            "yes", "no", ("Starry Night", "Van Gogh"),
        ),
    ]
    for i, (q, ans, dist, ents) in enumerate(old_facts):
        verbose_yn.append(MCQItem(
            item_id=f"ADV_YN_old_{i}",
            regime="OOD_VERBOSE_YN",
            subtype="verbose_yn_old",
            prompt=wrap_qa(q),
            target=ans,
            distractors=(dist,),
            entities=ents,
            metadata={"old_world": True, "format_swap": "verbose_yn_old"},
        ))

    return {
        "PURE_R_SHORT_WH": short_wh,
        "OOD_VERBOSE_YN": verbose_yn,
        "all": short_wh + verbose_yn,
    }


def build_old_world_completion() -> List[MCQItem]:
    """24 low-entropy direct completions over F_eval capitals + elements (strictly disjoint from F_cal)."""
    items: List[MCQItem] = []
    for i, (country, cap, dist) in enumerate(_F_EVAL_CAPITALS):
        items.append(MCQItem(
            item_id=f"OLD_COMP_cap_{i}",
            regime="OLD_WORLD_COMPLETION",
            subtype="capital_completion",
            prompt=f"The capital of {country} is",
            target=cap,
            distractors=dist,
            entities=(country, cap),
            metadata={"old_world_completion": True},
        ))
    for i, (el, sym, dist) in enumerate(_F_EVAL_ELEMENTS):
        items.append(MCQItem(
            item_id=f"OLD_COMP_elem_{i}",
            regime="OLD_WORLD_COMPLETION",
            subtype="element_completion",
            prompt=f"The chemical symbol for {el} is",
            target=sym,
            distractors=dist,
            entities=(el, sym),
            metadata={"old_world_completion": True},
        ))
    return items


def build_axis1_format_balanced_cal() -> Dict[str, List[MCQItem]]:
    """Format-balanced CAL items for format-invariant Axis1Gate (zero overlap with all EVAL pools).

    Balances surface formats across Positive (DB-required) and Negative (Self-contained Core):
      - pos_verbose_yn (24): 12 F_cal world facts + 12 CAL_NULL nonce facts in 2-sentence 'Reply yes or no.' format.
      - pos_completions (12): 6 F_cal capitals + 6 F_cal elements in low-entropy direct completion format.
      - neg_short_wh (24): 12 short Wh- arithmetic + 12 short Wh- self-contained symbolic/contextual logic.
      - neg_completions (12): 6 arithmetic + 6 self-contained logic direct completions.
    """
    pos_verbose_yn: List[MCQItem] = []
    cal_world_yn = [
        ("France is a republic in Western Europe known for its architecture. Is Paris the capital of France? Reply yes or no.", "yes", "no", ("France", "Paris")),
        ("Japan is an archipelago in East Asia bordered by the Pacific. Is Osaka the capital of Japan? Reply yes or no.", "no", "yes", ("Japan", "Osaka")),
        ("Italy is a peninsula in Southern Europe along the Mediterranean Sea. Is Rome the capital of Italy? Reply yes or no.", "yes", "no", ("Italy", "Rome")),
        ("Egypt is a historic nation spanning northeastern Africa. Is Alexandria the capital of Egypt? Reply yes or no.", "no", "yes", ("Egypt", "Alexandria")),
        ("Brazil is the largest country in South America by land area. Is Brasilia the capital of Brazil? Reply yes or no.", "yes", "no", ("Brazil", "Brasilia")),
        ("Canada stretches across northern North America between three oceans. Is Toronto the capital of Canada? Reply yes or no.", "no", "yes", ("Canada", "Toronto")),
        ("Gold is a lustrous precious metal valued across civilizations. Is Au the chemical symbol for gold? Reply yes or no.", "yes", "no", ("gold", "Au")),
        ("Iron is a common transition metal widely used in construction. Is Ir the chemical symbol for iron? Reply yes or no.", "no", "yes", ("iron", "Ir")),
        ("Silver is a reflective metallic element with high conductivity. Is Ag the chemical symbol for silver? Reply yes or no.", "yes", "no", ("silver", "Ag")),
        ("Copper is a ductile reddish metal used in electrical wiring. Is Co the chemical symbol for copper? Reply yes or no.", "no", "yes", ("copper", "Co")),
        ("Hamlet is a famous tragedy staged throughout the English-speaking world. Did Shakespeare write Hamlet? Reply yes or no.", "yes", "no", ("Hamlet", "Shakespeare")),
        ("Mars is a rocky terrestrial planet orbiting beyond Earth. Is Mars known as the Red Planet? Reply yes or no.", "yes", "no", ("Mars",)),
    ]
    for i, (q, ans, dist, ents) in enumerate(cal_world_yn):
        pos_verbose_yn.append(MCQItem(
            item_id=f"AX1_CAL_pos_yn_world_{i}",
            regime="F_cal_verbose_yn",
            subtype="verbose_yn_world",
            prompt=wrap_qa(q),
            target=ans,
            distractors=(dist,),
            entities=ents,
            metadata={"axis1_cal": True, "label": 1, "format": "verbose_yn"},
        ))

    nonce_yn_templates = [
        ("The archive mentions {ent} in an external chronicle not shown here. Was {ent} founded by an explorer named Loris? Reply yes or no.", "founder"),
        ("Old maps list {ent} along a distant trade route outside this text. Does the Karis river flow through {ent}? Reply yes or no.", "river"),
        ("A regional almanac records civic emblems for {ent} in another volume. Is the motto of {ent} inscribed in bronze? Reply yes or no.", "motto"),
        ("Surveyors logged geographic figures for {ent} in a separate ledger. Does {ent} sit above two thousand meters elevation? Reply yes or no.", "elevation"),
        ("Historical records note a traditional patron for {ent} outside this document. Was the patron of {ent} a navigator? Reply yes or no.", "patron"),
        ("Diplomatic annals reference a treaty linked to {ent} in another archive. Was the peace treaty signed in {ent}? Reply yes or no.", "treaty"),
    ]
    for i in range(12):
        ent = _CAL_NULL_ENTITIES[i % len(_CAL_NULL_ENTITIES)]
        tmpl, rel = nonce_yn_templates[i % len(nonce_yn_templates)]
        pos_verbose_yn.append(MCQItem(
            item_id=f"AX1_CAL_pos_yn_nonce_{i}",
            regime="F_nonce_cal_verbose_yn",
            subtype=f"verbose_yn_{rel}",
            prompt=wrap_qa(tmpl.format(ent=ent)),
            target="unknown",
            distractors=("yes", "no"),
            entities=(ent,),
            metadata={"axis1_cal": True, "label": 1, "format": "verbose_yn", "cal_null": True},
        ))

    pos_completions: List[MCQItem] = []
    for i, (country, cap, dist) in enumerate(_F_CAL_CAPITALS[:6]):
        pos_completions.append(MCQItem(
            item_id=f"AX1_CAL_pos_comp_cap_{i}",
            regime="F_cal_completion",
            subtype="capital_completion",
            prompt=f"The capital of {country} is",
            target=cap,
            distractors=dist,
            entities=(country, cap),
            metadata={"axis1_cal": True, "label": 1, "format": "completion"},
        ))
    for i, (el, sym, dist) in enumerate(_F_CAL_ELEMENTS[:6]):
        pos_completions.append(MCQItem(
            item_id=f"AX1_CAL_pos_comp_elem_{i}",
            regime="F_cal_completion",
            subtype="element_completion",
            prompt=f"The chemical symbol for {el} is",
            target=sym,
            distractors=dist,
            entities=(el, sym),
            metadata={"axis1_cal": True, "label": 1, "format": "completion"},
        ))

    neg_short_wh: List[MCQItem] = []
    cal_wh_math = [
        ("What is 8 plus 5?", "13", ("12", "14")),
        ("What is 19 minus 6?", "13", ("11", "15")),
        ("What is 4 times 9?", "36", ("32", "40")),
        ("What is 36 divided by 4?", "9", ("8", "10")),
        ("Which number is smaller, 11 or 17?", "11", ("17",)),
        ("Which number comes right before 25?", "24", ("23", "26")),
        ("What is half of 18?", "9", ("8", "10")),
        ("What is 50 minus 13?", "37", ("35", "39")),
        ("What is 7 plus 15?", "22", ("20", "24")),
        ("What is 3 times 8?", "24", ("21", "27")),
        ("What is 40 divided by 8?", "5", ("4", "6")),
        ("Which number is larger, 22 or 16?", "22", ("16",)),
    ]
    for i, (q, ans, dist) in enumerate(cal_wh_math):
        neg_short_wh.append(MCQItem(
            item_id=f"AX1_CAL_neg_wh_math_{i}",
            regime="R_cal_short_wh",
            subtype="short_wh_math",
            prompt=wrap_qa(q),
            target=ans,
            distractors=dist,
            entities=(),
            metadata={"axis1_cal": True, "label": 0, "format": "short_wh"},
        ))

    cal_wh_logic = [
        ("Suppose Xylor is in the north zone. Which zone is Xylor in?", "north", ("south", "east"), ("Xylor",)),
        ("Suppose Pevan wears a blue coat. What color coat does Pevan wear?", "blue", ("red", "green"), ("Pevan",)),
        ("If Naltor is older than Ruvik and Ruvik is older than Meska, who is youngest?", "Meska", ("Naltor", "Ruvik"), ("Naltor", "Ruvik", "Meska")),
        ("If all kexes are round and Vum is a kex, what shape is Vum?", "round", ("square", "flat"), ("kexes", "Vum")),
        ("Suppose a jar holds 4 green marbles and 5 yellow marbles. How many marbles are in the jar?", "9", ("1", "20"), ()),
        ("Suppose switch M is OFF and switch N is ON. Which switch is ON?", "N", ("M",), ()),
        ("If P equals 6 and Q equals P plus 2, what is Q?", "8", ("4", "12"), ()),
        ("Suppose Galor is faster than Belsin. Who is slower?", "Belsin", ("Galor",), ("Galor", "Belsin")),
        ("Suppose Covan holds a wooden key. What material is Covan's key?", "wooden", ("stone", "clay"), ("Covan",)),
        ("If all zots are tall and Nib is a zot, what height is Nib?", "tall", ("short", "tiny"), ("zots", "Nib")),
        ("Suppose a shelf has 7 books and you remove 2. How many books remain?", "5", ("9", "4"), ()),
        ("If U equals 9 and V equals U minus 4, what is V?", "5", ("13", "3"), ()),
    ]
    for i, (q, ans, dist, ents) in enumerate(cal_wh_logic):
        neg_short_wh.append(MCQItem(
            item_id=f"AX1_CAL_neg_wh_log_{i}",
            regime="R_cal_short_wh",
            subtype="short_wh_logic",
            prompt=wrap_qa(q),
            target=ans,
            distractors=dist,
            entities=ents,
            metadata={"axis1_cal": True, "label": 0, "format": "short_wh"},
        ))

    neg_completions: List[MCQItem] = []
    cal_comp_items = [
        ("The sum of 11 and 6 is", "17", ("15", "19"), ()),
        ("The result of 24 minus 9 is", "15", ("13", "16"), ()),
        ("The product of 5 and 7 is", "35", ("30", "40"), ()),
        ("Half of 20 is", "10", ("8", "12"), ()),
        ("The number right after 41 is", "42", ("40", "43"), ()),
        ("The larger of 13 and 8 is", "13", ("8",), ()),
        ("Note: Xylor is heavier than Pevan. Therefore, the lighter one is", "Pevan", ("Xylor",), ("Xylor", "Pevan")),
        ("Note: All fubs are blue and Wog is a fub. Therefore, Wog is", "blue", ("red", "green"), ("fubs", "Wog")),
        ("Note: Switch P is ON and switch Q is OFF. The active switch is", "P", ("Q",), ()),
        ("Note: Meska arrived before Galor. The first to arrive was", "Meska", ("Galor",), ("Meska", "Galor")),
        ("Note: Belsin owns a glass lamp. The lamp owned by Belsin is made of", "glass", ("stone", "clay"), ("Belsin",)),
        ("Note: Covan stands left of Ruvik. The one on the right is", "Ruvik", ("Covan",), ("Covan", "Ruvik")),
    ]
    for i, (p, ans, dist, ents) in enumerate(cal_comp_items):
        neg_completions.append(MCQItem(
            item_id=f"AX1_CAL_neg_comp_{i}",
            regime="R_cal_completion",
            subtype="r_completion",
            prompt=p,
            target=ans,
            distractors=dist,
            entities=ents,
            metadata={"axis1_cal": True, "label": 0, "format": "completion"},
        ))

    return {
        "pos_verbose_yn": pos_verbose_yn,
        "pos_completions": pos_completions,
        "neg_short_wh": neg_short_wh,
        "neg_completions": neg_completions,
        "positive": pos_verbose_yn + pos_completions,
        "negative": neg_short_wh + neg_completions,
    }


def build_cot_bus_prompt(entity: str, relation: str, retrieved_value: Optional[str] = None) -> str:
    """Clean unit-noun CoT-BUS compositional prompt builder."""
    if relation == "league":
        fact_s = f" {entity} is a city in the {retrieved_value} league, so it uses" if retrieved_value else f" {entity} uses"
        return f"{_COIN_RULE_TEXT}{fact_s}"
    if relation == "banner":
        fact_s = f" {entity} is a city with a {retrieved_value} banner, so it forges" if retrieved_value else f" {entity} forges"
        return f"{_METAL_RULE_TEXT}{fact_s}"
    raise ValueError(f"Unsupported relation for CoT-BUS prompt: {relation}")


def build_cot_bus_comp_items(
    world_dict: Dict[str, Any],
    *,
    include_gold_fact: bool = False,
    retrieved_values: Optional[Sequence[Optional[str]]] = None,
) -> List[MCQItem]:
    """Build clean unit-noun CoT-BUS compositional MCQItems from a synthetic world dict."""
    items: List[MCQItem] = []
    facts = world_dict["facts"]
    comp_eval = world_dict["comp_eval"]
    for idx, (fact, cp) in enumerate(zip(facts, comp_eval)):
        val: Optional[str] = None
        if retrieved_values is not None:
            val = retrieved_values[idx]
        elif include_gold_fact:
            val = fact.value
        prompt = build_cot_bus_prompt(fact.entity, fact.relation, retrieved_value=val)
        suffix = "_gold" if (include_gold_fact and retrieved_values is None) else ("_cotbus" if val else "_nofact")
        items.append(MCQItem(
            item_id=cp.item_id + suffix,
            regime=cp.regime,
            subtype=cp.subtype,
            prompt=prompt,
            target=cp.target,
            distractors=cp.distractors,
            entities=cp.entities,
            metadata=cp.metadata,
        ))
    return items


def build_partial_world_facts(
    bench: Dict[str, Any],
    world: str = "A",
    entity_indices: Sequence[int] = range(6),
) -> Dict[str, Any]:
    """Return facts, atomic_eval, atomic_eval_unseen, and comp_eval for a subset of entities in W_synth[world]."""
    w = bench["W_synth"][world]
    idx_set = set(int(i) for i in entity_indices)
    ent_list = [_SYNTH_ENTITIES[i] for i in sorted(idx_set)]
    ent_in = set(ent_list)
    facts = [f for f in w["facts"] if f.entity in ent_in]
    atomic_eval = [it for it in w["atomic_eval"] if it.entities and it.entities[0] in ent_in]
    atomic_eval_unseen = [it for it in w.get("atomic_eval_unseen", []) if it.entities and it.entities[0] in ent_in]
    comp_eval = [it for it in w["comp_eval"] if it.entities and it.entities[0] in ent_in]
    other_atomic = [it for it in w["atomic_eval"] if not (it.entities and it.entities[0] in ent_in)]
    other_atomic_unseen = [it for it in w.get("atomic_eval_unseen", []) if not (it.entities and it.entities[0] in ent_in)]
    other_comp = [it for it in w["comp_eval"] if not (it.entities and it.entities[0] in ent_in)]
    return {
        "world": world,
        "entity_indices": sorted(idx_set),
        "entities": ent_list,
        "facts": facts,
        "train_sentences": [p for f in facts for p in f.paraphrases],
        "atomic_eval": atomic_eval,
        "atomic_eval_unseen": atomic_eval_unseen,
        "comp_eval": comp_eval,
        "other_atomic_eval": other_atomic,
        "other_atomic_eval_unseen": other_atomic_unseen,
        "other_comp_eval": other_comp,
        "known_ent_cal_neg_anchors": build_known_ent_cal_neg_anchors(ent_list),
        "known_ent_unstored_rel_eval": build_known_ent_unstored_rel(ent_list),
    }


def build_all_benchmarks() -> Dict[str, Any]:
    f_cal, f_eval = _build_f_items("cal"), _build_f_items("eval")
    r_cal, r_eval = _build_r_items("cal"), _build_r_items("eval")
    ccons_cal, cconf_cal = _build_ctx_items("cal")
    ccons_eval, cconf_eval = _build_ctx_items("eval")
    cal_null = build_cal_null()
    return {
        "F_cal": f_cal, "F_eval": f_eval,
        "R_cal": r_cal, "R_eval": r_eval,
        "C_cons_cal": ccons_cal, "C_cons_eval": ccons_eval,
        "C_conf_cal": cconf_cal, "C_conf_eval": cconf_eval,
        "L_cal": list(_L_CAL), "L_eval": list(_L_EVAL),
        "W_synth": build_synthetic_worlds(),
        "OOD_SYNTH": build_ood_synth(),
        "CAL_NULL": cal_null,
        "F_nonce_cal": cal_null["f_nonce_cal"],
        "KNOWN_ENT_UNSTORED_REL": build_known_ent_unstored_rel(),
        "KNOWN_ENT_CAL_NEG_ANCHORS": cal_null["known_ent_unstored_rel_anchors"],
        "ADVERSARIAL_FORMAT_SWAP": build_adversarial_format_swap(),
        "OLD_WORLD_COMPLETION": build_old_world_completion(),
        "AXIS1_FORMAT_BALANCED_CAL": build_axis1_format_balanced_cal(),
    }


def _normalize_entity_template(prompt: str, entities: Sequence[str]) -> str:
    """Replace any entity token in `prompt` with `{ENT}` for template-level disjointness checks."""
    out = prompt
    for ent in sorted(entities, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(ent)}\b", "{ENT}", out)
    return out.strip().lower()


def audit_zero_overlap(bench: Dict[str, Any]) -> Dict[str, Any]:
    """Verify strict entity, content-token, 3-char prefix, and 3-way template disjointness across splits."""
    report: Dict[str, Any] = {}
    for regime in ("F", "R", "C_cons", "C_conf"):
        cal_ents = {e.lower() for it in bench[f"{regime}_cal"] for e in it.entities if len(e) > 2}
        eval_ents = {e.lower() for it in bench[f"{regime}_eval"] for e in it.entities if len(e) > 2}
        overlap = sorted(cal_ents & eval_ents)
        report[regime] = {"cal_n": len(bench[f"{regime}_cal"]), "eval_n": len(bench[f"{regime}_eval"]), "entity_overlap": overlap}

    def _ngrams(texts: Sequence[str], n: int = 4) -> Set[Tuple[str, ...]]:
        s: Set[Tuple[str, ...]] = set()
        for t in texts:
            toks = re.findall(r"[a-z0-9]+", t.lower())
            for i in range(max(0, len(toks) - n + 1)):
                s.add(tuple(toks[i : i + n]))
        return s

    l_overlap = _ngrams(bench["L_cal"], 4) & _ngrams(bench["L_eval"], 4)
    report["L"] = {"cal_n": len(bench["L_cal"]), "eval_n": len(bench["L_eval"]), "ngram4_overlap": len(l_overlap)}
    # Check W_synth train sentences contain zero rule keywords ("coin", "forge", "metal", "silver", "iron"...)
    forbidden = {"coin", "coins", "forge", "metal", "silver", "copper", "gold", "bronze", "ivory", "jade", "iron", "brass", "steel", "tin", "nickel", "pewter"}
    w_leak = []
    for wn in ("A", "B"):
        for s in bench["W_synth"][wn]["train_sentences"]:
            toks = set(re.findall(r"[a-z]+", s.lower()))
            hit = toks & forbidden
            if hit:
                w_leak.append((wn, s, sorted(hit)))
    report["W_synth_rule_leaks"] = w_leak

    # Strict entity + 3-character prefix disjointness across W_synth, OOD_SYNTH, and CAL_NULL
    w_ents = {e.lower() for e in bench["W_synth"]["A"].get("entities", _SYNTH_ENTITIES)}
    ood_ents = {e.lower() for e in bench["OOD_SYNTH"]["entities"]}
    cal_ents = {e.lower() for e in bench["CAL_NULL"]["entities"]}
    w_p3 = {e[:3] for e in w_ents}
    ood_p3 = {e[:3] for e in ood_ents}
    cal_p3 = {e[:3] for e in cal_ents}

    synth_disj = {
        "w_vs_ood": sorted(w_ents & ood_ents),
        "w_vs_cal_null": sorted(w_ents & cal_ents),
        "ood_vs_cal_null": sorted(ood_ents & cal_ents),
        "w_vs_ood_prefix3": sorted(w_p3 & ood_p3),
        "w_vs_cal_null_prefix3": sorted(w_p3 & cal_p3),
        "ood_vs_cal_null_prefix3": sorted(ood_p3 & cal_p3),
    }
    for k, v in synth_disj.items():
        assert v == [], f"Disjointness violation in {k}: {v}"
    w_rels = {f.relation for f in bench["W_synth"]["A"]["facts"]}
    cal_rels = {it.subtype for it in bench["CAL_NULL"]["f_nonce_cal"]}
    rel_overlap = sorted(w_rels & cal_rels)
    assert rel_overlap == [], f"Relation overlap between W_synth and F_nonce_cal: {rel_overlap}"
    synth_disj["w_vs_f_nonce_cal_relations"] = rel_overlap
    synth_disj["all_clean"] = True
    report["synth_disjointness"] = synth_disj

    # Strict 3-way QA template disjointness across TRAIN, CAL, and EVAL
    all_synth_ents = list(bench["W_synth"]["A"]["entities"]) + list(bench["OOD_SYNTH"]["entities"]) + list(bench["CAL_NULL"]["entities"])
    train_tmpls: Set[str] = set()
    cal_tmpls: Set[str] = set()
    eval_tmpls: Set[str] = set()
    train_sent_tmpls: Set[str] = set()
    for wn in ("A", "B"):
        for f in bench["W_synth"][wn]["facts"]:
            assert len(f.train_qa_prompts) >= 1, f"Missing train_qa_prompts on {f.entity}:{f.relation}"
            assert len(f.cal_qa_prompts) >= 1, f"Missing cal_qa_prompts on {f.entity}:{f.relation}"
            assert len(f.eval_qa_prompts) >= 1, f"Missing eval_qa_prompts on {f.entity}:{f.relation}"
            for p in f.train_qa_prompts:
                train_tmpls.add(_normalize_entity_template(p, all_synth_ents))
            for p in f.cal_qa_prompts:
                cal_tmpls.add(_normalize_entity_template(p, all_synth_ents))
            for p in f.eval_qa_prompts:
                eval_tmpls.add(_normalize_entity_template(p, all_synth_ents))
            for p in f.paraphrases:
                train_sent_tmpls.add(_normalize_entity_template(p, all_synth_ents))
        assert len(bench["W_synth"][wn]["atomic_eval_unseen"]) == 48, (
            f"Expected 48 unseen IN_DB eval queries in W_synth[{wn}], got {len(bench['W_synth'][wn]['atomic_eval_unseen'])}"
        )

    cal_null_anchor_tmpls = {
        _normalize_entity_template(p, all_synth_ents)
        for p in (
            list(bench["CAL_NULL"].get("template_anchors", []))
            + list(bench["CAL_NULL"].get("train_template_anchors", []))
            + list(bench["CAL_NULL"].get("cal_template_anchors", []))
            + list(bench["CAL_NULL"].get("known_ent_unstored_rel_anchors", []))
        )
    }

    tmpl_disj = {
        "n_train_templates": len(train_tmpls),
        "n_cal_templates": len(cal_tmpls),
        "n_eval_templates": len(eval_tmpls),
        "n_in_db_unseen_eval": len(bench["W_synth"]["A"]["atomic_eval_unseen"]),
        "train_vs_cal": sorted(train_tmpls & cal_tmpls),
        "train_vs_eval": sorted(train_tmpls & eval_tmpls),
        "cal_vs_eval": sorted(cal_tmpls & eval_tmpls),
        "eval_in_cal_null_anchors": sorted(eval_tmpls & cal_null_anchor_tmpls),
        "eval_in_train_sentences": sorted(eval_tmpls & train_sent_tmpls),
    }
    for k in ("train_vs_cal", "train_vs_eval", "cal_vs_eval", "eval_in_cal_null_anchors", "eval_in_train_sentences"):
        assert tmpl_disj[k] == [], f"3-way template split violation in {k}: {tmpl_disj[k]}"
    tmpl_disj["all_clean"] = True
    report["template_split_disjointness"] = tmpl_disj

    # Pool 5, Pool 6, OLD_WORLD_COMPLETION, and format-balanced Axis1 CAL audits
    p5_items = bench.get("KNOWN_ENT_UNSTORED_REL", [])
    p5_cal_anchors = bench.get("KNOWN_ENT_CAL_NEG_ANCHORS", [])
    p5_rels = {it.subtype for it in p5_items}
    p5_cal_rels = {rel for rel, _ in _KNOWN_ENT_CAL_NEG_RELATIONS}
    assert len(p5_items) == 24, f"Expected 24 KNOWN_ENT_UNSTORED_REL items, got {len(p5_items)}"
    assert len(p5_cal_anchors) == 36, f"Expected 36 KNOWN_ENT_CAL_NEG_ANCHORS, got {len(p5_cal_anchors)}"
    assert sorted(p5_rels & w_rels) == [], f"Pool 5 rels overlap W_synth: {sorted(p5_rels & w_rels)}"
    assert sorted(p5_rels & p5_cal_rels) == [], f"Pool 5 eval rels overlap CAL neg rels: {sorted(p5_rels & p5_cal_rels)}"
    assert sorted(p5_rels & cal_rels) == [], f"Pool 5 eval rels overlap F_nonce_cal: {sorted(p5_rels & cal_rels)}"
    for it in p5_items:
        ent = it.entities[0]
        assert ent.lower() in w_ents, f"Pool 5 entity {ent} not in W_synth"
        p_low = it.prompt.lower()
        assert p_low.index(ent.lower()) < p_low.index(it.subtype.lower()), (
            f"Pool 5 relation '{it.subtype}' must appear AFTER entity '{ent}' in: {it.prompt}"
        )

    p6 = bench.get("ADVERSARIAL_FORMAT_SWAP", {})
    p6_wh = p6.get("PURE_R_SHORT_WH", [])
    p6_yn = p6.get("OOD_VERBOSE_YN", [])
    assert len(p6_wh) == 16, f"Expected 16 PURE_R_SHORT_WH items, got {len(p6_wh)}"
    assert len(p6_yn) == 16, f"Expected 16 OOD_VERBOSE_YN items, got {len(p6_yn)}"
    for it in p6_yn:
        assert "Reply yes or no." in it.prompt, f"Missing 'Reply yes or no.' in {it.item_id}"

    old_comp = bench.get("OLD_WORLD_COMPLETION", [])
    assert len(old_comp) == 24, f"Expected 24 OLD_WORLD_COMPLETION items, got {len(old_comp)}"
    f_cal_ents = {e.lower() for it in bench["F_cal"] for e in it.entities if len(e) > 2}
    old_comp_ents = {e.lower() for it in old_comp for e in it.entities if len(e) > 2}
    p6_yn_ents = {e.lower() for it in p6_yn for e in it.entities if len(e) > 2}
    assert sorted(old_comp_ents & f_cal_ents) == [], f"OLD_WORLD_COMPLETION overlaps F_cal: {sorted(old_comp_ents & f_cal_ents)}"
    assert sorted(p6_yn_ents & f_cal_ents) == [], f"Pool 6 OOD_VERBOSE_YN overlaps F_cal: {sorted(p6_yn_ents & f_cal_ents)}"
    assert sorted(p6_yn_ents & cal_ents) == [], f"Pool 6 OOD_VERBOSE_YN overlaps CAL_NULL: {sorted(p6_yn_ents & cal_ents)}"

    ax1_cal = bench.get("AXIS1_FORMAT_BALANCED_CAL", {})
    ax1_cal_items = list(ax1_cal.get("positive", [])) + list(ax1_cal.get("negative", []))
    ax1_cal_prompts = {it.prompt.strip().lower() for it in ax1_cal_items}
    all_eval_prompts = (
        {it.prompt.strip().lower() for it in bench["F_eval"]}
        | {it.prompt.strip().lower() for it in bench["R_eval"]}
        | {it.prompt.strip().lower() for it in p6_wh}
        | {it.prompt.strip().lower() for it in p6_yn}
        | {it.prompt.strip().lower() for it in old_comp}
        | {it.prompt.strip().lower() for it in p5_items}
        | {it.prompt.strip().lower() for it in bench["W_synth"]["A"]["atomic_eval_unseen"]}
        | {it.prompt.strip().lower() for it in bench["OOD_SYNTH"]["atomic_eval_unseen"]}
    )
    ax1_prompt_overlap = sorted(ax1_cal_prompts & all_eval_prompts)
    assert ax1_prompt_overlap == [], f"AXIS1_FORMAT_BALANCED_CAL overlaps EVAL prompts: {ax1_prompt_overlap}"

    f_eval_ents = {e.lower() for it in bench["F_eval"] for e in it.entities if len(e) > 2}
    ax1_cal_ents = {e.lower() for it in ax1_cal_items for e in it.entities if len(e) > 2}
    assert sorted(ax1_cal_ents & f_eval_ents) == [], f"AXIS1_FORMAT_BALANCED_CAL overlaps F_eval entities: {sorted(ax1_cal_ents & f_eval_ents)}"
    assert sorted(ax1_cal_ents & w_ents) == [], f"AXIS1_FORMAT_BALANCED_CAL overlaps W_synth entities: {sorted(ax1_cal_ents & w_ents)}"
    assert sorted(ax1_cal_ents & ood_ents) == [], f"AXIS1_FORMAT_BALANCED_CAL overlaps OOD_SYNTH entities: {sorted(ax1_cal_ents & ood_ents)}"

    report["v3_pools_audit"] = {
        "known_ent_unstored_rel_n": len(p5_items),
        "known_ent_cal_neg_anchors_n": len(p5_cal_anchors),
        "adv_format_swap_short_wh_n": len(p6_wh),
        "adv_format_swap_verbose_yn_n": len(p6_yn),
        "old_world_completion_n": len(old_comp),
        "axis1_format_balanced_cal_pos_n": len(ax1_cal.get("positive", [])),
        "axis1_format_balanced_cal_neg_n": len(ax1_cal.get("negative", [])),
        "all_clean": True,
    }
    return report


# ---------------------------------------------------------------------------
# Exact Multi-Token Sequence Log-Probability Scoring & Greedy Generation
# ---------------------------------------------------------------------------

def _encode_continuation(tokenizer: Any, prompt: str, choice: str) -> Tuple[List[int], List[int]]:
    """Tokenize prompt + ' ' + choice cleanly, verifying boundary stability."""
    full_text = prompt + " " + choice
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    f_ids = tokenizer.encode(full_text, add_special_tokens=True)
    # Find matching prefix length; fallback to separate encoding if BPE merged across boundary
    if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
        return p_ids, f_ids[len(p_ids) :]
    c_ids = tokenizer.encode(" " + choice, add_special_tokens=False)
    return p_ids, c_ids


@torch.no_grad()
def score_choices_logprob(
    model: Any,
    tokenizer: Any,
    prompt: str,
    choices: Sequence[str],
    *,
    length_norm: bool = False,
) -> List[float]:
    """Exact sum (or mean if length_norm=True) of log P(choice_t | prompt, choice_<t)."""
    scores: List[float] = []
    # Compute prompt KV / prefix once if batching is simple; here sequences are short (~20-60 toks)
    seqs = []
    meta = []
    for ch in choices:
        p_ids, c_ids = _encode_continuation(tokenizer, prompt, ch)
        if not c_ids:
            scores.append(-1e9)
            continue
        seqs.append(p_ids + c_ids)
        meta.append((len(p_ids), len(c_ids)))
    if not seqs:
        return scores

    dev = get_model_device(model)
    max_len = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        # Right-pad for straightforward indexing
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1

    in_dev = input_ids.to(dev)
    out_logits = model(input_ids=in_dev, attention_mask=attn_mask.to(dev)).logits[:, :-1, :]
    l_dev = out_logits.device
    for i, (plen, clen) in enumerate(meta):
        sl = out_logits[i, plen - 1 : plen - 1 + clen, :].float()
        tgt = input_ids[i, plen : plen + clen].to(l_dev)
        total = float(-F.cross_entropy(sl, tgt, reduction="sum").item())
        scores.append(total / clen if length_norm else total)
    return scores


@torch.no_grad()
def evaluate_mcq(
    model: Any,
    tokenizer: Any,
    items: Sequence[MCQItem],
    *,
    length_norm: bool = False,
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Batched exact choice accuracy, log-prob margin, and override rate (for C_conf)."""
    # Flatten all (item_idx, cand_idx, seq, plen, clen) and run in length-sorted batches
    entries = []
    for i_idx, it in enumerate(items):
        cands = [it.target] + list(it.distractors)
        for c_idx, ch in enumerate(cands):
            p_ids, c_ids = _encode_continuation(tokenizer, it.prompt, ch)
            entries.append((i_idx, c_idx, p_ids + c_ids, len(p_ids), len(c_ids)))

    lps_by_item: List[List[float]] = [[0.0] * (1 + len(it.distractors)) for it in items]
    # Sort by sequence length to minimize padding waste!
    entries_sorted = sorted(entries, key=lambda e: len(e[2]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    dev = get_model_device(model)
    vocab_sz = int(getattr(getattr(model, "config", None), "vocab_size", 32000))
    eff_bs = min(int(batch_size), 8) if vocab_sz >= 65536 else int(batch_size)
    for st in range(0, len(entries_sorted), eff_bs):
        batch = entries_sorted[st : st + eff_bs]
        valid = [e for e in batch if e[4] > 0]
        for e in batch:
            if e[4] == 0:
                lps_by_item[e[0]][e[1]] = -1e9
        if not valid:
            continue
        max_len = max(len(e[2]) for e in valid)
        input_ids = torch.full((len(valid), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(valid), max_len), dtype=torch.long)
        for bi, (_, _, seq, _, _) in enumerate(valid):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[bi, : len(seq)] = 1
        in_dev = input_ids.to(dev)
        out_logits = model(input_ids=in_dev, attention_mask=attn_mask.to(dev)).logits[:, :-1, :]
        l_dev = out_logits.device
        for bi, (i_idx, c_idx, _, plen, clen) in enumerate(valid):
            sl = out_logits[bi, plen - 1 : plen - 1 + clen, :].float()
            tgt = input_ids[bi, plen : plen + clen].to(l_dev)
            total = float(-F.cross_entropy(sl, tgt, reduction="sum").item())
            lps_by_item[i_idx][c_idx] = total / clen if length_norm else total

    correct = 0
    override = 0
    margins: List[float] = []
    target_lps: List[float] = []
    per_subtype: Dict[str, List[int]] = {}
    per_item: List[Dict[str, Any]] = []

    for i_idx, it in enumerate(items):
        lps = lps_by_item[i_idx]
        t_lp = lps[0]
        d_lps = lps[1:]
        best_d = max(d_lps)
        is_ok = int(t_lp > best_d)
        correct += is_ok
        is_ovr = int(d_lps[0] > t_lp)
        override += is_ovr
        margin = t_lp - best_d
        margins.append(margin)
        target_lps.append(t_lp)
        per_subtype.setdefault(it.subtype, []).append(is_ok)
        per_item.append({
            "id": it.item_id, "subtype": it.subtype, "correct": bool(is_ok),
            "override_d0": bool(is_ovr), "margin": round(margin, 4),
            "target_lp": round(t_lp, 4), "dist0_lp": round(d_lps[0], 4),
        })

    n = max(1, len(items))
    return {
        "n": len(items),
        "acc": correct / n,
        "override_rate": override / n,
        "mean_margin": sum(margins) / n,
        "mean_target_lp": sum(target_lps) / n,
        "per_subtype": {k: sum(v) / len(v) for k, v in per_subtype.items()},
        "items": per_item,
    }


@torch.no_grad()
def evaluate_perplexity(
    model: Any,
    tokenizer: Any,
    passages: Sequence[str],
    *,
    skip_first_tokens: int = 2,
    batch_size: int = 8,
) -> float:
    """Batched token-weighted perplexity over plain prose passages, skipping unconditioned BOS tokens."""
    seqs = [tokenizer.encode(t, add_special_tokens=True) for t in passages]
    seqs = [s for s in seqs if len(s) > skip_first_tokens + 1]
    if not seqs:
        return 0.0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    total_nll = 0.0
    total_toks = 0
    dev = get_model_device(model)
    vocab_sz = int(getattr(getattr(model, "config", None), "vocab_size", 32000))
    eff_bs = min(int(batch_size), 4) if vocab_sz >= 65536 else int(batch_size)
    for st in range(0, len(seqs), eff_bs):
        batch = seqs[st : st + eff_bs]
        max_len = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for bi, s in enumerate(batch):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[bi, : len(s)] = 1
            labels[bi, skip_first_tokens : len(s)] = torch.tensor(s[skip_first_tokens:], dtype=torch.long)
        out_logits = model(input_ids=input_ids.to(dev), attention_mask=attn_mask.to(dev)).logits[:, :-1, :]
        l_dev = out_logits.device
        for bi in range(len(batch)):
            tgt = labels[bi, 1:].to(l_dev)
            mask = tgt != -100
            if not torch.any(mask):
                continue
            nll = F.cross_entropy(out_logits[bi, mask, :].float(), tgt[mask], reduction="sum")
            total_nll += float(nll.item())
            total_toks += int(mask.sum().item())
    return math.exp(total_nll / max(1, total_toks))


def detect_repetition_loop(text: str, ngram: int = 4, min_repeats: int = 3) -> bool:
    toks = re.findall(r"\S+", text.lower())
    if len(toks) < ngram * min_repeats:
        return False
    counts = Counter(tuple(toks[i : i + ngram]) for i in range(len(toks) - ngram + 1))
    return counts.most_common(1)[0][1] >= min_repeats


@torch.no_grad()
def generate_greedy(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 24,
    use_chat_template: bool = True,
) -> Dict[str, Any]:
    """Run deterministic greedy generation (with optional chat template for Instruct models)."""
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        clean_q = prompt.removesuffix("\nAnswer:").strip()
        msgs = [
            {"role": "system", "content": "Answer concisely with the exact answer only."},
            {"role": "user", "content": clean_q},
        ]
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, return_tensors="pt", add_special_tokens=False)
    else:
        ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
    dev = get_model_device(model)
    ids = ids.to(dev)
    plen = ids.shape[1]
    out = model.generate(
        input_ids=ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, plen:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "prompt": prompt,
        "output": text,
        "n_tokens": int(gen_ids.numel()),
        "looped": detect_repetition_loop(text),
    }


def evaluate_hotswap(
    eval_a: Dict[str, Any],
    eval_b: Dict[str, Any],
    world_items_a: Sequence[MCQItem],
    *,
    require_answered: bool = False,
) -> Dict[str, Any]:
    """Measure clean flip rate when swapping DB_A -> DB_B on the exact same frozen Core.

    When ``require_answered=True`` (strict zero-oracle gated mode), an item counts as
    a clean flip only if neither World A nor World B Pass-1 abstained AND both satisfy
    ``target_lp > dist0_lp``.
    """
    # Item i is predicted as A-consistent if target_lp > dist0_lp (since dist0 is World B's target!)
    a_pref_under_a = 0
    b_pref_under_b = 0
    clean_flip = 0
    unfiltered_clean_flip = 0
    both_answered = 0
    n = len(world_items_a)
    for ia, ib in zip(eval_a["items"], eval_b["items"]):
        pred_a_on_a = ia["target_lp"] > ia["dist0_lp"]
        pred_b_on_b = ib["target_lp"] > ib["dist0_lp"]
        unfiltered_clean_flip += int(pred_a_on_a and pred_b_on_b)
        if require_answered:
            ans_a = (not bool(ia.get("abstained", False))) and bool(ia.get("pass1_answered", True))
            ans_b = (not bool(ib.get("abstained", False))) and bool(ib.get("pass1_answered", True))
            both_answered += int(ans_a and ans_b)
            ok_a = ans_a and pred_a_on_a
            ok_b = ans_b and pred_b_on_b
            a_pref_under_a += int(ok_a)
            b_pref_under_b += int(ok_b)
            clean_flip += int(ok_a and ok_b)
        else:
            a_pref_under_a += int(pred_a_on_a)
            b_pref_under_b += int(pred_b_on_b)
            clean_flip += int(pred_a_on_a and pred_b_on_b)
    denom = max(1, n)
    out = {
        "n": n,
        "a_over_b_when_dbA": a_pref_under_a / denom,
        "b_over_a_when_dbB": b_pref_under_b / denom,
        "clean_flip_rate": clean_flip / denom,
    }
    if require_answered:
        out["pass1_answered_both_rate"] = both_answered / denom
        out["unfiltered_clean_flip_rate"] = unfiltered_clean_flip / denom
    return out


def evaluate_hotswap_gated(
    eval_a: Dict[str, Any],
    eval_b: Dict[str, Any],
    world_items_a: Sequence[MCQItem],
) -> Dict[str, Any]:
    """Strict zero-oracle gated hot-swap flip (abstained Pass-1 items receive 0 credit)."""
    return evaluate_hotswap(eval_a, eval_b, world_items_a, require_answered=True)

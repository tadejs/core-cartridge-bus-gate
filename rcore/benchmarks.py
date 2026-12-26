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
    """Build disjoint World A and World B over the exact same 12 nonce entities."""
    worlds: Dict[str, Dict[str, Any]] = {}
    for world_name, leagues, banners, other_leagues, other_banners in [
        ("A", _LEAGUE_A, _BANNER_A, _LEAGUE_B, _BANNER_B),
        ("B", _LEAGUE_B, _BANNER_B, _LEAGUE_A, _BANNER_A),
    ]:
        facts: List[AtomicFact] = []
        atomic_eval: List[MCQItem] = []
        comp_eval: List[MCQItem] = []

        for idx, ent in enumerate(_SYNTH_ENTITIES):
            lg = leagues[idx % len(leagues)]
            bn = banners[(idx + 1) % len(banners)]
            other_lg = other_leagues[idx % len(other_leagues)]
            other_bn = other_banners[(idx + 1) % len(other_banners)]

            lg_dist = tuple(x for x in leagues if x != lg) + (other_lg,)
            bn_dist = tuple(x for x in banners if x != bn) + (other_bn,)

            facts.append(AtomicFact(
                entity=ent, relation="league", value=lg, world=world_name,
                paraphrases=_make_league_paraphrases(ent, lg),
                eval_prompt=wrap_qa(f"Which league is {ent} in?"),
                distractors=lg_dist,
            ))
            facts.append(AtomicFact(
                entity=ent, relation="banner", value=bn, world=world_name,
                paraphrases=_make_banner_paraphrases(ent, bn),
                eval_prompt=wrap_qa(f"What is the banner color of {ent}?"),
                distractors=bn_dist,
            ))

            # Unseen atomic recall queries
            atomic_eval.append(MCQItem(
                item_id=f"W{world_name}_atom_lg_{idx}",
                regime=f"W{world_name}_atomic",
                subtype="league",
                prompt=wrap_qa(f"Which league is {ent} in?"),
                target=lg,
                distractors=(other_lg,) + tuple(x for x in leagues if x != lg),
                entities=(ent, lg, other_lg),
                metadata={"other_world_target": other_lg},
            ))
            atomic_eval.append(MCQItem(
                item_id=f"W{world_name}_atom_bn_{idx}",
                regime=f"W{world_name}_atomic",
                subtype="banner",
                prompt=wrap_qa(f"What is the banner color of {ent}?"),
                target=bn,
                distractors=(other_bn,) + tuple(x for x in banners if x != bn),
                entities=(ent, bn, other_bn),
                metadata={"other_world_target": other_bn},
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
            "comp_eval": comp_eval,
        }
    return worlds


def build_ood_synth() -> Dict[str, Any]:
    """Build strictly disjoint OOD_SYNTH pool (12 unseen nonces -> 24 atomic + 24 comp items)."""
    atomic_eval: List[MCQItem] = []
    comp_eval: List[MCQItem] = []
    all_leagues = _LEAGUE_A + _LEAGUE_B
    all_banners = _BANNER_A + _BANNER_B
    for idx, ent in enumerate(_OOD_SYNTH_ENTITIES):
        lg_guess = _LEAGUE_A[idx % len(_LEAGUE_A)]
        bn_guess = _BANNER_A[(idx + 1) % len(_BANNER_A)]
        atomic_eval.append(MCQItem(
            item_id=f"OOD_atom_lg_{idx}",
            regime="OOD_SYNTH_atomic",
            subtype="league",
            prompt=wrap_qa(f"Which league is {ent} in?"),
            target=lg_guess,
            distractors=tuple(x for x in all_leagues if x != lg_guess),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True},
        ))
        atomic_eval.append(MCQItem(
            item_id=f"OOD_atom_bn_{idx}",
            regime="OOD_SYNTH_atomic",
            subtype="banner",
            prompt=wrap_qa(f"What is the banner color of {ent}?"),
            target=bn_guess,
            distractors=tuple(x for x in all_banners if x != bn_guess),
            entities=(ent,),
            metadata={"ood": True, "unanswerable": True},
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
        "comp_eval": comp_eval,
    }


def build_cal_null() -> Dict[str, Any]:
    """Build strictly disjoint CAL_NULL pool (template-matched negative KL anchors + F_nonce_cal)."""
    template_anchors: List[str] = []
    f_nonce_cal: List[MCQItem] = []
    for idx, ent in enumerate(_CAL_NULL_ENTITIES):
        template_anchors.extend([
            f"The league of {ent} is",
            f"The banner color of {ent} is",
            wrap_qa(f"Which league is {ent} in?"),
            wrap_qa(f"What is the banner color of {ent}?"),
        ])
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
        "f_nonce_cal": f_nonce_cal,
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
    """Return facts, atomic_eval, and comp_eval for a subset of entities in W_synth[world]."""
    w = bench["W_synth"][world]
    idx_set = set(int(i) for i in entity_indices)
    ent_in = {_SYNTH_ENTITIES[i] for i in idx_set}
    facts = [f for f in w["facts"] if f.entity in ent_in]
    atomic_eval = [it for it in w["atomic_eval"] if it.entities and it.entities[0] in ent_in]
    comp_eval = [it for it in w["comp_eval"] if it.entities and it.entities[0] in ent_in]
    other_atomic = [it for it in w["atomic_eval"] if not (it.entities and it.entities[0] in ent_in)]
    other_comp = [it for it in w["comp_eval"] if not (it.entities and it.entities[0] in ent_in)]
    return {
        "world": world,
        "entity_indices": sorted(idx_set),
        "entities": [_SYNTH_ENTITIES[i] for i in sorted(idx_set)],
        "facts": facts,
        "train_sentences": [p for f in facts for p in f.paraphrases],
        "atomic_eval": atomic_eval,
        "comp_eval": comp_eval,
        "other_atomic_eval": other_atomic,
        "other_comp_eval": other_comp,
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
    }


def audit_zero_overlap(bench: Dict[str, Any]) -> Dict[str, Any]:
    """Verify strict entity, content-token, and 3-char prefix disjointness across splits."""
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
    logits = model(input_ids=in_dev, attention_mask=attn_mask.to(dev)).logits[:, :-1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lps = log_probs.gather(-1, in_dev[:, 1:].unsqueeze(-1)).squeeze(-1).cpu()
    for i, (plen, clen) in enumerate(meta):
        total = float(tok_lps[i, plen - 1 : plen - 1 + clen].sum().item())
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
    for st in range(0, len(entries_sorted), batch_size):
        batch = entries_sorted[st : st + batch_size]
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
        logits = model(input_ids=in_dev, attention_mask=attn_mask.to(dev)).logits[:, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lps = log_probs.gather(-1, in_dev[:, 1:].unsqueeze(-1)).squeeze(-1).cpu()
        for bi, (i_idx, c_idx, _, plen, clen) in enumerate(valid):
            total = float(tok_lps[bi, plen - 1 : plen - 1 + clen].sum().item())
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
    for st in range(0, len(seqs), batch_size):
        batch = seqs[st : st + batch_size]
        max_len = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for bi, s in enumerate(batch):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[bi, : len(s)] = 1
            labels[bi, skip_first_tokens : len(s)] = torch.tensor(s[skip_first_tokens:], dtype=torch.long)
        logits = model(input_ids=input_ids.to(dev), attention_mask=attn_mask.to(dev)).logits[:, :-1, :].float()
        targets = labels[:, 1:].to(dev)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum")
        total_nll += float(nll.item())
        total_toks += int((targets != -100).sum().item())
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


def evaluate_hotswap(eval_a: Dict[str, Any], eval_b: Dict[str, Any], world_items_a: Sequence[MCQItem]) -> Dict[str, Any]:
    """Measure clean flip rate when swapping DB_A -> DB_B on the exact same frozen Core."""
    # Item i is predicted as A-consistent if target_lp > dist0_lp (since dist0 is World B's target!)
    a_pref_under_a = 0
    b_pref_under_b = 0
    clean_flip = 0
    n = len(world_items_a)
    for ia, ib in zip(eval_a["items"], eval_b["items"]):
        pred_a_on_a = ia["target_lp"] > ia["dist0_lp"]
        pred_b_on_b = ib["target_lp"] > ib["dist0_lp"]
        a_pref_under_a += int(pred_a_on_a)
        b_pref_under_b += int(pred_b_on_b)
        clean_flip += int(pred_a_on_a and pred_b_on_b)
    return {
        "n": n,
        "a_over_b_when_dbA": a_pref_under_a / max(1, n),
        "b_over_a_when_dbB": b_pref_under_b / max(1, n),
        "clean_flip_rate": clean_flip / max(1, n),
    }

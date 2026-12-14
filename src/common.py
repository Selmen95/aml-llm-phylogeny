"""Shared configuration and helpers for the LLM-phylogeny project.

Every script imports from here so that seeds, paths and the ground-truth
genealogy of the generators are defined in exactly one place.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

SEED = 0
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"
for _p in (PROC, RES, FIG):
    _p.mkdir(parents=True, exist_ok=True)

# --- Data design -----------------------------------------------------------
PREFIX_WORDS = 30      # MAGE "continuation" texts start with the first 30 words of the human text
MIN_WORDS_RAW = 50     # raw texts shorter than this are dropped (so >= 20 words remain after stripping)
MIN_WORDS = 20         # minimum number of words kept after prefix removal
MAX_WORDS = 100        # every text is truncated to 100 words *after* the prefix is removed
SHORT_WORDS = 20       # "length-controlled" variant: every text is cut to exactly 20 words
N_PER_CELL = 60        # texts per (generator, domain) cell
N_HUMAN_PER_DOMAIN = 150

# --- Ground truth about the generators (public model cards / papers) --------
# name -> (family, architecture, tuning, params in billions or None if undisclosed)
GENERATORS = {
    "llama-7B":      ("LLaMA",   "decoder", "base",        7.0),
    "llama-13B":     ("LLaMA",   "decoder", "base",       13.0),
    "llama-30B":     ("LLaMA",   "decoder", "base",       32.5),
    "llama-65B":     ("LLaMA",   "decoder", "base",       65.2),
    "opt-125m":      ("OPT",     "decoder", "base",        0.125),
    "opt-350m":      ("OPT",     "decoder", "base",        0.35),
    "opt-1.3b":      ("OPT",     "decoder", "base",        1.3),
    "opt-2.7b":      ("OPT",     "decoder", "base",        2.7),
    "opt-6.7b":      ("OPT",     "decoder", "base",        6.7),
    "opt-13b":       ("OPT",     "decoder", "base",       13.0),
    "opt-30b":       ("OPT",     "decoder", "base",       30.0),
    "opt-iml-max-1.3b": ("OPT-IML", "decoder", "instruct",  1.3),
    "opt-iml-30b":   ("OPT-IML", "decoder", "instruct",  30.0),
    "flan-t5-small": ("T5",      "enc-dec", "instruct",    0.077),
    "flan-t5-base":  ("T5",      "enc-dec", "instruct",    0.25),
    "flan-t5-large": ("T5",      "enc-dec", "instruct",    0.78),
    "flan-t5-xl":    ("T5",      "enc-dec", "instruct",    3.0),
    "flan-t5-xxl":   ("T5",      "enc-dec", "instruct",   11.0),
    "t0-3b":         ("T5",      "enc-dec", "instruct",    3.0),
    "t0-11b":        ("T5",      "enc-dec", "instruct",   11.0),
    "bloom-7b":      ("BLOOM",   "decoder", "base",        7.1),
    "glm-130b":      ("GLM",     "decoder", "base",      130.0),
    "gpt-j-6b":      ("GPT-J/NeoX", "decoder", "base",     6.0),
    "gpt-neox-20b":  ("GPT-J/NeoX", "decoder", "base",    20.0),
    "text-davinci-002": ("GPT-3.x", "decoder", "instruct", 175.0),
    "text-davinci-003": ("GPT-3.x", "decoder", "instruct", 175.0),
    "gpt-3.5-turbo": ("GPT-3.x", "decoder", "instruct", None),
}
HUMAN = "human"
GEN_NAMES = list(GENERATORS)
FAMILY = {k: v[0] for k, v in GENERATORS.items()}
FAMILY[HUMAN] = "Human"
TUNING = {k: v[2] for k, v in GENERATORS.items()}
ARCH = {k: v[1] for k, v in GENERATORS.items()}
PARAMS = {k: v[3] for k, v in GENERATORS.items()}

# Lineage = which pre-trained weights the model descends from (OPT-IML is fine-tuned OPT, FLAN-T5 and T0 are
# fine-tuned T5, GPT-J/NeoX share the EleutherAI recipe and the Pile, davinci-00x/turbo are the OpenAI GPT-3 line).
LINEAGE = {k: {"OPT-IML": "OPT"}.get(v[0], v[0]) for k, v in GENERATORS.items()}
LINEAGE[HUMAN] = "Human"
SUBFAMILY = dict(LINEAGE)
SUBFAMILY.update({k: "OPT-IML" for k in GENERATORS if k.startswith("opt-iml")})
SUBFAMILY.update({k: "FLAN-T5" for k in GENERATORS if k.startswith("flan")})
SUBFAMILY.update({k: "T0" for k in GENERATORS if k.startswith("t0")})
ARCH[HUMAN] = "human"
TUNING[HUMAN] = "human"
LINEAGE_ORDER = ["Human", "LLaMA", "OPT", "T5", "BLOOM", "GLM", "GPT-J/NeoX", "GPT-3.x"]
LINEAGE_COLORS = {"Human": "#222222", "LLaMA": "#1f77b4", "OPT": "#ff7f0e", "T5": "#2ca02c", "BLOOM": "#9467bd",
                  "GLM": "#8c564b", "GPT-J/NeoX": "#e377c2", "GPT-3.x": "#d62728"}
ORDER = GEN_NAMES + [HUMAN]


def truth_distance(a: str, b: str) -> int:
    """Path-depth distance in the reference genealogy (0 = same model ... 5 = human vs machine)."""
    if a == b:
        return 0
    if HUMAN in (a, b):
        return 5
    if SUBFAMILY[a] == SUBFAMILY[b]:
        return 1
    if LINEAGE[a] == LINEAGE[b]:
        return 2
    if ARCH[a] == ARCH[b]:
        return 3
    return 4


_RAW_NAME = {
    "7B": "llama-7B", "13B": "llama-13B", "30B": "llama-30B", "65B": "llama-65B",
    "GLM130B": "glm-130b", "bloom_7b": "bloom-7b",
    "flan_t5_small": "flan-t5-small", "flan_t5_base": "flan-t5-base",
    "flan_t5_large": "flan-t5-large", "flan_t5_xl": "flan-t5-xl", "flan_t5_xxl": "flan-t5-xxl",
    "gpt-3.5-trubo": "gpt-3.5-turbo", "gpt_j": "gpt-j-6b", "gpt_neox": "gpt-neox-20b",
    "opt_125m": "opt-125m", "opt_350m": "opt-350m", "opt_1.3b": "opt-1.3b",
    "opt_2.7b": "opt-2.7b", "opt_6.7b": "opt-6.7b", "opt_13b": "opt-13b", "opt_30b": "opt-30b",
    "opt_iml_30b": "opt-iml-30b", "opt_iml_max_1.3b": "opt-iml-max-1.3b",
    "t0_3b": "t0-3b", "t0_11b": "t0-11b",
    "text-davinci-002": "text-davinci-002", "text-davinci-003": "text-davinci-003",
}
_SRC_RE = re.compile(r"^(?P<domain>.+?)_(?:human|machine_(?P<mode>continuation|specified|topical)_(?P<model>.+))$")


def parse_src(src: str):
    """'xsum_machine_continuation_opt_125m' -> ('xsum', 'continuation', 'opt-125m')."""
    m = _SRC_RE.match(src)
    if m is None:
        raise ValueError(src)
    if src.endswith("_human"):
        return m.group("domain") if m.group("domain") else src[:-6], "human", HUMAN
    return m.group("domain"), m.group("mode"), _RAW_NAME[m.group("model")]


def clean_words(text: str, strip_prefix: bool) -> str:
    w = str(text).split()
    if strip_prefix:
        w = w[PREFIX_WORDS:]
    return " ".join(w[:MAX_WORDS])


def save_json(obj, name: str):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RES / name).write_text(json.dumps(obj, indent=2, default=conv, ensure_ascii=False), encoding="utf-8")


def load_json(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def rng(offset: int = 0):
    return np.random.default_rng(SEED + offset)

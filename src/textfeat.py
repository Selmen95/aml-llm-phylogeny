"""Hand-crafted stylometric features + loading/centring of all representation blocks."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common import HUMAN, PROC, SHORT_WORDS

FUNCTION_WORDS = """a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once
only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves
then there these they this those through to too under until up very was we were what when where which while who whom why
will with would you your yours yourself however also therefore thus moreover although though overall additionally
indeed perhaps really actually maybe like well yes okay""".split()
PUNCT = list(".,;:!?'\"()-")
_word_re = re.compile(r"[A-Za-z']+")
_sent_re = re.compile(r"[.!?]+")


def style_features(texts) -> tuple[np.ndarray, list[str]]:
    fw_index = {w: i for i, w in enumerate(FUNCTION_WORDS)}
    rows = []
    for t in texts:
        words = _word_re.findall(t)
        lw = [w.lower() for w in words]
        n = max(len(lw), 1)
        fw = np.zeros(len(FUNCTION_WORDS))
        for w in lw:
            j = fw_index.get(w)
            if j is not None:
                fw[j] += 1
        fw /= n
        nchar = max(len(t), 1)
        pu = np.array([t.count(p) / nchar for p in PUNCT])
        sents = [s for s in _sent_re.split(t) if s.strip()]
        extra = np.array([
            np.mean([len(w) for w in words]) if words else 0.,          # mean word length
            len(set(lw)) / n,                                             # type-token ratio
            n / max(len(sents), 1),                                       # words per sentence
            sum(c.isupper() for c in t) / nchar,                         # capitalisation
            sum(c.isdigit() for c in t) / nchar,                         # digits
            sum(1 for w in words if w[:1].isupper()) / n,                 # capitalised words
        ])
        rows.append(np.concatenate([fw, pu, extra]))
    names = [f"fw:{w}" for w in FUNCTION_WORDS] + [f"punct:{p}" for p in PUNCT] + \
            ["mean_word_len", "type_token_ratio", "words_per_sentence", "upper_ratio", "digit_ratio", "capitalised_words"]
    return np.asarray(rows, dtype=np.float32), names


def _zscore(X, ref):
    mu, sd = ref.mean(0), ref.std(0)
    sd[sd < 1e-8] = 1.
    return (X - mu) / sd


def load_blocks(kind: str = "corpus", short: bool = False):
    """Return dict block -> raw matrix (n x d) for corpus or ood, full or 20-word variant."""
    suf = "_s20" if short else ""
    df = pd.read_parquet(PROC / f"{kind}.parquet")
    texts = df["text_clean"] if not short else df["text_clean"].map(lambda t: " ".join(t.split()[:SHORT_WORDS]))
    cache = PROC / f"{kind}_style{suf}.npy"
    if cache.exists():
        style = np.load(cache)
    else:
        style, _ = style_features(texts)
        np.save(cache, style)
    return df, {"semantic": np.load(PROC / f"{kind}_emb{suf}.npy"),
                "lm": np.load(PROC / f"{kind}_lm{suf}.npy"),
                "style": style}


def standardise_blocks(blocks: dict, ref_blocks: dict | None = None):
    """z-score every block (statistics from ref) and scale so that each block has equal total variance."""
    ref_blocks = ref_blocks or blocks
    out = {}
    for k, X in blocks.items():
        Z = _zscore(X.astype(np.float64), ref_blocks[k].astype(np.float64))
        out[k] = Z / np.sqrt(Z.shape[1])
    out["combined"] = np.hstack([out["semantic"], out["lm"], out["style"]])
    return out


def human_centre(X: np.ndarray, domains: np.ndarray, is_human: np.ndarray, ref=None):
    """Subtract, domain by domain, the mean of the HUMAN texts of that domain.

    This removes topic/domain effects and turns every text into a 'deviation from human writing'.
    `ref` optionally gives (X_ref, domains_ref, is_human_ref) used to estimate the human means.
    """
    Xr, dr, hr = ref if ref is not None else (X, domains, is_human)
    Y = X.copy()
    for d in np.unique(domains):
        mu = Xr[(dr == d) & hr].mean(0)
        Y[domains == d] -= mu
    return Y


def source_profiles(Y: np.ndarray, sources: np.ndarray, domains: np.ndarray, order: list[str]):
    """Mean over domains of the per-(source, domain) mean: robust to unequal domain coverage."""
    P = []
    for s in order:
        m = sources == s
        cell_means = [Y[m & (domains == d)].mean(0) for d in np.unique(domains[m])]
        P.append(np.mean(cell_means, axis=0))
    return np.asarray(P)


def main_subset(df: pd.DataFrame) -> np.ndarray:
    return df["mode"].isin(["continuation", "human"]).to_numpy()

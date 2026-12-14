"""Step 1 - build the analysis corpus from the public MAGE test split.

Design decisions (all justified in the report):
* only `continuation` texts for the analyses (same prompting mode for every model); `specified`/`topical` texts of
  the three GPT-3.x models are also stored in corpus.parquet but are NOT used by any reported analysis;
* the first 30 words of every continuation text are the *prompt* copied from the human text,
  so they are removed for ALL texts (human included) - otherwise they would leak topic/identity;
* texts are truncated to 100 words to neutralise the huge length differences between sources;
* a balanced sample (<= 60 texts per generator x domain cell) with a fixed seed.
"""
import numpy as np
import pandas as pd

from common import (HUMAN, MAX_WORDS, MIN_WORDS, MIN_WORDS_RAW, N_HUMAN_PER_DOMAIN, N_PER_CELL, PREFIX_WORDS,
                    PROC, RAW, SEED, clean_words, parse_src, save_json)

raw = pd.read_csv(RAW / "test.csv")
raw[["domain", "mode", "model"]] = raw["src"].apply(lambda s: pd.Series(parse_src(s)))
raw["n_words_raw"] = raw["text"].str.split().str.len()

# ---- sanity check of the 30-word prefix hypothesis --------------------------------------------
KEY = 20
humans = raw[raw["mode"] == "human"]
by_prefix = {}
for t, d in zip(humans["text"], humans["domain"]):
    w = t.split()
    if len(w) > 60:
        by_prefix[(d, tuple(w[:KEY]))] = w
common = []
cont = raw[(raw["mode"] == "continuation") & (raw["domain"] != "sci_gen")].sample(3000, random_state=SEED)
for t, d in zip(cont["text"], cont["domain"]):
    w = t.split()
    h = by_prefix.get((d, tuple(w[:KEY])))
    if h is None:
        continue
    k = 0
    while k < min(len(w), len(h)) and w[k] == h[k]:
        k += 1
    common.append(k)
prefix_check = {"n_matched_pairs": len(common), "median_common_prefix_words": float(np.median(common)),
                "q10": float(np.quantile(common, .1)), "q90": float(np.quantile(common, .9))}
print("prefix check:", prefix_check)

# ---- sampling ----------------------------------------------------------------------------------
raw = raw[raw["n_words_raw"] >= MIN_WORDS_RAW]
gpt3 = ["text-davinci-002", "text-davinci-003", "gpt-3.5-turbo"]
keep = raw[((raw["mode"] == "continuation") | (raw["mode"] == "human")) |
           (raw["mode"].isin(["specified", "topical"]) & raw["model"].isin(gpt3))].copy()
keep["strip"] = keep["mode"].isin(["continuation", "human"])
parts = []
for (model, mode, domain), g in keep.groupby(["model", "mode", "domain"]):
    n = N_HUMAN_PER_DOMAIN if mode == "human" else N_PER_CELL
    parts.append(g.sample(min(n, len(g)), random_state=SEED))
df = pd.concat(parts, ignore_index=True)
df["text_clean"] = [clean_words(t, s) for t, s in zip(df["text"], df["strip"])]
df["n_words"] = df["text_clean"].str.split().str.len()
df = df[df["n_words"] >= MIN_WORDS].reset_index(drop=True)
df = df.rename(columns={"model": "source"})
df["uid"] = np.arange(len(df))
df[["uid", "source", "mode", "domain", "text_clean", "n_words", "n_words_raw"]].to_parquet(PROC / "corpus.parquet")

# ---- out-of-distribution GPT-4 sets (used for placement and robustness) -----------------------
ood = []
for f, kind in [("test_ood_set_gpt.csv", "orig"), ("test_ood_set_gpt_para.csv", "para")]:
    d = pd.read_csv(RAW / f)
    d["kind"] = kind
    ood.append(d)
ood = pd.concat(ood, ignore_index=True)
ood["text_clean"] = [clean_words(t, False) for t in ood["text"]]
ood["n_words"] = ood["text_clean"].str.split().str.len()
ood = ood[ood["n_words"] >= MIN_WORDS].reset_index(drop=True)
ood["uid"] = np.arange(len(ood))
ood[["uid", "src", "label", "kind", "text_clean", "n_words"]].to_parquet(PROC / "ood.parquet")

summary = {
    "prefix_check": prefix_check,
    "n_texts": int(len(df)),
    "n_sources_continuation": int(df[df["mode"] == "continuation"]["source"].nunique()),
    "n_domains": int(df["domain"].nunique()),
    "domains": sorted(df["domain"].unique()),
    "texts_per_source_continuation": df[df["mode"] == "continuation"].groupby("source").size().describe().to_dict(),
    "mean_words_by_source": df[df["mode"].isin(["continuation", "human"])].groupby("source")["n_words"].mean().round(1).to_dict(),
    "n_ood": int(len(ood)),
    "ood_counts": ood.groupby("src").size().to_dict(),
}
save_json(summary, "01_data_summary.json")
print(df.groupby("mode").size())
print(summary["texts_per_source_continuation"])
print(df[df["mode"].isin(["continuation", "human"])].groupby("source")["n_words"].mean().round(1).sort_values().to_string())

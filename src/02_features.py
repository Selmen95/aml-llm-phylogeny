"""Step 2 - text representations (computed once, cached in data/processed).

1. `emb`      : sentence embeddings (all-MiniLM-L6-v2, 384-d) of the cleaned text (<= 100 words)
2. `emb_s20`  : same model on the first 20 words only (length-controlled variant)
3. `lm`       : "perplexity profile" from a small causal LM (distilgpt2): mean log-prob, std, mean entropy,
                mean log-rank of the observed token, top-1 and top-10 hit rate, max surprise.

Run:  python src/02_features.py [--limit N]   (CPU only; ~15-25 min for the full corpus)
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import PROC, SEED, SHORT_WORDS

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()
torch.manual_seed(SEED)
torch.set_num_threads(max(1, torch.get_num_threads()))

corpus = pd.read_parquet(PROC / "corpus.parquet")
ood = pd.read_parquet(PROC / "ood.parquet")
if args.limit:
    corpus, ood = corpus.head(args.limit), ood.head(args.limit)


def short(t: str) -> str:
    return " ".join(t.split()[:SHORT_WORDS])


def embed(model, texts, bs=128):
    return model.encode(list(texts), batch_size=bs, show_progress_bar=False, normalize_embeddings=True,
                        convert_to_numpy=True).astype(np.float32)


@torch.no_grad()
def lm_profile(tok, lm, texts, bs=16, max_len=160):
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 8), dtype=np.float32)
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        logits = lm(**enc).logits[:, :-1]
        tgt = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:].bool()
        lse = torch.logsumexp(logits, dim=-1)
        tlogit = logits.gather(-1, tgt[..., None])[..., 0]
        logp = tlogit - lse
        ent = lse - (torch.softmax(logits, dim=-1) * logits).sum(-1)
        rank = (logits > tlogit[..., None]).sum(-1).float()
        for r, j in enumerate(idx):
            m = mask[r]
            lp, en, rk = logp[r][m], ent[r][m], rank[r][m]
            out[j] = [lp.mean(), lp.std() if len(lp) > 1 else 0., en.mean(), (lp + en).mean(),
                      torch.log1p(rk).mean(), (rk == 0).float().mean(), (rk < 10).float().mean(), (-lp).max()]
    return out


t0 = time.time()
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
st.max_seq_length = 160
for name, df in [("corpus", corpus), ("ood", ood)]:
    np.save(PROC / f"{name}_emb.npy", embed(st, df["text_clean"]))
    np.save(PROC / f"{name}_emb_s20.npy", embed(st, df["text_clean"].map(short)))
    print(name, "sentence embeddings done", round(time.time() - t0), "s", flush=True)

tok = AutoTokenizer.from_pretrained("distilgpt2")
tok.pad_token = tok.eos_token
tok.padding_side = "right"
lm = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
for name, df in [("corpus", corpus), ("ood", ood)]:
    np.save(PROC / f"{name}_lm.npy", lm_profile(tok, lm, df["text_clean"]))
    np.save(PROC / f"{name}_lm_s20.npy", lm_profile(tok, lm, df["text_clean"].map(short)))
    print(name, "LM profile done", round(time.time() - t0), "s", flush=True)
(PROC / "FEATURES_DONE").write_text("ok")

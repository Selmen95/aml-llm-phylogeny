# A family tree of language models from their texts alone

Individual project — *Advanced Machine Learning*, MSc DSBA, CentraleSupélec (2026–2027).
Report: [`report/AML_report_LLM_phylogeny.pdf`](report/AML_report_LLM_phylogeny.pdf).

**Research question.** Using only texts written by 27 LLMs (and by humans), and without ever giving the model names to
the algorithm, can the unsupervised methods of the course (hierarchical clustering, Gaussian mixtures with
BIC/AIC/ICL/silhouette, NMF, PCA/t-SNE/UMAP) recover the known family tree of the generators? What carries the
"family resemblance", how stable is it, and where does it break (perturbations, unseen GPT-4, robust regression of
detectability on model size)?

**Short answer.** Partially. Human-centred per-model profiles built from sentence embeddings (ρ = 0.45), stylometry
(ρ = 0.34) recover a significant part of the genealogy, robust to bootstrap, length control and a selection-corrected
permutation test (0.58 and 0.41 on the 27 models without the human leaf). NMF "dialects" reach ρ = 0.49, with a rank
chosen by hand that the selection correction does not cover. The pipeline planned in advance, which also used perplexity features, failed
(ρ = 0.13); the report documents this and the other failures.

## Data provenance

* **MAGE** (Li et al., ACL 2024), Hugging Face dataset [`yaful/MAGE`](https://huggingface.co/datasets/yaful/MAGE),
  licence Apache-2.0. Files used: `test.csv` (~72 MB, 56,819 texts, 10 domains, 27 LLMs + human),
  `test_ood_set_gpt.csv` (~2 MB, GPT-4 vs human) and `test_ood_set_gpt_para.csv` (~4 MB, paraphrased).
  They are downloaded automatically into `data/raw/` (not versioned).
* No text was generated for this project and no API was used. MAGE already provides 27 generators; GPT-4 texts come
  from MAGE's out-of-distribution sets.
* Representation models (downloaded on first run from Hugging Face):
  `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and `distilgpt2` (~350 MB).
* **Important preprocessing**: MAGE "continuation" texts start with the first 30 words of a human text, identical
  across models. `src/01_prepare_data.py` checks this and removes the first 30 words of every text.

## Setup and run (Windows / Linux / macOS, CPU only)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` downloads the data if needed, runs every step and rebuilds the PDF. Total time is about 3 h on a
4-core laptop; most of it is step 02 (language-model features, ~2.5 h). Seeds are fixed in `src/common.py`
(`SEED = 0`). To print the public link of this repository in the report:

```bash
python report/build_report.py --code-url https://github.com/<user>/aml-llm-phylogeny
```

## Pipeline

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `src/01_prepare_data.py` | prefix check, cleaning, balanced sampling | `data/processed/corpus.parquet`, `results/01_data_summary.json` |
| 2 | `src/02_features.py` | sentence embeddings, LM profile (distilgpt2) | `data/processed/*.npy` |
| 3 | `src/03_phylogeny.py` | profiles, trees (4 linkages × 4 representations × 2 lengths), permutation and selection-corrected tests, bootstrap clade support, GPT-4 placement | `fig_tree_*.png`, `results/03_phylogeny.json` |
| 3b | `src/03b_no_human.py` | same score on the 27 models only (human leaf removed), from the saved pair distances; a few seconds | `results/03b_no_human.json` |
| 4 | `src/04_mixtures.py` | synthetic benchmark of BIC/AIC/ICL/silhouette (Gaussian vs Student-t), GMM on real texts | `fig_k_selection_synthetic.png`, `fig_gmm_real.png` |
| 5 | `src/05_nmf.py` | text-level NMF (control) and source × word NMF "dialects", consensus rank selection | `fig_nmf_*.png` |
| 6 | `src/06_projections.py` | PCA / t-SNE / UMAP, trustworthiness, 2-D kNN | `fig_projections.png`, `fig_source_map.png` |
| 7 | `src/07_supervised.py` | supervised upper bound (CV, leave-one-domain-out), confusion tree | `fig_confusion.png` |
| 8 | `src/08_robustness.py` | perturbations, robust regressions (OLS / Huber / Theil-Sen / RANSAC), OOD GPT-4 | `fig_perturbations.png`, `fig_size_regression.png` |
| — | `report/build_report.py` | fills every number of the report from `results/*.json`, compiles with Typst | `report/AML_report_LLM_phylogeny.pdf` |

Shared code: `src/common.py` (constants, ground-truth genealogy) and `src/textfeat.py` (stylometric features,
human-centring, profiles).

## Declaration of AI use

An AI assistant (Claude, Anthropic) was used for research (methods and code), analysis of the results and writing
of the report, as declared at the top of the report.

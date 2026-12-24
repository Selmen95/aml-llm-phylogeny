# Family resemblance in language model outputs

Individual project — *Advanced Machine Learning*, MSc DSBA, CentraleSupélec (2026–2027).

[Report (PDF)](AML_Report.pdf) · [Notebook](AML_LLM_Phylogeny.ipynb)

**Research question.** Given texts grouped by known source (27 LLMs and humans), how closely do unsupervised profiles
(hierarchical clustering, Gaussian mixtures with BIC/AIC/ICL/silhouette, NMF, PCA/t-SNE/UMAP) resemble a family
taxonomy withheld from clustering? Which representations carry the resemblance, how stable is it, and where does it
break (perturbations, unseen GPT-4, robust regression of detectability on model size)?

**Short answer.** Partial agreement. UPGMA trees of human-centred source profiles correlate with the taxonomy for
sentence embeddings (ρ = 0.45) and stylometry (ρ = 0.34). Both pass a permutation test corrected for the 32
configurations tried, and reach 0.58 and 0.41 on the 27 models without the human leaf. NMF "dialects" reach ρ = 0.49,
outside that correction. The main configuration, which also includes perplexity features, agrees only weakly
(ρ = 0.13, not significant). These scores describe resemblance between source averages. They do not establish descent,
its direction, or an effect of training data.

**Historical estimates.** The character scores predate fold-local TF-IDF. Their bias remains unknown.
The notebook can regenerate the revised analysis separately. The images in `figures/` are evidence from the archived
run. Some carry old labels: "true lineage" means the family label, "planned in advance" is undocumented, and "domain
removed" means that a domain baseline was subtracted.

## Data provenance

* **MAGE** (Li et al., ACL 2024), Hugging Face dataset [`yaful/MAGE`](https://huggingface.co/datasets/yaful/MAGE),
  dataset card lists Apache-2.0. Files used: `test.csv` (~72 MB, 56,819 texts, 10 domains, 27 LLMs + human),
  `test_ood_set_gpt.csv` (~2 MB, GPT-4 vs human) and `test_ood_set_gpt_para.csv` (~4 MB, paraphrased).
  They are downloaded automatically into `data/raw/` (not versioned).
* No text was generated for this project and no API was used. MAGE already provides 27 generators; GPT-4 texts come
  from MAGE's out-of-distribution sets.
* Representation models (downloaded on first run from Hugging Face):
  `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and `distilgpt2` (~350 MB).
* The first 30 words are removed from continuations and humans in the main split. The matched-prefix
  check supports this convention for a subset. Shared prompts may still induce dependence.

## Run the autonomous notebook

Open `AML_LLM_Phylogeny.ipynb` from this directory. Restart the kernel and run all cells in order.
The default `REBUILD = False` uses only Python's standard library. It reads the archived inputs listed below,
prints the results of every stage as tables and recovers the LM distance contribution. It does not refit models.
The text cells also display archived images, so keep `figures/` next to the notebook. The saved audit ran from this root in a fresh in-process kernel with Python 3.9.6 and
ipykernel 6.31.0. All 22 code cells succeeded on 2026-12-24. To repeat
without saving, run the following from the root with ipykernel installed.

```bash
IPYTHONDIR="$PWD/__pycache__/ipython" python3 -B - <<'AUDIT'
import json
from ipykernel.inprocess.ipkernel import InProcessKernel
kernel = InProcessKernel()
with open("AML_LLM_Phylogeny.ipynb", encoding="utf-8") as notebook:
    for cell in json.load(notebook)["cells"]:
        if cell["cell_type"] == "code":
            kernel.shell.run_cell("".join(cell["source"]), store_history=True).raise_error()
AUDIT
```

A separate check averaged all cross-cluster distances at each merge and correlated
midranks of merge heights and taxonomy distances across 351 machine pairs. Main,
semantic and style correlations (0.129681, 0.584985, 0.411470) agreed with the machine-only
archive within 1e-12 absolute, allowing floating-point roundoff. The notebook recovered
91.28% pooled LM share and 324 majority pairs. Other tables summarise stored estimates.
The checksum list includes all eleven project figures used by the notebook or PDF. Dollar delimiters were counted per cell.
Browser rendering, source licences and redistribution rights were not independently verified.

No refits or downloads were attempted. The raw directory was absent, and the local
environment lacked SciPy, scikit-learn, UMAP and Torch. NumPy 2.0.2 and pandas 2.3.3
differ from the pins. Stage 6 requests compatibility_layout only when explicitly exposed
by UMAP. The fallback uses library defaults and may change the map. Neither path was tested.

For full replication use a fresh environment with Python 3.12. Package pins are inherited, and whether they install
together under this version has not been verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab AML_LLM_Phylogeny.ipynb
```

Set `REBUILD = True`, restart and run all. Seed 0 and stage-specific offsets control sampling and fits.
Allow several CPU hours, mainly for DistilGPT2. Numerical libraries, solver versions and changing
Hub revisions can affect results. Missing CSVs and weights need internet access on first use.
For offline replication prepopulate data/raw and the rebuild/hf model cache and set HF_HUB_OFFLINE=1.
Raw source hashes are unknown. The notebook records downloaded input digests in rebuild/results/input_hashes.json.
Reruns replace derived data, statistics and figures under rebuild/ only. Keep the archive separate.

Stages 1–2 sample and encode texts. Stages 3–3b compare trees with and without the human leaf.
Stages 4–6 examine mixtures, lexical factors and projections. Stage 7 evaluates source attribution.
Stage 8 uses those predictions for robustness analyses. No project modules or report compiler are required.
Official assignment guidelines were unavailable, so full compliance could not be verified.

## Report

The [five-page report](AML_Report.pdf) was typeset in LaTeX. The [original scripts](src/) describe the archived
analysis. The notebook contains the revised code and can read the saved results offline.

## Exploratory sensitivity checks

The last code cell recomputes average linkage from pair CSVs. Equal pooled squared distance per block
raises machine-only agreement from 0.130 to 0.386. The decoder subset uses 2,000 shared permutations
(Python Random, seed 8). These post hoc comparisons fall outside the original correction.
Rebuilds now record PCA variance fractions and real-data EM convergence. Historical values remain unknown.
The student retains credit for the original research and code. Only derived project tables, summaries
and figures accompany the analysis. No raw texts or model weights are distributed or relicensed.

## Offline audit inputs (SHA-256)

```text
3ed8854ca383b68b5a0ae6d3f62a076c2fa04fd97ccca1a7f2db093216c4ab6b  data/processed/mixture_synthetic.csv
7ec51c71058b11be2fbe72f8d4e6224d7574efcfe53851fec36132b9549b145b  data/processed/pair_distances_main.csv
2f5c1dd6db1c4c48a5799f41ac9e9d53b4f6e5013a938d8c5a5cce9b40f1bd2d  data/processed/pair_distances_semantic.csv
349ec8e39457141cff3f99a21557f99ad9aefc5cbadd4030699220e5dbe692b6  data/processed/pair_distances_style.csv
4bf225bab76af003634e69aba79f263fea944195a04b948f8f95f6289d8a5ef6  results/03_phylogeny.json
566d88d1b55d90f0bcfa527157a6608b1d0c9287d4d3861832009b7c7e4d0cea  results/03b_no_human.json
3fea69a9ac80589ba135057cfd006b9b373644a8a45895f83465e6bc391eebc4  results/07_supervised.json
de7047750dff9cff169d4e16b6a54a6a9a0c421baf3a8f706b4bda4558e76aa3  results/01_data_summary.json
b6a29fb90043cdbe9444d2f89e77e27834a6af4834969efc16ad4fdadfaee94e  results/04_mixtures.json
8bc889d5fb9cf2453a6d8c138c5dbf76abc600b79bdade38774b81b8ee476810  results/05_nmf.json
32154163c83a87f44e138176521554f5537da0c3fbcda9dfca72cd638fe6a33f  results/06_projections.json
4007ec3837a16cffb895291d16b3684f0bf8a3b15f8167457992007f26296363  results/08_robustness.json
9f805be9778abbe028c0bce9b83fc741c8d111786760016252db2a97efd49518  figures/fig_confusion.png
d7b4f51a1780b9b2c77be939012ebbd5fac61ef2d801dc5697553370cc2332fd  figures/fig_gmm_real.png
47689a54b5659a55aca8b75b8c9749c4ca14e9b8845f115b7c6cad23f4bf027b  figures/fig_k_selection_synthetic.png
cce581d394699cb6bdedf67ed9899925517ee1e0cda42c5ccda6dbf3226f3f1b  figures/fig_nmf_dialects.png
dab4f1bcc07e40fbca5756d2e2dc3736bc5b7892a7ebe1d2091a437d43512736  figures/fig_perturbations.png
359c768e187ead243f8c40bec916dcf179959fc74903e5acda26b2d5c81ec94b  figures/fig_projections.png
475b40caeb8f4027d7d852ac8d294884000c41dec135b4f984119d5e0123b4bf  figures/fig_size_regression.png
323ea58b5e5ed0bb87d889ee9362688fc2283efcec2e93b6dd740ca356aeaeff  figures/fig_source_map.png
b26de4bed58e96fa4660faa6662de3d0bcd8d8b58e9f86be653350f0999d656f  figures/fig_tree_main.png
bc364064711f8a311d3c04df6aea83ba487b1b48328af26fd02c25cb4bacbfa7  figures/fig_tree_semantic.png
9b1373278584ba72fa9b7740b01f77851bab5d3b1fde8813fcff1365140d0600  figures/fig_tree_style.png
```

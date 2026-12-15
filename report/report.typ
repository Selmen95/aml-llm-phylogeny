
#set document(title: "A family tree of language models from their texts alone", author: "Selmen Friakh")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm), numbering: "1 / 1")
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.3em, below: 0.7em)
#show figure.caption: set text(size: 9pt)
#show raw: set text(size: 9pt)
#show link: set text(fill: rgb("#1a4fa0"))

#block(fill: rgb("#fdecec"), stroke: 1.2pt + rgb("#d00000"), inset: 9pt, radius: 3pt, width: 100%)[
  #set text(fill: rgb("#d00000"), size: 9.5pt)
  *Declaration of AI use.* An AI assistant (Claude, Anthropic) was used extensively for this project. \
  • *Research (maths / code): YES* — the AI proposed the methods and wrote the analysis code, under the student's
  direction (topic, data constraints, report format). \
  • *Analysis of the results: YES* — the AI ran the analyses and drafted the interpretation. \
  • *Writing / rephrasing of the report: YES* — the text was drafted by the AI. \
  The bibliography was suggested by the AI. The student is responsible for checking and validating all content
  before submission.
]

#align(center)[
  #text(size: 17pt, weight: "bold")[A family tree of language models from their texts alone] \
  #v(0.2em)
  #text(size: 11.5pt)[Can unsupervised learning recover the genealogy of 27 LLMs?] \
  #v(0.5em)
  *Selmen Friakh* \
  Advanced Machine Learning, MSc DSBA, CentraleSupélec, 2026–2027, December 2026 \
  #v(0.2em)
  #text(size: 9.5pt)[Code and data pipeline: #link("https://github.com/Selmen95/aml-llm-phylogeny")[#raw("https://github.com/Selmen95/aml-llm-phylogeny")]]
]

#v(0.4em)
#block(inset: (x: 1.2em))[
  #set text(size: 9.8pt)
  *Abstract.* Can the family tree of large language models be read from their outputs alone?
  Using 15,157 public texts from humans and 27 LLMs of 8 lineages (MAGE), I build human-centred per-model profiles
  from sentence embeddings, a language-model "perplexity profile" and stylometry, and reconstruct trees by hierarchical
  clustering, evaluated against the known genealogy with permutation tests, bootstrap support and length controls.
  The main analysis, planned in advance, fails ($rho =$ 0.13): perplexity features capture how machine-like a
  text is, not which family it comes from. Embeddings ($rho =$ 0.45) and stylometry ($rho =$ 0.34)
  recover a significant part of the tree, even after correcting for the choice among 32 configurations, and the
  scores are higher still without the human leaf (0.58 and 0.41). NMF "dialects" reach
  $rho =$ 0.49, but with a rank chosen by hand that this correction does not cover. The recovered kinship is
  mostly about training data and alignment (an OPT/BLOOM/Pile clade; an RLHF clade `davinci-003`/`turbo`), it exists
  only at the population level (mixture models on single texts find topics), and it matches a supervised upper bound.
  I also document what failed, including detection transfer to GPT-4 and a size–detectability law that depends on
  the regression estimator.
]

= Introduction and research question

Large language models (LLMs) are not independent inventions. Most of them are fine-tuned descendants of a handful
of pre-trained "ancestors": OPT-IML descends from OPT, FLAN-T5 and T0 from T5, `text-davinci-003` and
`gpt-3.5-turbo` from GPT-3. Biologists reconstruct the genealogy of species from their DNA alone. This project asks
whether the same can be done for LLMs from the only thing a user ever sees, their text.

*Research question.* _Using only texts produced by 27 LLMs (and by humans), and without ever giving the model names
to the algorithm, can the unsupervised methods of this course (hierarchical clustering, mixture models, NMF,
dimension reduction, model-order selection) recover the known family tree of the generators? Which signals carry
the "family resemblance", how stable is the reconstruction, and where does it break?_

I split it into five sub-questions:
+ *RQ1, phylogeny.* Does a hierarchical clustering of per-model text profiles agree with the true genealogy
  more than chance, and are the lineages recovered as clades (monophyly)? How stable is the tree (bootstrap)?
+ *RQ2, what carries the signal?* Semantic embeddings, a language-model "perplexity profile", or classic
  stylometry? Is the resemblance driven by lineage, by model size, by instruction-tuning, or simply by text length?
+ *RQ3, how many voices?* At the level of individual texts, do Gaussian mixtures find the generators, the
  lineages, or the topics? Which model-order criteria (BIC, AIC, ICL, silhouette) can be trusted?
+ *RQ4, interpretability.* Can NMF expose human-readable "dialects" that explain the tree?
+ *RQ5, robustness.* How much does attribution degrade under perturbations and paraphrase, does it transfer to an
  unseen model (GPT-4), and are larger models harder to tell apart from humans (robust regression)?

This is not a new detector. It is a careful look at what unsupervised learning can and cannot recover about model
genealogy, with explicit controls for the confounders found along the way (shared prompts, text length, topic).
Related ideas exist: PhyloLM @phylolm builds LLM phylogenies from output *probabilities*, which requires white-box
access, and recent work shows that supervised classifiers can tell LLM outputs apart @idiosyncrasies. Here I work
black-box, from texts only, and with the tools of this course.

= Data

*Source.* I use the public test split of MAGE @mage (Apache-2.0, Hugging Face `yaful/MAGE`): 56,819 texts from
10 domains (Reddit CMV and ELI5, HellaSwag, ROCStories, SciGen, SQuAD, TL;DR, WritingPrompts, XSum, Yelp) written by
humans and by 27 LLMs from 8 lineages (@tab:models). I also use MAGE's out-of-distribution sets, which contain texts
by *GPT-4* (absent from training) and paraphrased versions of human and GPT-4 texts. No text was generated for this
project and no API was used, so every number in this report can be reproduced from the public files.

#figure(
  table(columns: (auto, 1fr, auto), align: (left, left, left), stroke: 0.4pt + gray, inset: 4pt,
    table.header([*Lineage*], [*Generators (parameters)*], [*Tuning*]),
    [LLaMA], [7B, 13B, 30B, 65B], [base],
    [OPT], [125M, 350M, 1.3B, 2.7B, 6.7B, 13B, 30B; OPT-IML-Max-1.3B, OPT-IML-30B], [base / instr.],
    [T5], [FLAN-T5 small (77M), base, large, XL, XXL (11B); T0-3B, T0-11B], [instr.],
    [BLOOM], [BLOOM-7B], [base],
    [GLM], [GLM-130B], [base],
    [GPT-J/NeoX], [GPT-J-6B, GPT-NeoX-20B (EleutherAI, both trained on the Pile)], [base],
    [GPT-3.x], [text-davinci-002, text-davinci-003 (size not published, assumed 175B as GPT-3), gpt-3.5-turbo
      (unknown)], [instr.],
    [Human], [10 domains], [n/a],
  ),
  caption: [The 28 sources and their ground-truth genealogy. Lineage = pre-trained weights the model descends from.],
) <tab:models>

*A first confounder: shared prompts.* MAGE's "continuation" texts are produced by giving each LLM the
beginning of a human text. Matching every machine text with its human twin shows that they share
exactly the first 30 words (median over 1,606 matched pairs; 10th to 90th percentile:
30–31). Left in place, these identical prefixes would make all generators look alike and
human-like, and would leak the topic. I therefore remove the first 30 words of every text (human texts included),
so that only the part each model wrote itself remains.

*A second confounder: length.* After removing the prompt, LLaMA, GLM and GPT-J write hundreds of words while the
T5 family stops after a median of 7 to 22 words. Length alone could therefore "explain" a tree. I (i) truncate every
text to 100 words and keep texts with at least 20 words, and (ii) repeat every key analysis on texts cut to exactly
20 words, where length carries no information.

*Final corpus.* A balanced sample (at most 60 texts per generator × domain cell, 150 human texts per domain, fixed
seed) gives 15,157 texts for the main analyses (27 generators + human, 10 domains; 109 to 600 texts
per generator, the short-writing T5 models having the fewest).

*Ground-truth genealogy.* I encode @tab:models as a tree and define the distance between two sources as the depth
of their last common ancestor: 1 = same sub-family (e.g. two FLAN-T5 sizes), 2 = same lineage (FLAN-T5 vs T0),
3 = same architecture (decoder-only vs encoder–decoder), 4 = different architecture, 5 = human vs machine.
This tree is never shown to any algorithm; it is only used for evaluation.

= Methods

*Representations (per text).* (a) *Semantic*: 384-d sentence embedding (all-MiniLM-L6-v2 @sbert). (b) *LM profile*:
8 statistics of the text under a small reference LM (distilgpt2), namely mean and s.d. of token log-probabilities,
mean predictive entropy, mean (log-prob + entropy), mean log-rank of the observed token, top-1 and top-10 hit rates
and maximal surprise, the kind of signal used by zero-shot detectors @detectgpt. (c) *Style*: relative frequencies of
143 function words, 11 punctuation marks, word length, type–token ratio, sentence length, capitalisation and digits.
Each block is z-scored and scaled by $1 slash sqrt(d)$ so that the three blocks weigh equally in the *combined*
representation.

*Removing topic: human-centring.* Topic dominates every representation. For each domain I subtract the mean of the
human texts of that domain, so that each text becomes a deviation from human writing on this topic. A model's
*profile* is the average of its per-domain means (robust to unequal domain coverage). The human profile is the
origin, and the distance of a model to the origin measures how un-human it writes.

*Phylogeny (RQ1).* I build the 28 × 28 Euclidean distance matrix between profiles and apply hierarchical
clustering. The main analysis was fixed in advance, before looking at any tree: combined representation, UPGMA
(average linkage, the classic method of numerical phylogenetics). Single, complete and Ward linkages and all other
representations are reported as sensitivity analyses. Agreement with the truth is measured by (i) the Spearman
correlation between the cophenetic distances of the tree and the true tree distances, with a permutation null
(2,000 random relabellings of the leaves); (ii) a Mantel test on the raw distance matrices; (iii) the ARI between the
8-cluster cut and the lineages; (iv) *monophyly*, i.e. whether each multi-member lineage is exactly one clade.
Stability is assessed by a non-parametric bootstrap @felsenstein (200 resamples of texts within each source × domain
cell), which gives a support value for every clade.

*Mixtures and model order (RQ3).* I fit full-covariance Gaussian mixtures on 20 PCA components of the text-level
representation (raw and human-centred) on a grid of $K$ from 2 to 40 and choose $K$ by BIC @bic, AIC, ICL @icl
($"BIC" + 2 times$ classification entropy) and silhouette. The "right" $K$ is ambiguous on real data (10 domains?
8 lineages? 28 sources?), so I first benchmark the criteria on synthetic mixtures with known $K$ (3, 6, 10) and three
separations, with Gaussian (well-specified) and Student-$t_3$ (heavy-tailed, misspecified) clusters, 3 replicates
each.

*NMF (RQ4).* A text × word TF-IDF NMF is expected to find topics, so I keep it as a negative control. The main NMF
factorises the *source × word* matrix of domain-averaged relative frequencies, restricted to the
1,430 tokens used in at least 8 of the 10 domains (this excludes topic words). The rank is chosen with the
consensus/cophenetic criterion of Brunet et al. @brunet (30 random restarts per $K$) together with component
stability (matched cosine similarity across restarts) and reconstruction error.

*Visualisation (RQ3).* PCA, t-SNE @tsne and UMAP @umap on a stratified sample of 3,349 texts. For each map I
report trustworthiness @trust (are 2-D neighbours real neighbours?) and the 10-NN accuracy of domain, lineage and
source labels in 2-D versus in the full space, as a quantitative check of whether the visible clusters are real.

*Supervised upper bound.* A multinomial logistic regression (and, as a classic authorship baseline, a linear SVM on
character 1–4-gram TF-IDF) predicts the source of each text (28 classes). Lineage accuracy and the human-vs-machine
AUC are derived from the same predictions. Protocols: stratified 5-fold CV and leave-one-domain-out (LODO). The CV
confusion matrix gives a second, supervised distance between sources, $d_(i j) = 1 - (C_(i j) + C_(j i)) slash 2$,
from which I build a "confusion phylogeny".

*Robustness and robust regression (RQ5).* Classifiers trained on clean texts are tested on texts with random word
deletion, adjacent-word swaps and character typos, at a perturbation level from 0 to 0.5. The level is the
probability of deleting each word; for swaps each adjacent pair is swapped with probability level/2, and for typos
each letter is altered with probability level/5 (so at most 10 % of letters). Truncation goes from 100 to 10 words.
I then ask whether bigger models are harder to distinguish from humans: the per-model detectability (CV AUC
model-vs-human) is regressed on $log_10$(parameters) for the 26 models of known or assumed size, with OLS,
Huber @huber, Theil–Sen and RANSAC @ransac (RANSAC threshold: 2.5 robust standard deviations of the OLS residuals)
and 500-sample bootstrap CIs. OpenAI never published the sizes of `text-davinci-002` and `-003`; I assume 175B, the
size of GPT-3 they derive from, and leave out `gpt-3.5-turbo`, whose size is unknown. Finally, a human-vs-machine
detector trained on MAGE is tested on unseen GPT-4 texts and on paraphrases, and GPT-4's profile is placed in the
tree.

= Results

== RQ1: can the family tree be recovered? Partially, but not by the analysis planned in advance

*The a priori main analysis failed.* With the combined representation and UPGMA, the reconstructed tree agrees only
weakly with the truth: cophenetic Spearman $rho = $ 0.13 (permutation $p$ = 0.098), although the raw
distance matrix is significantly related to the genealogy (Mantel $rho = $ 0.21, $p$ = 0.015).
Only LLaMA is monophyletic (@fig:treemain, appendix; bootstrap support 60 %). I report this result as it is.

*Diagnosis.* The sensitivity analysis (@tab:sens, appendix) shows that the LM-profile block alone carries almost no
genealogical signal ($rho approx $ 0.12), while semantic embeddings ($rho = $ 0.45) and stylometry
($rho = $ 0.34) do. Looking at 32 configurations and keeping the best one is a garden of forking paths, so I
computed a selection-corrected null: for every random relabelling of the leaves, take the maximum $rho$ over all 32
configurations (95th percentile: 0.30). The semantic tree (@fig:treesem, appendix) survives this correction
($p_"corr"$ = 0.001), and so does the style tree ($p_"corr"$ = 0.023). Put differently, a model's
nearest neighbour belongs to its own lineage in 72 % (semantic) and 60 % (style) of the 25 models
with a relative in the panel, versus 20 % expected by chance.

*Does the human leaf inflate the score?* The human profile is the origin by construction and sits at distance 5 from
every model in the reference tree, so it could drive the correlation on its own. Recomputing the score on the 27
models only (UPGMA, 2,000 permutations) gives $rho = $ 0.58 for the semantic tree ($p = $ 0.0005),
0.41 for style ($p = $ 0.0005) and 0.13 for the combined representation
($p = $ 0.06). The human leaf lowers the agreement; it does not inflate it. These three $p$-values are not
corrected for selection.

#figure(placement: auto, image("../figures/fig_tree_style.png", width: 84%),
  caption: [Genealogy reconstructed from stylometry alone (UPGMA on human-centred profiles; numbers = bootstrap
  support in %, black when ≥ 70 %). Leaf colours give the *true* lineage, which the algorithm never saw.]) <fig:tree>

@fig:tree shows the style tree. Its high-support clades are easy to read:
- a "web-era decoder" clade (support 100 %) gathering all 9 OPT models, BLOOM, GPT-J and GPT-NeoX, with
  the instruction-tuned OPT-IML models correctly nested inside OPT, as their genealogy requires;
- LLaMA + GLM-130B (100 %), then joined by human text and `text-davinci-002` (98 % for the pair);
- `text-davinci-003` + `gpt-3.5-turbo` (99 %) and T0-3B + T0-11B (90 %).

The errors of the tree are informative too. GPT-J and GPT-NeoX never form a clade: they are absorbed into OPT. Both
were trained on the Pile, which OPT's pre-training corpus also contains. *The tree recovers kinship by training data
as much as kinship by weights.* Likewise `text-davinci-002` (supervised fine-tuning) sits next to human writing, far
from its RLHF-trained successors `-003` and `turbo`, which sit together. What separates them is alignment, since the
architecture is the same.

*Stability and length control.* Bootstrap replicates are stable at the level of the agreement score (semantic: 90 %
interval of $rho$ = [0.45, 0.53]). The observed value (0.45) sits at the lower end of
this interval: trees built from resampled texts agree slightly more with the truth than the original one, so the
interval is shifted upwards and should be read as a measure of stability, not as a confidence interval centred on
the estimate. The signal does not come from text length either: on texts cut to exactly 20 words, the semantic tree
still reaches $rho = $ 0.51 and the style tree 0.39. Single linkage gives the highest raw
agreement (style: 0.40) but is known to chain, so I do not use it for conclusions.

== RQ2: what carries the resemblance?

Comparing pairs of models (@tab:drivers), sharing a *lineage* changes the style distance by −44 %, much
more than sharing the *architecture* (−20 %) or the *tuning regime* (−12 %). In the semantic
space the architecture effect is as large as the lineage effect (−33 % vs −24 %): the
encoder–decoder T5 family writes about different things (shorter, more generic continuations), which embeddings
capture, whereas stylometry captures how models write. These effects are nested (pairs from the same lineage also
share the architecture), so they are descriptive, not causal. Model size is almost irrelevant across lineages
(Spearman between semantic distance and $|Delta log "size"|$: 0.14), but matters within a lineage
(0.27): sizes of the same family drift apart smoothly, like generations in a pedigree.

#figure(
  table(columns: 4, align: (left, center, center, center), stroke: 0.4pt + gray, inset: 4pt,
    table.header([*Pairs of models sharing…*], [*Semantic*], [*Style*], [*Combined*]),
    [the lineage], [−24 %], [−44 %], [−38 %],
    [the architecture], [−33 %], [−20 %], [−9 %],
    [the tuning regime (base / instruct)], [−16 %], [−12 %], [−6 %],
  ),
  caption: [Relative change of the mean profile distance for pairs of models sharing a property, compared with
  pairs that do not (negative = closer). Machine pairs only.],
) <tab:drivers>

#figure(placement: auto, image("../figures/fig_source_map.png", width: 100%),
  caption: [PCA maps of the 28 source profiles (human = origin). Left, semantic: the OpenAI line moves away from
  humans along PC2 in chronological order (`davinci-002` → `-003` → `turbo`), an "alignment axis"; the T5 family and
  the OPT/Pile family occupy opposite sides. Right, style: PC1 (62 % of the variance) alone separates the
  OPT/BLOOM/GPT-J/NeoX clade from everything else.]) <fig:map>

The failure of the LM-profile block taught me the most. It is useless for genealogy but it is the best single block
for detection: alone it separates human from machine text with AUC 0.87 (semantic: 0.76).
Perplexity-type features measure how machine-like a text is, a convergent trait shared by fluent models of every
lineage. They do not say whose text it is. Detection and attribution rely on different signals, and mixing them with
equal weights diluted the genealogical signal, which explains why the analysis planned in advance failed.

== RQ3: how many voices? Mixtures find topics, not models

*Synthetic benchmark first* (@fig:ksel). With well-specified Gaussian clusters, AIC recovers the true $K$ most often
(exact in 67 % of runs vs 44 % for BIC), while BIC and ICL under-estimate $K$ when clusters
overlap. With heavy-tailed Student-$t_3$ clusters the picture flips: AIC over-estimates $K$ by about 9
components (it spends Gaussians to model the tails), BIC by 1.6 and ICL by 0.9. The distribution-free silhouette
becomes the most reliable criterion there, but it is far from perfect: it is exact in 59 % of the
Student-$t_3$ runs over all separations (AIC: 0 %, BIC: 11 %), and in 100 % only for the
best-separated clusters (separation 4). The benchmark is small: 3 replicates for each of 3 values of
$K$, i.e. 9 runs per cell and 27 per distribution, so these percentages move in steps of 11 and 4 points. No
criterion is safe in general, and their disagreement is itself a sign of misspecification.

#figure(placement: auto, image("../figures/fig_k_selection_synthetic.png", width: 88%),
  caption: [Bias of four model-order criteria on synthetic mixtures with known $K$ (3, 6, 10; 3 replicates each,
  i.e. 9 runs per separation and distribution).]) <fig:ksel>

*On real texts* (@fig:gmm, appendix), BIC and ICL select $K = $ 10 on the raw representation, exactly the number of *domains*.
The clusters' NMI with the domain (0.37) is an order of magnitude larger than with the lineage
(0.03). After human-centring the criteria select $K = $ 8 and the domain NMI halves, but the
clusters still do not follow the generators (lineage NMI ≤ 0.10 for every $K$). Individual texts are far
too noisy. The family resemblance is a population-level property that appears only once many texts per model are
averaged, which is what the profile-based phylogeny does.

The 2-D maps tell the same story (@fig:proj in the appendix). t-SNE is the most faithful embedding (trustworthiness
0.95 vs 0.86 for PCA). A 10-NN classifier in the t-SNE map recovers the lineage of a text
in 0.48 of cases (majority baseline 0.32), about as well as in the full space, whereas PCA
loses most of the neighbourhood information (0.34). Even the best map shows heavily overlapping
clouds, not separated families. Human-centring removes topic from the neighbourhoods (domain 10-NN accuracy drops from
0.54 to 0.39 in the full space) without touching lineage (0.50 → 0.50). A
reader shown the raw t-SNE would see clusters; they are mostly topics.

== RQ4: NMF exposes interpretable "dialects"

The text-level NMF (negative control) produces 10 components that are topics or genres (dominant-component NMI with
the domain 0.29, with the lineage 0.05). The source-level NMF on the 1,430 domain-general
tokens is far more informative (@fig:nmf). The consensus criterion is nearly flat (@fig:nmfrank; cophenetic coefficient > 0.98 for
every $K$; with only 28 rows the argmax assignments are stable for any $K$), so I chose the rank ($K = $ 6)
by hand, looking at component stability as well. This is a weak point.

#figure(placement: auto, image("../figures/fig_nmf_dialects.png", width: 62%),
  caption: [Share of each NMF "dialect" in each source's word profile (top tokens under each column).]) <fig:nmf>

Three dialects map almost one-to-one onto lineages: *D1* (LLaMA and GLM, ~0.6 each), *D2* (all OPT models, BLOOM,
GPT-J and GPT-NeoX, the same "web-era" grouping as the style tree, driven by punctuation and connectives such as
`;`, `!`, `)`, _though_, _upon_), and *D3* (the two T0 models). *D5* is an "assistant" dialect (_additionally,
helpful, important, assist, overall, ensure_) whose weight follows OpenAI's alignment history: 0.16 for
`davinci-002`, 0.66 for `davinci-003`, 0.90 for `gpt-3.5-turbo`. A UPGMA tree built only from these six
numbers per model agrees with the genealogy at $rho = $ 0.49 (permutation $p$ < 0.001), with an explanation
attached to every branch. This is the highest agreement I observed, but it needs a caveat: the rank and the
vocabulary filter were chosen by hand and the NMF tree is not one of the 32 configurations, so this $p$-value is
*not* covered by the selection correction of RQ1. The FLAN-T5 models, in contrast, are scattered (FLAN-T5-small is
almost pure D4, XL almost pure D6, Large almost pure D1). With a median of 7 to 22 words per text and as few as
109 texts, their word profiles are too noisy to be grouped: the lineage that writes least is the one
reconstructed worst.

== Supervised upper bound

How much information is there at all? A supervised classifier with the combined features attributes a single
100-word text to the right model among 28 in 27 % of cases (chance ≈ 3.6 %), to the right lineage in
58 % (majority baseline 0.36), and separates humans from machines with AUC 0.92. Character
n-grams, the classic authorship baseline, do worse (23 %, 50 %). Attribution generalises to
unseen *domains* (leave-one-domain-out lineage accuracy 56 %, AUC 0.88), but degrades strongly on
20-word texts (lineage 40~%). The CV confusion matrix (@fig:conf, appendix) is itself a phylogeny: models
are mostly confused with their relatives (OPT sizes with each other, `davinci-003` with `turbo`), and a UPGMA tree on
confusion rates reaches $rho = $ 0.44, *the same level as the unsupervised semantic tree* (0.45). With
profiles, unsupervised learning extracts about as much genealogical information as a supervised model finds.

== RQ5: robustness, size, and unseen models

*Perturbations* (@fig:pert). Swapping adjacent words leaves lineage accuracy unchanged (character n-grams:
0.51 → 0.51). This is trivial for n-grams computed within word boundaries, which are invariant to word
order by construction, and nearly so for the sentence embeddings, which behave largely like bags of words. Deleting
words or adding typos hurts more (lineage accuracy at level 0.5, i.e. half of the words deleted or 10 % of the
letters altered: deletion 0.42, typos 0.43 for character n-grams; 0.32 and 0.18 for
embeddings), and the human-vs-machine AUC of the embedding model falls from 0.78 to 0.61 under
heavy typos. *Length is the decisive factor*: at 10 words, lineage accuracy collapses to 0.19 (n-grams) and
0.14 (embeddings). A robust regression of the per-model recall loss on the deletion rate (pooled over the
28 sources) gives slopes of -0.012 (OLS) vs -0.004 (Theil–Sen) recall points per +10 % deletion.
The estimators agree in sign, and the differences come from a few sources whose recall is already near zero and
cannot fall further (a floor effect that OLS treats as "robustness").

#figure(placement: auto, image("../figures/fig_perturbations.png", width: 100%),
  caption: [Lineage accuracy (solid) and human-vs-machine AUC (dashed) of classifiers trained on clean texts and
  tested on perturbed texts (1,500 held-out texts). The horizontal axis is the perturbation level, from 0 to 0.5:
  probability of deleting a word = level, of swapping an adjacent pair = level/2, of altering a letter = level/5.])
  <fig:pert>

*Are bigger models harder to tell apart from humans?* (@fig:size). Across the 26 generators of known or
assumed size (the two `davinci` models are set to 175B, an assumption), the point estimate even changes sign with
the estimator, a case where OLS has to be compared with robust fits before claiming anything. OLS gives a slope of
-0.0005 AUC per decade of parameters (95 % bootstrap CI [-0.016, +0.016]), Huber -0.0027 (CI
[-0.021, +0.018]), Theil–Sen +0.0006 (CI [-0.017, +0.029]) and RANSAC +0.0044, which flags
1 model as outlier (`text-davinci-002`). Huber down-weights 10 models from 6
different lineages, so the scatter is not due to one aberrant family. None of the three bootstrap intervals excludes zero, and the estimators do not even agree on the sign: across lineages, size does not predict how human-like a model writes. Within lineages, the OLS
slopes are +0.017 (OPT), +0.004 (T5) and -0.047 (LLaMA): they do not agree in sign, so there is no universal scaling law of detectability. The pooled
question "does scale make text more human?" is therefore ill-posed: lineage, tuning and output length dominate size.

#figure(placement: auto, image("../figures/fig_size_regression.png", width: 78%),
  caption: [Detectability (CV AUC of model vs human texts) against model size, with OLS and three robust fits.
  Circled points are RANSAC outliers. The sizes of `text-davinci-002` and `-003` are assumed (175B).]) <fig:size>

*Unseen model and paraphrase.* A human-vs-machine detector trained on MAGE does not transfer to the GPT-4 set (AUC
0.48 with n-grams, 0.56 with embeddings, close to chance), and paraphrasing makes no
difference because there is nothing left to lose (0.48 / 0.57). This failure cannot be
attributed to GPT-4 alone: the set also comes from domains absent from training (CNN, PubMed, IMDb, DialogSum), so
"new model" and "new domains" are confounded. The profile-based placement is more informative than the detector (@fig:gpt4). In
the style space, the closest sources to GPT-4's profile are human text and then, in order, `text-davinci-003`, `gpt-3.5-turbo`, `text-davinci-002`, its
OpenAI ancestors, even though GPT-4, its domains and its prompts were never seen. In the semantic space the nearest
machine is again `text-davinci-003`. With the combined representation the placement fails (nearest: FLAN-T5-large),
another sign that the LM block is domain-sensitive. Paraphrasing has no consistent effect on the placement: it
halves GPT-4's distance to human text in the combined space (0.51 → 0.25) but leaves it
unchanged in the semantic space (0.097 → 0.099), and in the style space paraphrased GPT-4 is
still closest to `text-davinci-003`. Whether paraphrase erases a model's signature @dipper cannot be settled with
this data.

= What did not work (and what I take from it)

+ *The combined pipeline planned in advance* ($rho = $ 0.13, n.s.): equal weighting let a
  detection-oriented block (the LM profile) drown the genealogical blocks. Detection features are not attribution
  features.
+ *Clustering individual texts* (GMM, any $K$): clusters follow topics; lineage NMI never exceeds 0.10. The
  signal only exists at the population level.
+ *Text-level NMF*: finds topics and genres (domain NMI 0.29 vs lineage 0.05).
+ *Consensus-based NMF rank selection*: almost flat with 28 rows; the rank remains a judgement call.
+ *Strict monophyly*: only LLaMA is regularly a perfect clade (GPT-3.x is one in just 1 of the 32 configurations); GPT-J/NeoX and BLOOM always fall inside OPT. With my
  definition of "lineage" this counts as an error, but the training-data explanation suggests that the ground truth
  itself is debatable: LLM kinship has several dimensions (weights, data, alignment).
+ *Transfer of a detector to GPT-4 texts from new domains*: at chance, with model and domain shift confounded.
+ *Taking the dataset at face value* would have compared texts whose first 30 words are identical across models.
  This was the main pitfall of the project. It was found by reading raw texts before any modelling, not by looking
  at metrics.

= Discussion, limitations and conclusion

*Answer to the research question.* Yes, partially. From texts alone and without labels, hierarchical clustering of
human-centred profiles recovers a significant part of the LLM family tree: $rho = $ 0.45 for embeddings and
0.34 for stylometry, both robust to bootstrap, to length control and to a selection-corrected permutation
test, with the nearest neighbour in the same lineage 72 % of the time vs 20 % by chance. The NMF
dialects reach 0.49, but with a rank chosen by hand and outside the selection correction. What is recovered
is best described as kinship by training data and alignment (the "web-era" OPT/BLOOM/Pile clade, the RLHF pair
`davinci-003`/`turbo`), more than kinship by weights. The unsupervised trees match the supervised confusion-based
tree, so the limit is the information in the texts, not the method.

*Limitations.* (i) The generators date from 2022–2023; modern chat models trained on each other's outputs may be more
convergent. (ii) Profiles need many texts per model (≥ ~100); single-text attribution remains weak (lineage accuracy
58 % supervised). (iii) The ground-truth tree is my own encoding of public model cards; alternative
encodings (e.g. by training data) would change the scores. (iv) The representations rely on small reference models
(MiniLM, distilgpt2) chosen for CPU feasibility. (v) The 32-configuration sensitivity analysis was corrected for
selection, but other analyst choices (100-word cap, 30-word prefix, centring, NMF rank and vocabulary) were fixed
once and not varied. (vi) Two model sizes are assumed, and the synthetic benchmark has few replicates.

*Conclusion.* LLMs do have a family resemblance that survives the removal of prompts, topic and length, and the tools
of this course (clustering, mixtures, NMF, projections, model-order selection and robust regression) can read part
of their genealogy from text alone. What I retain is mostly methodological. The signal lives in averages over many
texts and is carried by style and content, not by fluency. And a naive pipeline is fooled by shared prompts and by
topic long before it is fooled by the models themselves.


#pagebreak()
= Appendix

#figure(
  table(columns: 7, align: center, stroke: 0.4pt + gray, inset: 3.5pt,
    table.header([*Representation*], [*Words*], [*UPGMA*], [*Complete*], [*Ward*], [*Single*], [*Mantel $bold(rho)$*]),
    [semantic], [100], [0.45], [0.34], [0.41], [0.52], [0.45],
    [semantic], [20], [0.51], [0.48], [0.36], [0.49], [0.46],
    [style], [100], [0.34], [0.33], [0.35], [0.40], [0.28],
    [style], [20], [0.39], [0.30], [0.41], [0.54], [0.39],
    [lm], [100], [0.12], [0.12], [0.19], [0.29], [0.19],
    [lm], [20], [0.10], [0.08], [0.21], [0.26], [0.23],
    [combined], [100], [0.13], [0.12], [0.22], [0.32], [0.21],
    [combined], [20], [0.11], [0.18], [0.20], [0.34], [0.27]
  ),
  caption: [Sensitivity analysis: Spearman correlation between the cophenetic distances of the reconstructed tree and
  the true genealogy (28 leaves, human included), for every representation, text length and linkage (32
  configurations). 95th percentile of the
  selection-corrected null (max over the 32 configurations): 0.30.],
) <tab:sens>

#figure(image("../figures/fig_projections.png", width: 100%),
  caption: [PCA, t-SNE and UMAP of 3,349 texts (top: raw; bottom: human-centred), coloured by true lineage,
  with trustworthiness and 10-NN accuracies.]) <fig:proj>

#figure(image("../figures/fig_confusion.png", width: 78%),
  caption: [Row-normalised 5-fold CV confusion matrix of the 28-way source classifier (combined features).]) <fig:conf>

#figure(image("../figures/fig_gmm_real.png", width: 95%),
  caption: [Gaussian mixtures on real texts: agreement of the clusters with the domain, the lineage and the source,
  and the K selected by each criterion.]) <fig:gmm>

#figure(image("../figures/fig_nmf_rank.png", width: 60%),
  caption: [NMF rank selection: consensus cophenetic coefficient, component stability and reconstruction error.]) <fig:nmfrank>

#figure(image("../figures/fig_tree_semantic.png", width: 80%),
  caption: [Tree from semantic embeddings (UPGMA, bootstrap support in %).]) <fig:treesem>

#figure(image("../figures/fig_tree_main.png", width: 80%),
  caption: [Tree of the main analysis planned in advance (combined representation), shown for completeness.]) <fig:treemain>

#figure(image("../figures/fig_tree_gpt4_style.png", width: 80%),
  caption: [Placement of unseen GPT-4 texts in the style tree.]) <fig:gpt4>

*Reproducibility.* All results come from `python run_all.py` (CPU only, about 3 h on a 4-core laptop; seeds fixed in
`src/common.py`). Data: MAGE test split and OOD sets (Apache-2.0), downloaded from Hugging Face by the script.
Representation models: `sentence-transformers/all-MiniLM-L6-v2` and `distilgpt2`.

#bibliography("refs.bib", style: "ieee")

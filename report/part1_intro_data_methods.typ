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
exactly the first <<prefix_median>> words (median over <<prefix_n>> matched pairs; 10th to 90th percentile:
<<prefix_q10>>–<<prefix_q90>>). Left in place, these identical prefixes would make all generators look alike and
human-like, and would leak the topic. I therefore remove the first 30 words of every text (human texts included),
so that only the part each model wrote itself remains.

*A second confounder: length.* After removing the prompt, LLaMA, GLM and GPT-J write hundreds of words while the
T5 family stops after a median of 7 to 22 words. Length alone could therefore "explain" a tree. I (i) truncate every
text to 100 words and keep texts with at least 20 words, and (ii) repeat every key analysis on texts cut to exactly
20 words, where length carries no information.

*Final corpus.* A balanced sample (at most 60 texts per generator × domain cell, 150 human texts per domain, fixed
seed) gives <<n_main>> texts for the main analyses (27 generators + human, 10 domains; <<min_per_source>> to 600 texts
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
<<nmf_vocab>> tokens used in at least 8 of the 10 domains (this excludes topic words). The rank is chosen with the
consensus/cophenetic criterion of Brunet et al. @brunet (30 random restarts per $K$) together with component
stability (matched cosine similarity across restarts) and reconstruction error.

*Visualisation (RQ3).* PCA, t-SNE @tsne and UMAP @umap on a stratified sample of <<proj_n>> texts. For each map I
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
model-vs-human) is regressed on $log_10$(parameters) for the <<n_size>> models of known or assumed size, with OLS,
Huber @huber, Theil–Sen and RANSAC @ransac (RANSAC threshold: 2.5 robust standard deviations of the OLS residuals)
and 500-sample bootstrap CIs. OpenAI never published the sizes of `text-davinci-002` and `-003`; I assume 175B, the
size of GPT-3 they derive from, and leave out `gpt-3.5-turbo`, whose size is unknown. Finally, a human-vs-machine
detector trained on MAGE is tested on unseen GPT-4 texts and on paraphrases, and GPT-4's profile is placed in the
tree.

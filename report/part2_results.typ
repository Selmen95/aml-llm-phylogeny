= Results

== RQ1: can the family tree be recovered? Partially, but not by the analysis planned in advance

*The a priori main analysis failed.* With the combined representation and UPGMA, the reconstructed tree agrees only
weakly with the truth: cophenetic Spearman $rho = $ <<rho_main>> (permutation $p$ <<p_main>>), although the raw
distance matrix is significantly related to the genealogy (Mantel $rho = $ <<mantel_main>>, $p$ <<mantel_p_main>>).
Only LLaMA is monophyletic (@fig:treemain, appendix; bootstrap support <<sup_llama_main>> %). I report this result as it is.

*Diagnosis.* The sensitivity analysis (@tab:sens, appendix) shows that the LM-profile block alone carries almost no
genealogical signal ($rho approx $ <<rho_lm>>), while semantic embeddings ($rho = $ <<rho_sem>>) and stylometry
($rho = $ <<rho_sty>>) do. Looking at 32 configurations and keeping the best one is a garden of forking paths, so I
computed a selection-corrected null: for every random relabelling of the leaves, take the maximum $rho$ over all 32
configurations (95th percentile: <<max_null_q95>>). The semantic tree (@fig:treesem, appendix) survives this correction
($p_"corr"$ <<p_sem_corr>>), and so does the style tree ($p_"corr"$ <<p_sty_corr>>). Put differently, a model's
nearest neighbour belongs to its own lineage in <<nn_sem>> % (semantic) and <<nn_sty>> % (style) of the 25 models
with a relative in the panel, versus <<nn_chance>> % expected by chance.

*Does the human leaf inflate the score?* The human profile is the origin by construction and sits at distance 5 from
every model in the reference tree, so it could drive the correlation on its own. Recomputing the score on the 27
models only (UPGMA, 2,000 permutations) gives $rho = $ <<nh_rho_sem>> for the semantic tree ($p = $ <<nh_p_sem>>),
<<nh_rho_sty>> for style ($p = $ <<nh_p_sty>>) and <<nh_rho_main>> for the combined representation
($p = $ <<nh_p_main>>). The human leaf lowers the agreement; it does not inflate it. These three $p$-values are not
corrected for selection.

#figure(image("../figures/fig_tree_style.png", width: 84%),
  caption: [Genealogy reconstructed from stylometry alone (UPGMA on human-centred profiles; numbers = bootstrap
  support in %, black when ≥ 70 %). Leaf colours give the *true* lineage, which the algorithm never saw.]) <fig:tree>

@fig:tree shows the style tree. Its high-support clades are easy to read:
- a "web-era decoder" clade (support <<sup_pile>> %) gathering all 9 OPT models, BLOOM, GPT-J and GPT-NeoX, with
  the instruction-tuned OPT-IML models correctly nested inside OPT, as their genealogy requires;
- LLaMA + GLM-130B (100 %), then joined by human text and `text-davinci-002` (<<sup_human_d2>> % for the pair);
- `text-davinci-003` + `gpt-3.5-turbo` (<<sup_gpt3>> %) and T0-3B + T0-11B (<<sup_t0>> %).

The errors of the tree are informative too. GPT-J and GPT-NeoX never form a clade: they are absorbed into OPT. Both
were trained on the Pile, which OPT's pre-training corpus also contains. *The tree recovers kinship by training data
as much as kinship by weights.* Likewise `text-davinci-002` (supervised fine-tuning) sits next to human writing, far
from its RLHF-trained successors `-003` and `turbo`, which sit together. What separates them is alignment, since the
architecture is the same.

*Stability and length control.* Bootstrap replicates are stable at the level of the agreement score (semantic: 90 %
interval of $rho$ = [<<boot_sem_lo>>, <<boot_sem_hi>>]). The observed value (<<rho_sem>>) sits at the lower end of
this interval: trees built from resampled texts agree slightly more with the truth than the original one, so the
interval is shifted upwards and should be read as a measure of stability, not as a confidence interval centred on
the estimate. The signal does not come from text length either: on texts cut to exactly 20 words, the semantic tree
still reaches $rho = $ <<rho_sem_s20>> and the style tree <<rho_sty_s20>>. Single linkage gives the highest raw
agreement (style: <<rho_sty_single>>) but is known to chain, so I do not use it for conclusions.

== RQ2: what carries the resemblance?

Comparing pairs of models (@tab:drivers), sharing a *lineage* changes the style distance by <<drv_lin_sty>> %, much
more than sharing the *architecture* (<<drv_arch_sty>> %) or the *tuning regime* (<<drv_tun_sty>> %). In the semantic
space the architecture effect is as large as the lineage effect (<<drv_arch_sem>> % vs <<drv_lin_sem>> %): the
encoder–decoder T5 family writes about different things (shorter, more generic continuations), which embeddings
capture, whereas stylometry captures how models write. These effects are nested (pairs from the same lineage also
share the architecture), so they are descriptive, not causal. Model size is almost irrelevant across lineages
(Spearman between semantic distance and $|Delta log "size"|$: <<size_corr_sem>>), but matters within a lineage
(<<size_corr_within_sem>>): sizes of the same family drift apart smoothly, like generations in a pedigree.

#figure(
  table(columns: 4, align: (left, center, center, center), stroke: 0.4pt + gray, inset: 4pt,
    table.header([*Pairs of models sharing…*], [*Semantic*], [*Style*], [*Combined*]),
    [the lineage], [<<drv_lin_sem>> %], [<<drv_lin_sty>> %], [<<drv_lin_main>> %],
    [the architecture], [<<drv_arch_sem>> %], [<<drv_arch_sty>> %], [<<drv_arch_main>> %],
    [the tuning regime (base / instruct)], [<<drv_tun_sem>> %], [<<drv_tun_sty>> %], [<<drv_tun_main>> %],
  ),
  caption: [Relative change of the mean profile distance for pairs of models sharing a property, compared with
  pairs that do not (negative = closer). Machine pairs only.],
) <tab:drivers>

#figure(image("../figures/fig_source_map.png", width: 100%),
  caption: [PCA maps of the 28 source profiles (human = origin). Left, semantic: the OpenAI line moves away from
  humans along PC2 in chronological order (`davinci-002` → `-003` → `turbo`), an "alignment axis"; the T5 family and
  the OPT/Pile family occupy opposite sides. Right, style: PC1 (62 % of the variance) alone separates the
  OPT/BLOOM/GPT-J/NeoX clade from everything else.]) <fig:map>

The failure of the LM-profile block taught me the most. It is useless for genealogy but it is the best single block
for detection: alone it separates human from machine text with AUC <<auc_lm>> (semantic: <<auc_sem>>).
Perplexity-type features measure how machine-like a text is, a convergent trait shared by fluent models of every
lineage. They do not say whose text it is. Detection and attribution rely on different signals, and mixing them with
equal weights diluted the genealogical signal, which explains why the analysis planned in advance failed.

== RQ3: how many voices? Mixtures find topics, not models

*Synthetic benchmark first* (@fig:ksel). With well-specified Gaussian clusters, AIC recovers the true $K$ most often
(exact in <<aic_gauss>> % of runs vs <<bic_gauss>> % for BIC), while BIC and ICL under-estimate $K$ when clusters
overlap. With heavy-tailed Student-$t_3$ clusters the picture flips: AIC over-estimates $K$ by about <<aic_t_bias>>
components (it spends Gaussians to model the tails), BIC by <<bic_t_bias>> and ICL by <<icl_t_bias>>. The distribution-free silhouette
becomes the most reliable criterion there, but it is far from perfect: it is exact in <<sil_t_all>> % of the
Student-$t_3$ runs over all separations (AIC: <<aic_t_all>> %, BIC: <<bic_t_all>> %), and in <<sil_t>> % only for the
best-separated clusters (separation <<sil_t_max_sep>>). The benchmark is small: 3 replicates for each of 3 values of
$K$, i.e. 9 runs per cell and 27 per distribution, so these percentages move in steps of 11 and 4 points. No
criterion is safe in general, and their disagreement is itself a sign of misspecification.

#figure(image("../figures/fig_k_selection_synthetic.png", width: 88%),
  caption: [Bias of four model-order criteria on synthetic mixtures with known $K$ (3, 6, 10; 3 replicates each,
  i.e. 9 runs per separation and distribution).]) <fig:ksel>

*On real texts* (@fig:gmm, appendix), BIC and ICL select $K = $ <<k_bic_raw>> on the raw representation, exactly the number of *domains*.
The clusters' NMI with the domain (<<nmi_dom_raw>>) is an order of magnitude larger than with the lineage
(<<nmi_lin_raw>>). After human-centring the criteria select $K = $ <<k_bic_hc>> and the domain NMI halves, but the
clusters still do not follow the generators (lineage NMI ≤ <<nmi_lin_max>> for every $K$). Individual texts are far
too noisy. The family resemblance is a population-level property that appears only once many texts per model are
averaged, which is what the profile-based phylogeny does.

The 2-D maps tell the same story (@fig:proj in the appendix). t-SNE is the most faithful embedding (trustworthiness
<<trust_tsne>> vs <<trust_pca>> for PCA). A 10-NN classifier in the t-SNE map recovers the lineage of a text
in <<knn_lin_tsne>> of cases (majority baseline <<maj_lin_sample>>), about as well as in the full space, whereas PCA
loses most of the neighbourhood information (<<knn_lin_pca>>). Even the best map shows heavily overlapping
clouds, not separated families. Human-centring removes topic from the neighbourhoods (domain 10-NN accuracy drops from
<<knn_dom_raw>> to <<knn_dom_hc>> in the full space) without touching lineage (<<knn_lin_raw>> → <<knn_lin_hc>>). A
reader shown the raw t-SNE would see clusters; they are mostly topics.

== RQ4: NMF exposes interpretable "dialects"

The text-level NMF (negative control) produces 10 components that are topics or genres (dominant-component NMI with
the domain <<nmf1_dom>>, with the lineage <<nmf1_lin>>). The source-level NMF on the <<nmf_vocab>> domain-general
tokens is far more informative (@fig:nmf). The consensus criterion is nearly flat (@fig:nmfrank; cophenetic coefficient > 0.98 for
every $K$; with only 28 rows the argmax assignments are stable for any $K$), so I chose the rank ($K = $ <<nmf_k>>)
by hand, looking at component stability as well. This is a weak point.

#figure(image("../figures/fig_nmf_dialects.png", width: 62%),
  caption: [Share of each NMF "dialect" in each source's word profile (top tokens under each column).]) <fig:nmf>

Three dialects map almost one-to-one onto lineages: *D1* (LLaMA and GLM, ~0.6 each), *D2* (all OPT models, BLOOM,
GPT-J and GPT-NeoX, the same "web-era" grouping as the style tree, driven by punctuation and connectives such as
`;`, `!`, `)`, _though_, _upon_), and *D3* (the two T0 models). *D5* is an "assistant" dialect (_additionally,
helpful, important, assist, overall, ensure_) whose weight follows OpenAI's alignment history: <<d5_d2>> for
`davinci-002`, <<d5_d3>> for `davinci-003`, <<d5_turbo>> for `gpt-3.5-turbo`. A UPGMA tree built only from these six
numbers per model agrees with the genealogy at $rho = $ <<nmf_rho>> (permutation $p$ <<nmf_p>>), with an explanation
attached to every branch. This is the highest agreement I observed, but it needs a caveat: the rank and the
vocabulary filter were chosen by hand and the NMF tree is not one of the 32 configurations, so this $p$-value is
*not* covered by the selection correction of RQ1. The FLAN-T5 models, in contrast, are scattered (FLAN-T5-small is
almost pure D4, XL almost pure D6, Large almost pure D1). With a median of 7 to 22 words per text and as few as
<<min_per_source>> texts, their word profiles are too noisy to be grouped: the lineage that writes least is the one
reconstructed worst.

== Supervised upper bound

How much information is there at all? A supervised classifier with the combined features attributes a single
100-word text to the right model among 28 in <<acc_src>> % of cases (chance ≈ 3.6 %), to the right lineage in
<<acc_lin>> % (majority baseline <<maj_lin>>), and separates humans from machines with AUC <<auc_comb>>. Character
n-grams, the classic authorship baseline, do worse (<<acc_src_char>> %, <<acc_lin_char>> %). Attribution generalises to
unseen *domains* (leave-one-domain-out lineage accuracy <<lodo_lin>> %, AUC <<lodo_auc>>), but degrades strongly on
20-word texts (lineage <<acc_lin_s20>>~%). The CV confusion matrix (@fig:conf, appendix) is itself a phylogeny: models
are mostly confused with their relatives (OPT sizes with each other, `davinci-003` with `turbo`), and a UPGMA tree on
confusion rates reaches $rho = $ <<rho_conf>>, *the same level as the unsupervised semantic tree* (<<rho_sem>>). With
profiles, unsupervised learning extracts about as much genealogical information as a supervised model finds.

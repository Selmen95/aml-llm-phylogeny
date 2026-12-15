== RQ5: robustness, size, and unseen models

*Perturbations* (@fig:pert). Swapping adjacent words leaves lineage accuracy unchanged (character n-grams:
<<swap_c0>> → <<swap_c5>>). This is trivial for n-grams computed within word boundaries, which are invariant to word
order by construction, and nearly so for the sentence embeddings, which behave largely like bags of words. Deleting
words or adding typos hurts more (lineage accuracy at level 0.5, i.e. half of the words deleted or 10 % of the
letters altered: deletion <<del_c5>>, typos <<typo_c5>> for character n-grams; <<del_s5>> and <<typo_s5>> for
embeddings), and the human-vs-machine AUC of the embedding model falls from <<auc_s0>> to <<auc_typo_s5>> under
heavy typos. *Length is the decisive factor*: at 10 words, lineage accuracy collapses to <<trunc_c10>> (n-grams) and
<<trunc_s10>> (embeddings). A robust regression of the per-model recall loss on the deletion rate (pooled over the
28 sources) gives slopes of <<slope_del_ols>> (OLS) vs <<slope_del_ts>> (Theil–Sen) recall points per +10 % deletion.
The estimators agree in sign, and the differences come from a few sources whose recall is already near zero and
cannot fall further (a floor effect that OLS treats as "robustness").

#figure(image("../figures/fig_perturbations.png", width: 100%),
  caption: [Lineage accuracy (solid) and human-vs-machine AUC (dashed) of classifiers trained on clean texts and
  tested on perturbed texts (1,500 held-out texts). The horizontal axis is the perturbation level, from 0 to 0.5:
  probability of deleting a word = level, of swapping an adjacent pair = level/2, of altering a letter = level/5.])
  <fig:pert>

*Are bigger models harder to tell apart from humans?* (@fig:size). Across the <<n_size>> generators of known or
assumed size (the two `davinci` models are set to 175B, an assumption), the point estimate even changes sign with
the estimator, a case where OLS has to be compared with robust fits before claiming anything. OLS gives a slope of
<<size_ols>> AUC per decade of parameters (95 % bootstrap CI <<size_ols_ci>>), Huber <<size_huber>> (CI
<<size_huber_ci>>), Theil–Sen <<size_ts>> (CI <<size_ts_ci>>) and RANSAC <<size_ransac>>, which flags
<<n_ransac_out>> as outlier (<<ransac_out>>). Huber down-weights <<n_huber_out>> models from <<n_huber_lin>>
different lineages, so the scatter is not due to one aberrant family. <<size_conclusion>> Within lineages, the OLS
slopes are <<within_opt>> (OPT), <<within_t5>> (T5) and <<within_llama>> (LLaMA): <<within_conclusion>> The pooled
question "does scale make text more human?" is therefore ill-posed: lineage, tuning and output length dominate size.

#figure(image("../figures/fig_size_regression.png", width: 78%),
  caption: [Detectability (CV AUC of model vs human texts) against model size, with OLS and three robust fits.
  Circled points are RANSAC outliers. The sizes of `text-davinci-002` and `-003` are assumed (175B).]) <fig:size>

*Unseen model and paraphrase.* A human-vs-machine detector trained on MAGE does not transfer to the GPT-4 set (AUC
<<ood_gpt4_char>> with n-grams, <<ood_gpt4_sem>> with embeddings, close to chance), and paraphrasing makes no
difference because there is nothing left to lose (<<ood_para_char>> / <<ood_para_sem>>). This failure cannot be
attributed to GPT-4 alone: the set also comes from domains absent from training (CNN, PubMed, IMDb, DialogSum), so
"new model" and "new domains" are confounded. The profile-based placement is more informative than the detector (@fig:gpt4). In
the style space, the closest sources to GPT-4's profile are human text and then, in order, <<gpt4_style_nn>>, its
OpenAI ancestors, even though GPT-4, its domains and its prompts were never seen. In the semantic space the nearest
machine is again `text-davinci-003`. With the combined representation the placement fails (nearest: FLAN-T5-large),
another sign that the LM block is domain-sensitive. Paraphrasing has no consistent effect on the placement: it
halves GPT-4's distance to human text in the combined space (<<gpt4_dist_comb>> → <<para_dist_comb>>) but leaves it
unchanged in the semantic space (<<gpt4_dist_sem>> → <<para_dist_sem>>), and in the style space paraphrased GPT-4 is
still closest to `text-davinci-003`. Whether paraphrase erases a model's signature @dipper cannot be settled with
this data.

= What did not work (and what I take from it)

+ *The combined pipeline planned in advance* ($rho = $ <<rho_main>>, n.s.): equal weighting let a
  detection-oriented block (the LM profile) drown the genealogical blocks. Detection features are not attribution
  features.
+ *Clustering individual texts* (GMM, any $K$): clusters follow topics; lineage NMI never exceeds <<nmi_lin_max>>. The
  signal only exists at the population level.
+ *Text-level NMF*: finds topics and genres (domain NMI <<nmf1_dom>> vs lineage <<nmf1_lin>>).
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
human-centred profiles recovers a significant part of the LLM family tree: $rho = $ <<rho_sem>> for embeddings and
<<rho_sty>> for stylometry, both robust to bootstrap, to length control and to a selection-corrected permutation
test, with the nearest neighbour in the same lineage <<nn_sem>> % of the time vs <<nn_chance>> % by chance. The NMF
dialects reach <<nmf_rho>>, but with a rank chosen by hand and outside the selection correction. What is recovered
is best described as kinship by training data and alignment (the "web-era" OPT/BLOOM/Pile clade, the RLHF pair
`davinci-003`/`turbo`), more than kinship by weights. The unsupervised trees match the supervised confusion-based
tree, so the limit is the information in the texts, not the method.

*Limitations.* (i) The generators date from 2022–2023; modern chat models trained on each other's outputs may be more
convergent. (ii) Profiles need many texts per model (≥ ~100); single-text attribution remains weak (lineage accuracy
<<acc_lin>> % supervised). (iii) The ground-truth tree is my own encoding of public model cards; alternative
encodings (e.g. by training data) would change the scores. (iv) The representations rely on small reference models
(MiniLM, distilgpt2) chosen for CPU feasibility. (v) The 32-configuration sensitivity analysis was corrected for
selection, but other analyst choices (100-word cap, 30-word prefix, centring, NMF rank and vocabulary) were fixed
once and not varied. (vi) Two model sizes are assumed, and the synthetic benchmark has few replicates.

*Conclusion.* LLMs do have a family resemblance that survives the removal of prompts, topic and length, and the tools
of this course (clustering, mixtures, NMF, projections, model-order selection and robust regression) can read part
of their genealogy from text alone. What I retain is mostly methodological. The signal lives in averages over many
texts and is carried by style and content, not by fluency. And a naive pipeline is fooled by shared prompts and by
topic long before it is fooled by the models themselves.

"""Step 3 - hierarchical clustering of the 28 sources ('phylogeny') + bootstrap support + GPT-4 placement.

Main configuration, fixed in advance: combined representation, human-centred, UPGMA (average linkage).
Everything else (other representations, linkages, 20-word texts) is reported as sensitivity analysis.
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from common import (FIG, HUMAN, LINEAGE, LINEAGE_COLORS, ORDER, PARAMS, SUBFAMILY, TUNING, ARCH, PROC, rng,
                    save_json, truth_distance)
from textfeat import human_centre, load_blocks, main_subset, source_profiles, standardise_blocks

REPS = ["semantic", "lm", "style", "combined"]
METHODS = ["average", "complete", "ward", "single"]
N_BOOT = 200
N_PERM = 2000
TRUTH = np.array([[truth_distance(a, b) for b in ORDER] for a in ORDER], float)
truth_c = squareform(TRUTH)
lineage_labels = np.array([LINEAGE[s] for s in ORDER])
n_lineages = len(set(lineage_labels))


def link(P, method):
    return linkage(P, "ward") if method == "ward" else linkage(pdist(P), method)


def clades(Z, names):
    """Set of clades (frozensets of leaf names) of a linkage matrix."""
    n = len(names)
    members = {i: frozenset([names[i]]) for i in range(n)}
    out = set()
    for k, (a, b, *_ ) in enumerate(Z):
        members[n + k] = members[int(a)] | members[int(b)]
        out.add(members[n + k])
    return out, members


def monophyly(Z, names, labels):
    cl, _ = clades(Z, names)
    res = {}
    for lab in set(labels):
        group = frozenset(n for n, l in zip(names, labels) if l == lab)
        if len(group) >= 2:
            res[lab] = group in cl
    return res


def evaluate(P, method):
    Z = link(P, method)
    coph = cophenet(Z)
    r = spearmanr(coph, truth_c).correlation
    ari = adjusted_rand_score(lineage_labels, fcluster(Z, n_lineages, "maxclust"))
    mono = monophyly(Z, ORDER, lineage_labels)
    return Z, {"coph_vs_truth_spearman": r, "ari_lineage": ari,
               "monophyletic_lineages": int(sum(mono.values())), "n_multi_member_lineages": len(mono),
               "monophyly": mono}


def mantel(D, T, n_perm=N_PERM, seed=1):
    """Spearman Mantel test between two square distance matrices (permuting rows+cols of T)."""
    obs = spearmanr(squareform(D, checks=False), squareform(T, checks=False)).correlation
    g = rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = g.permutation(len(T))
        null[i] = spearmanr(squareform(D, checks=False), squareform(T[np.ix_(p, p)], checks=False)).correlation
    return obs, float((1 + (null >= obs).sum()) / (1 + n_perm))


def cell_index(sources, domains):
    cells = {}
    for i, (s, d) in enumerate(zip(sources, domains)):
        cells.setdefault(s, {}).setdefault(d, []).append(i)
    return {s: {d: np.array(ix) for d, ix in v.items()} for s, v in cells.items()}


def boot_profiles(Y, cells, g):
    P = []
    for s in ORDER:
        means = [Y[g.choice(ix, len(ix), replace=True)].mean(0) for ix in cells[s].values()]
        P.append(np.mean(means, 0))
    return np.asarray(P)


def plot_tree(Z, support, title, path, extra_leaf=None):
    names = ORDER + ([extra_leaf] if extra_leaf else [])
    fig, ax = plt.subplots(figsize=(7.5, 9))
    R = dendrogram(Z, labels=names, orientation="left", ax=ax, color_threshold=0, above_threshold_color="#888888",
                   leaf_font_size=9)
    for lbl in ax.get_ymajorticklabels():
        name = lbl.get_text()
        lbl.set_color(LINEAGE_COLORS.get(LINEAGE.get(name, "GPT-3.x" if name == extra_leaf else "Human"), "k"))
        if name == extra_leaf:
            lbl.set_fontweight("bold")
    if support is not None:
        n = len(names)
        pos = {leaf: 5 + 10 * i for i, leaf in enumerate(R["leaves"])}
        _, members = clades(Z, names)
        for k, row in enumerate(Z):
            a, b, h = int(row[0]), int(row[1]), row[2]
            pos[n + k] = (pos[a] + pos[b]) / 2
            sup = support.get(members[n + k])
            if sup is not None and len(members[n + k]) < n:
                ax.text(h, pos[n + k], f"{100 * sup:.0f}", fontsize=7, ha="right", va="bottom",
                        color="#000" if sup >= .7 else "#999")
    handles = [plt.Line2D([], [], color=c, marker="s", ls="", label=l) for l, c in LINEAGE_COLORS.items()]
    ax.legend(handles=handles, loc="lower left", fontsize=7, frameon=False, title="true lineage", title_fontsize=7)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("UPGMA distance between source profiles")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


results = {"sensitivity": []}
profiles = {}
all_coph = {}
Y_full = {}
for short in [False, True]:
    df, blocks = load_blocks("corpus", short)
    m = main_subset(df)
    df = df[m].reset_index(drop=True)
    blocks = {k: v[m] for k, v in blocks.items()}
    Zs = standardise_blocks(blocks)
    src, dom = df["source"].to_numpy(), df["domain"].to_numpy()
    is_h = src == HUMAN
    for rep in REPS:
        Y = human_centre(Zs[rep], dom, is_h)
        P = source_profiles(Y, src, dom, ORDER)
        profiles[(rep, short)] = P
        D = squareform(pdist(P))
        mt, mp = mantel(D, TRUTH, n_perm=500)
        for method in METHODS:
            Zm, ev = evaluate(P, method)
            all_coph[(rep, short, method)] = cophenet(Zm)
            ev.pop("monophyly")
            results["sensitivity"].append({"representation": rep, "words": 20 if short else 100, "linkage": method,
                                           "mantel_rho": mt, "mantel_p": mp, **ev})
        print(rep, "short" if short else "full", "mantel", round(mt, 3), flush=True)
        if not short:
            Y_full[rep] = Y
    if not short:
        cells = cell_index(src, dom)

for (rep, short), P in profiles.items():
    np.save(PROC / f"profiles_{rep}{'_s20' if short else ''}.npy", P)

# ---- selection-corrected permutation test: max over all 32 (representation x length x linkage) configurations
keys = list(all_coph)
gnull = rng(11)
max_null = np.empty(N_PERM)
for i in range(N_PERM):
    p = gnull.permutation(len(ORDER))
    tp = squareform(TRUTH[np.ix_(p, p)])
    max_null[i] = max(spearmanr(all_coph[k], tp).correlation for k in keys)
results["max_over_configs_null_q95"] = float(np.quantile(max_null, .95))

# ---- OOD data for the GPT-4 placement
odf, oblocks = load_blocks("ood", False)
corpus_df, cblocks = load_blocks("corpus", False)
cm = main_subset(corpus_df)
Zo_all = standardise_blocks(oblocks, {k: v[cm] for k, v in cblocks.items()})
odf["domain"] = odf["src"].str.split("_").str[0]
odf["who"] = odf["src"].str.split("_", n=1).str[1]
keep = (((odf["kind"] == "orig") & odf["who"].isin(["gpt4", "human"])) |
        ((odf["kind"] == "para") & odf["who"].isin(["gpt4_para", "human_para"]))).to_numpy()
odf = odf[keep].reset_index(drop=True)


def run_main(rep, tag, title):
    """Full analysis of one configuration (UPGMA, 100-word texts): bootstrap, nulls, drivers, GPT-4 placement."""
    P = profiles[(rep, False)]
    D = squareform(pdist(P))
    Z, ev = evaluate(P, "average")
    mt, mp = mantel(D, TRUTH)
    ref_clades, _ = clades(Z, ORDER)
    g = rng(7)
    boot_counts = {c: 0 for c in ref_clades}
    lineage_groups = {lab: frozenset(n for n in ORDER if LINEAGE[n] == lab) for lab in set(lineage_labels)}
    lineage_boot = {lab: 0 for lab, grp in lineage_groups.items() if len(grp) >= 2}
    boot_coph = []
    for _ in range(N_BOOT):
        Zb = link(boot_profiles(Y_full[rep], cells, g), "average")
        cb, _ = clades(Zb, ORDER)
        for c in ref_clades:
            boot_counts[c] += c in cb
        for lab in lineage_boot:
            lineage_boot[lab] += lineage_groups[lab] in cb
        boot_coph.append(spearmanr(cophenet(Zb), truth_c).correlation)
    support = {c: v / N_BOOT for c, v in boot_counts.items()}
    plot_tree(Z, support, title, FIG / f"fig_tree_{tag}.png")
    # permutation null for this single configuration
    gn = rng(13)
    coph = cophenet(Z)
    null = np.array([spearmanr(coph, squareform(TRUTH[np.ix_(p, p)])).correlation
                     for p in (gn.permutation(len(ORDER)) for _ in range(N_PERM))])
    # drivers of the distances (machine pairs only)
    mach = [s for s in ORDER if s != HUMAN]
    pairs = []
    for a, b in itertools.combinations(mach, 2):
        sa, sb = PARAMS[a], PARAMS[b]
        pairs.append({"a": a, "b": b, "dist": D[ORDER.index(a), ORDER.index(b)],
                      "same_lineage": LINEAGE[a] == LINEAGE[b], "same_tuning": TUNING[a] == TUNING[b],
                      "same_arch": ARCH[a] == ARCH[b],
                      "dlogsize": abs(np.log10(sa) - np.log10(sb)) if sa and sb else np.nan})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(PROC / f"pair_distances_{tag}.csv", index=False)
    drivers = {}
    for col in ["same_lineage", "same_tuning", "same_arch"]:
        drivers[col] = {"mean_dist_same": pairs.loc[pairs[col], "dist"].mean(),
                        "mean_dist_diff": pairs.loc[~pairs[col], "dist"].mean(),
                        "ratio": pairs.loc[pairs[col], "dist"].mean() / pairs.loc[~pairs[col], "dist"].mean()}
    ok = pairs["dlogsize"].notna()
    drivers["spearman_dist_vs_dlogsize"] = spearmanr(pairs.loc[ok, "dist"], pairs.loc[ok, "dlogsize"]).correlation
    within = ok & pairs["same_lineage"]
    drivers["spearman_dist_vs_dlogsize_within_lineage"] = spearmanr(pairs.loc[within, "dist"],
                                                                    pairs.loc[within, "dlogsize"]).correlation
    det = {s: float(np.linalg.norm(P[ORDER.index(s)])) for s in mach}   # human profile is the origin
    nearest = {s: ORDER[[j for j in np.argsort(D[ORDER.index(s)]) if ORDER[j] != s][0]] for s in ORDER}
    # GPT-4 placement
    Zo = Zo_all[rep][keep]
    Yo = human_centre(Zo, odf["domain"].to_numpy(), (odf["who"] == "human").to_numpy())
    placement = {}
    for who in ["gpt4", "gpt4_para", "human_para"]:
        msk = (odf["who"] == who).to_numpy()
        prof = np.mean([Yo[msk & (odf["domain"] == d).to_numpy()].mean(0) for d in odf.loc[msk, "domain"].unique()], 0)
        d = np.linalg.norm(P - prof, axis=1)
        order = np.argsort(d)
        placement[who] = {"nearest": [(ORDER[i], float(d[i])) for i in order[:5]],
                          "dist_to_human": float(d[ORDER.index(HUMAN)]),
                          "rank_of_human": int(np.where(order == ORDER.index(HUMAN))[0][0]) + 1,
                          "norm": float(np.linalg.norm(prof))}
        if who == "gpt4":
            Zg = linkage(pdist(np.vstack([P, prof])), "average")
            plot_tree(Zg, None, f"Placement of unseen GPT-4 texts ({rep} features)", FIG / f"fig_tree_gpt4_{tag}.png",
                      extra_leaf="GPT-4 (unseen)")
    return {**{k: v for k, v in ev.items() if k != "monophyly"},
            "monophyly": {k: bool(v) for k, v in ev["monophyly"].items()},
            "mantel_rho": mt, "mantel_p": mp,
            "coph_null_mean": float(null.mean()), "coph_null_q95": float(np.quantile(null, .95)),
            "coph_perm_p": float((1 + (null >= ev["coph_vs_truth_spearman"]).sum()) / (1 + N_PERM)),
            "coph_perm_p_selection_corrected": float((1 + (max_null >= ev["coph_vs_truth_spearman"]).sum()) / (1 + N_PERM)),
            "bootstrap_coph_mean": float(np.mean(boot_coph)), "bootstrap_coph_q05": float(np.quantile(boot_coph, .05)),
            "bootstrap_coph_q95": float(np.quantile(boot_coph, .95)),
            "lineage_bootstrap_support": {k: v / N_BOOT for k, v in lineage_boot.items()},
            "clade_support": sorted([[sorted(c), v] for c, v in support.items() if 1 < len(c) < len(ORDER)],
                                    key=lambda t: -t[1]),
            "drivers": drivers, "detectability": det, "nearest_neighbour": nearest, "gpt4_placement": placement,
            "leaf_order": [ORDER[i] for i in dendrogram(Z, no_plot=True)["leaves"]]}


results["main"] = run_main("combined", "main", "Main analysis planned in advance: combined features, UPGMA\nnumbers = bootstrap support (%)")
results["semantic"] = run_main("semantic", "semantic", "Semantic embeddings only, UPGMA\nnumbers = bootstrap support (%)")
results["style"] = run_main("style", "style", "Stylometry only, UPGMA\nnumbers = bootstrap support (%)")
save_json(results, "03_phylogeny.json")
sens = pd.DataFrame(results["sensitivity"])
sens.to_csv(PROC / "phylogeny_sensitivity.csv", index=False)
print(sens.pivot_table(index=["representation", "words"], columns="linkage", values="coph_vs_truth_spearman").round(2))
print("max-over-configs null q95:", round(results["max_over_configs_null_q95"], 3))
for k in ["main", "semantic", "style"]:
    r = results[k]
    print(k, {x: r[x] for x in ["coph_vs_truth_spearman", "coph_perm_p", "coph_perm_p_selection_corrected", "mantel_rho",
                               "mantel_p", "ari_lineage", "monophyly", "lineage_bootstrap_support"]})
    print("   drivers", r["drivers"])
    print("   gpt4", r["gpt4_placement"])

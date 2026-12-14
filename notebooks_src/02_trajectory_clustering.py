# %% [markdown]
# # 02 · Growth-trajectory clustering (RQ1) and gold layer
#
# **RQ1.** Are there distinct land-value growth trajectories among Vancouver properties between 2006 and 2026, and what
# do the high-growth groups have in common (zoning, building age, land share, tenure)?
#
# Steps, all on Spark unless stated:
#
# 1. Build a **constant panel**: properties with a positive land value in all 21 years.
# 2. Compute **trajectory features** with window functions and conditional aggregation.
# 3. Train **K-means (Spark MLlib)** for k = 2..8, separately for LAND and STRATA, on an 80/20 train/test split.
# 4. Evaluate: silhouette (train and held-out test), stability across seeds (adjusted Rand index), and a growth-tercile
#    baseline.
# 5. Profile the clusters and test whether they differ in zoning, age, land share and neighbourhood.
# 6. Write the **gold star schema** with the cluster label.

# %%
import json, math, os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import Window, functions as F

LAKEHOUSE = "/lakehouse/default"
OUT = LAKEHOUSE + "/Files/d2/results/02_trajectory_clustering"
os.makedirs(OUT, exist_ok=True)

TBL_SILVER = "silver_property_year"
Y0, Y_PEAK, Y_TROUGH, Y1 = 2006, 2017, 2020, 2026
YEARS = list(range(Y0, Y1 + 1))
SEGMENTS = ["LAND", "STRATA"]
FEATURES = ["g_boom", "drop_17_20", "g_recovery", "volatility", "peak_year"]
K_RANGE = list(range(2, 9))
SEEDS = [42, 7, 2026, 1234, 99]          # first seed is the reference model
MAX_YEARLY_RATIO = 3                     # a land value that more than triples, or falls below a third, in one year
MIN_ARI, MIN_CLUSTER_SHARE = 0.90, 0.03  # admissibility rules for choosing k
K_OVERRIDE = {}                          # e.g. {"LAND": 4} to force a choice; empty = use the rule

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
SEG_COLOR = {"LAND": "#2a78d6", "STRATA": "#eb6834"}
results = {"run_at": datetime.now(timezone.utc).isoformat(), "spark_version": spark.version,
           "features": FEATURES, "seeds": SEEDS}


def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.show()


def save_csv(pdf, name):
    pdf.to_csv(f"{OUT}/{name}.csv", index=False)
    return pdf

# %% [markdown]
# ## 1. Constant panel and trajectory features
#
# New condos enter the roll every year, so medians over all properties mix old and new stock. We therefore follow the
# **same properties** over the whole period. Each history is expressed relative to its own 2006 value (in logs), so the
# model compares shapes of growth, not price levels.
#
# | Feature | Definition |
# |---|---|
# | `g_boom` | mean annual log growth, 2006 to 2017 |
# | `drop_17_20` | log change from 2017 to 2020 (the correction after the peak) |
# | `g_recovery` | mean annual log growth, 2020 to 2026 |
# | `volatility` | standard deviation of the 20 annual log returns |
# | `peak_year` | year of the highest land value |
#
# `cagr` (compound annual growth rate 2006 to 2026) is kept out of the model and used for the baseline and for naming
# clusters.

# %%
silver = spark.table(TBL_SILVER).filter("legal_type IN ('LAND', 'STRATA')")
w = Window.partitionBy("folio").orderBy("report_year")

hist = (silver.filter("has_land_value")
    .withColumn("log_v", F.log("current_land_value"))
    .withColumn("log_ret", F.col("log_v") - F.lag("log_v").over(w))
    # Integer comparison (no logs), so the rule is exact and reproducible in any engine.
    .withColumn("jump", ((F.col("current_land_value") > MAX_YEARLY_RATIO * F.lag("current_land_value").over(w))
                         | (MAX_YEARLY_RATIO * F.col("current_land_value") < F.lag("current_land_value").over(w))).cast("int")))


def at(year, col):
    """Value of `col` in a given year, inside a per-property aggregation."""
    return F.max(F.when(F.col("report_year") == year, F.col(col)))


per_property = hist.groupBy("folio").agg(
    F.count("*").alias("n_years"),
    F.countDistinct("legal_type").alias("n_types"),
    F.first("legal_type").alias("legal_type"),
    *[at(y, "log_v").alias(f"lv_{y}") for y in YEARS],
    F.stddev_samp("log_ret").alias("volatility"),
    F.coalesce(F.sum("jump"), F.lit(0)).alias("n_jumps"),
    F.max_by("report_year", "current_land_value").cast("double").alias("peak_year"),
    at(Y1, "neighbourhood_code").alias("neighbourhood_code"),
    at(Y0, "zoning_classification").alias("zoning_class_legacy"),
    at(Y0, "zoning_district").alias("zoning_district_legacy"),
    at(Y1, "zoning_classification").alias("zoning_class_2026"),
    at(Y1, "year_built").alias("year_built"),
    at(Y0, "land_share").alias("land_share_2006"),
    at(Y1, "land_share").alias("land_share_2026"),
    at(Y0, "current_land_value").alias("land_value_2006"),
    at(Y1, "current_land_value").alias("land_value_2026"),
).cache()

complete = per_property.filter((F.col("n_years") == len(YEARS)) & (F.col("n_types") == 1))
panel = complete.filter(F.col("n_jumps") == 0)

features = (panel
    .withColumn("g_boom", (F.col(f"lv_{Y_PEAK}") - F.col(f"lv_{Y0}")) / (Y_PEAK - Y0))
    .withColumn("drop_17_20", F.col(f"lv_{Y_TROUGH}") - F.col(f"lv_{Y_PEAK}"))
    .withColumn("g_recovery", (F.col(f"lv_{Y1}") - F.col(f"lv_{Y_TROUGH}")) / (Y1 - Y_TROUGH))
    .withColumn("cagr", F.exp((F.col(f"lv_{Y1}") - F.col(f"lv_{Y0}")) / (Y1 - Y0)) - 1)
    .withColumn("building_age_2026", F.lit(Y1) - F.col("year_built"))
    .select("folio", "legal_type", *FEATURES, "cagr", "neighbourhood_code", "zoning_class_legacy",
            "zoning_district_legacy", "zoning_class_2026", "year_built", "building_age_2026",
            "land_share_2006", "land_share_2026", "land_value_2006", "land_value_2026",
            *[(F.col(f"lv_{y}") - F.col(f"lv_{Y0}")).alias(f"li_{y}") for y in YEARS])
    # Deterministic 80/20 split by hashing the property id: reproducible on any cluster layout.
    .withColumn("is_test", (F.abs(F.xxhash64("folio")) % 100) >= 80)
    .cache())

funnel = (per_property.groupBy("legal_type").agg(F.count("*").alias("properties_with_any_value"))
    .join(complete.groupBy("legal_type").agg(F.count("*").alias("complete_21_years")), "legal_type")
    .join(features.groupBy("legal_type").agg(
        F.count("*").alias("panel"),
        F.sum(F.col("is_test").cast("int")).alias("test")), "legal_type")
    .orderBy("legal_type"))
funnel_pdf = funnel.toPandas()
funnel_pdf["removed_as_outliers"] = funnel_pdf["complete_21_years"] - funnel_pdf["panel"]
funnel_pdf["train"] = funnel_pdf["panel"] - funnel_pdf["test"]
save_csv(funnel_pdf, "panel_funnel")
print(funnel_pdf.to_string(index=False))
results["panel_funnel"] = funnel_pdf.to_dict("records")

features.select("folio", "legal_type", *FEATURES, "cagr").show(5, truncate=False)
feature_summary = features.groupBy("legal_type").agg(
    *[F.round(F.avg(c), 4).alias(f"mean_{c}") for c in FEATURES + ["cagr"]],
    *[F.round(F.percentile_approx(c, 0.5, 10000), 4).alias(f"median_{c}") for c in ["cagr"]]).orderBy("legal_type")
feature_summary.show(truncate=False)
save_csv(feature_summary.toPandas(), "feature_summary")

# %% [markdown]
# ## 2. K-means for k = 2..8, per segment
#
# Features are standardized with statistics from the **training** split only. K-means depends on its random start, so
# every k is trained with five seeds and the model with the lowest within-cluster cost is the reference. For every k
# we record the silhouette on the training and the held-out test split, the cost, the size of the smallest cluster,
# and the adjusted Rand index (ARI) between the reference model and the models from the other four seeds.

# %%
evaluator = ClusteringEvaluator(featuresCol="x", predictionCol="cluster_raw", metricName="silhouette")


def adjusted_rand(counts):
    """ARI from a contingency table (numpy array)."""
    n = counts.sum()
    s_ij = comb(counts, 2).sum()
    s_a, s_b = comb(counts.sum(axis=1), 2).sum(), comb(counts.sum(axis=0), 2).sum()
    expected, maximum = s_a * s_b / comb(n, 2), (s_a + s_b) / 2
    return float((s_ij - expected) / (maximum - expected)) if maximum != expected else 1.0


def fit(df, k, seed, pred="cluster_raw"):
    return KMeans(k=k, seed=seed, maxIter=50, featuresCol="x", predictionCol=pred).fit(df)


prepared, k_rows, best_seeds = {}, [], {}
for seg in SEGMENTS:
    seg_df = features.filter(F.col("legal_type") == seg)
    assembled = VectorAssembler(inputCols=FEATURES, outputCol="raw").transform(seg_df)
    scaler = StandardScaler(inputCol="raw", outputCol="x", withMean=True, withStd=True).fit(
        assembled.filter("NOT is_test"))
    scaled = scaler.transform(assembled).select("folio", "is_test", "cagr", "x").cache()
    train, test = scaled.filter("NOT is_test").cache(), scaled.filter("is_test").cache()
    n_train = train.count()
    prepared[seg] = {"scaled": scaled, "train": train, "test": test, "scaler": scaler}

    for k in K_RANGE:
        # K-means depends on its random start, so train one model per seed and keep the lowest-cost one.
        models = {seed: fit(train, k, seed) for seed in SEEDS}
        costs = {seed: m.summary.trainingCost for seed, m in models.items()}
        best_seed = min(costs, key=costs.get)
        best_seeds[(seg, k)] = best_seed
        ref = models[best_seed]
        pred_train, pred_test = ref.transform(train), ref.transform(test).cache()
        sizes = [r["count"] for r in pred_train.groupBy("cluster_raw").count().collect()]
        aris = []
        for seed in [s for s in SEEDS if s != best_seed]:
            other = models[seed].copy().setPredictionCol("cluster_other")
            ct = other.transform(pred_test).groupBy("cluster_raw", "cluster_other").count().collect()
            table = np.zeros((k, k))
            for r in ct:
                table[r["cluster_raw"], r["cluster_other"]] = r["count"]
            aris.append(adjusted_rand(table))
        row = {"segment": seg, "k": k, "best_seed": best_seed,
               "silhouette_train": evaluator.evaluate(pred_train),
               "silhouette_test": evaluator.evaluate(pred_test),
               "cost": costs[best_seed], "cost_worst_seed": max(costs.values()),
               "min_cluster_share": min(sizes) / n_train,
               "ari_median": float(np.median(aris)),
               "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris))}
        k_rows.append(row)
        pred_test.unpersist()
        print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items()})

k_pdf = save_csv(pd.DataFrame(k_rows), "k_selection")

# %% [markdown]
# ### Choosing k
#
# The rule uses only the selection metrics, not the cluster profiles: among the values of k whose solution is
# **stable** (median ARI of at least 0.90, so most restarts reach the same partition) and has **no tiny cluster**
# (smallest cluster at least 3% of the training set), take the one with the highest **test** silhouette. If no k is
# admissible, take the most stable one.

# %%
chosen = {}
for seg in SEGMENTS:
    seg_k = k_pdf[k_pdf.segment == seg]
    cand = seg_k[(seg_k.ari_median >= MIN_ARI) & (seg_k.min_cluster_share >= MIN_CLUSTER_SHARE)]
    if cand.empty:
        rule_k = int(seg_k.sort_values("ari_median", ascending=False).iloc[0]["k"])
    else:
        rule_k = int(cand.sort_values("silhouette_test", ascending=False).iloc[0]["k"])
    chosen[seg] = int(K_OVERRIDE.get(seg, rule_k))
    print(f"{seg}: rule selects k = {rule_k}; using k = {chosen[seg]}")
results["k_chosen"] = chosen
results["k_override"] = K_OVERRIDE

# %% [markdown]
# ## 3. Final models, baseline and labels
#
# The baseline splits each segment into three equal groups by total growth (CAGR terciles, cut-offs from the training
# split). Both labelings are scored on the **test** split with the same silhouette, and by how much of the variance of
# the full 20-year indexed trajectory they explain (R²).

# %%
labelled_parts, final_rows = [], []
for seg in SEGMENTS:
    p, k = prepared[seg], chosen[seg]
    model = fit(p["train"], k, best_seeds[(seg, k)])
    pred = model.transform(p["scaled"])

    # Relabel clusters 1..k in ascending order of mean growth, so cluster ids are comparable across runs.
    order = [r["cluster_raw"] for r in pred.groupBy("cluster_raw").agg(F.avg("cagr").alias("m")).orderBy("m").collect()]
    mapping = F.create_map(*[F.lit(v) for pair in [(raw, i + 1) for i, raw in enumerate(order)] for v in pair])
    q1, q2 = p["train"].approxQuantile("cagr", [1 / 3, 2 / 3], 0.0005)
    pred = (pred.withColumn("cluster", mapping[F.col("cluster_raw")])
                .withColumn("tercile", F.when(F.col("cagr") <= q1, 0).when(F.col("cagr") <= q2, 1).otherwise(2)))

    test_pred = pred.filter("is_test")
    sil_kmeans = evaluator.evaluate(test_pred)
    sil_tercile = ClusteringEvaluator(featuresCol="x", predictionCol="tercile").evaluate(test_pred)
    final_rows.append({"segment": seg, "k": k, "silhouette_test_kmeans": sil_kmeans,
                       "silhouette_test_terciles": sil_tercile, "tercile_cut_1": q1, "tercile_cut_2": q2})
    labelled_parts.append(pred.select("folio", "cluster", "tercile"))

labels = labelled_parts[0].unionByName(labelled_parts[1])
labelled = features.join(labels, "folio").cache()
print("labelled properties:", f"{labelled.count():,}")

# The labelled panel is small (one row per property), so statistics and plots are done on the driver.
pdf = labelled.toPandas()
LI = [f"li_{y}" for y in YEARS[1:]]


def r2_trajectory(df, label):
    """Share of the variance of the indexed 20-year trajectory explained by a labeling."""
    x = df[LI].to_numpy()
    sst = ((x - x.mean(axis=0)) ** 2).sum()
    ssw = sum(((g[LI].to_numpy() - g[LI].to_numpy().mean(axis=0)) ** 2).sum() for _, g in df.groupby(label))
    return float(1 - ssw / sst)


for row in final_rows:
    t = pdf[(pdf.legal_type == row["segment"]) & pdf.is_test]
    row["r2_trajectory_kmeans"] = r2_trajectory(t, "cluster")
    row["r2_trajectory_terciles"] = r2_trajectory(t, "tercile")
    row["n_test"] = len(t)
final_pdf = save_csv(pd.DataFrame(final_rows), "model_vs_baseline")
print(final_pdf.round(4).to_string(index=False))
results["model_vs_baseline"] = final_pdf.to_dict("records")

# %% [markdown]
# ## 4. Cluster profiles

# %%
profile_rows, traj_rows = [], []
for seg in SEGMENTS:
    d = pdf[pdf.legal_type == seg]
    for c, g in d.groupby("cluster"):
        profile_rows.append({
            "segment": seg, "cluster": int(c), "properties": len(g), "share": len(g) / len(d),
            "median_cagr": g.cagr.median(), "p25_cagr": g.cagr.quantile(.25), "p75_cagr": g.cagr.quantile(.75),
            "value_multiple_2026": float(np.exp(g[f"li_{Y1}"].median())),
            **{f"mean_{f}": g[f].mean() for f in FEATURES},
            "median_building_age": g.building_age_2026.median(),
            "median_land_share_2006": g.land_share_2006.median(),
            "median_land_value_2006": g.land_value_2006.median(),
            "top_zoning_legacy": g.zoning_class_legacy.fillna("Unknown").value_counts().index[0],
            "top_zoning_share": g.zoning_class_legacy.fillna("Unknown").value_counts(normalize=True).iloc[0],
            "top_neighbourhood": g.neighbourhood_code.value_counts().index[0],
        })
        for y in YEARS:
            traj_rows.append({"segment": seg, "cluster": int(c), "year": y,
                              "median_index": float(np.exp(g[f"li_{y}"].median())),
                              "p25_index": float(np.exp(g[f"li_{y}"].quantile(.25))),
                              "p75_index": float(np.exp(g[f"li_{y}"].quantile(.75)))})
profiles = save_csv(pd.DataFrame(profile_rows), "cluster_profiles")
trajectories = save_csv(pd.DataFrame(traj_rows), "cluster_trajectories")
pd.set_option("display.width", 250)
print(profiles.round(4).to_string(index=False))

# %% [markdown]
# ### Do the clusters differ in their attributes?
#
# Chi-square tests for categorical attributes (effect size: Cramér's V) and Kruskal-Wallis tests for numeric ones
# (effect size: epsilon squared). With this many properties almost any difference is statistically significant, so the
# **effect size** is what we interpret. p-values are Bonferroni-corrected for the number of tests.

# %%
CATEGORICAL = ["zoning_class_legacy", "neighbourhood_code"]
NUMERIC = ["building_age_2026", "land_share_2006", "land_value_2006"]
test_rows = []
for seg in SEGMENTS:
    d = pdf[pdf.legal_type == seg]
    for col in CATEGORICAL:
        ct = pd.crosstab(d[col].fillna("Unknown"), d["cluster"])
        ct = ct[ct.sum(axis=1) >= 30]                      # drop very rare categories
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = math.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        test_rows.append({"segment": seg, "attribute": col, "test": "chi-square", "statistic": chi2,
                          "p_value": p, "effect_size": v, "effect_measure": "Cramer's V", "n": int(ct.values.sum())})
    for col in NUMERIC:
        groups = [g[col].dropna().to_numpy() for _, g in d.groupby("cluster")]
        h, p = stats.kruskal(*groups)
        n, k = sum(len(g) for g in groups), len(groups)
        test_rows.append({"segment": seg, "attribute": col, "test": "Kruskal-Wallis", "statistic": h,
                          "p_value": p, "effect_size": (h - k + 1) / (n - k), "effect_measure": "epsilon squared",
                          "n": n})
tests = pd.DataFrame(test_rows)
tests["p_bonferroni"] = (tests["p_value"] * len(tests)).clip(upper=1.0)
save_csv(tests, "attribute_tests")
print(tests.round(4).to_string(index=False))

zoning_comp = (pdf.assign(zoning=pdf.zoning_class_legacy.fillna("Unknown"))
    .groupby(["legal_type", "cluster", "zoning"]).size().rename("properties").reset_index())
zoning_comp["share"] = zoning_comp["properties"] / zoning_comp.groupby(["legal_type", "cluster"])["properties"].transform("sum")
save_csv(zoning_comp, "zoning_by_cluster")

# Neighbourhood view: median growth and share of the highest-growth cluster, per segment.
top_cluster = pdf.groupby("legal_type")["cluster"].transform("max")
nbhd = (pdf.assign(in_top_cluster=(pdf.cluster == top_cluster))
    .groupby(["legal_type", "neighbourhood_code"])
    .agg(properties=("folio", "size"), median_cagr=("cagr", "median"), share_top_cluster=("in_top_cluster", "mean"))
    .reset_index())
save_csv(nbhd, "neighbourhood_growth")

# %% [markdown]
# ### H2: are the fastest-growing properties mostly LAND in residential zones with a high land share?

# %%
cut = pdf.cagr.quantile(0.75)
top = pdf[pdf.cagr >= cut]
h2 = {
    "top_quartile_cagr_cutoff": float(cut),
    "median_cagr": {s: float(pdf[pdf.legal_type == s].cagr.median()) for s in SEGMENTS},
    "panel_share_land": float((pdf.legal_type == "LAND").mean()),
    "top_quartile_share_land": float((top.legal_type == "LAND").mean()),
    "top_quartile_zoning": top.zoning_class_legacy.fillna("Unknown").value_counts(normalize=True).round(4).head(6).to_dict(),
    "panel_zoning": pdf.zoning_class_legacy.fillna("Unknown").value_counts(normalize=True).round(4).head(6).to_dict(),
    "median_land_share_2006_top_quartile": float(top.land_share_2006.median()),
    "median_land_share_2006_rest": float(pdf[pdf.cagr < cut].land_share_2006.median()),
}
results["h2"] = h2
print(json.dumps(h2, indent=2))
by_zone = (pdf.assign(zoning=pdf.zoning_class_legacy.fillna("Unknown"))
    .groupby(["legal_type", "zoning"]).agg(properties=("folio", "size"), median_cagr=("cagr", "median"),
                                            median_land_share_2006=("land_share_2006", "median")).reset_index())
by_zone = save_csv(by_zone[by_zone.properties >= 200].sort_values(["legal_type", "median_cagr"], ascending=[True, False]),
                   "growth_by_zoning")
print(by_zone.round(4).to_string(index=False))

# %% [markdown]
# ## 5. Visualizations

# %%
# Figure 4: model selection. Silhouette on held-out data and stability, by k.
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
for seg in SEGMENTS:
    d = k_pdf[k_pdf.segment == seg]
    base = final_pdf[final_pdf.segment == seg].iloc[0]
    axes[0].plot(d.k, d.silhouette_test, marker="o", color=SEG_COLOR[seg], lw=2, label=f"{seg} K-means")
    axes[0].axhline(base.silhouette_test_terciles, color=SEG_COLOR[seg], ls="--", lw=1.2,
                    label=f"{seg} tercile baseline")
    sel = d[d.k == chosen[seg]].iloc[0]
    axes[0].scatter([sel.k], [sel.silhouette_test], s=140, facecolors="none", edgecolors="black", zorder=5)
    axes[1].plot(d.k, d.ari_median, marker="o", color=SEG_COLOR[seg], lw=2, label=f"{seg}, median")
    axes[1].plot(d.k, d.ari_min, marker=".", color=SEG_COLOR[seg], lw=1, ls="--", label=f"{seg}, worst seed")
axes[0].set_xlabel("Number of clusters k"); axes[0].set_ylabel("Silhouette (test split)")
axes[0].set_title("Separation (circle = chosen k)", loc="left", fontsize=11)
axes[1].axhline(MIN_ARI, color="#444", ls=":", lw=1)
axes[1].set_xlabel("Number of clusters k"); axes[1].set_ylabel("ARI against the reference model")
axes[1].set_title("Stability across seeds (dotted = 0.90)", loc="left", fontsize=11)
axes[1].set_ylim(0, 1.05)
for ax in axes:
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
save_fig(fig, "fig4_k_selection")

# %%
# Figure 5: the growth trajectory of each cluster (median land value, 2006 = 1).
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
for ax, seg in zip(axes, SEGMENTS):
    prof = profiles[profiles.segment == seg]
    for _, pr in prof.iterrows():
        t = trajectories[(trajectories.segment == seg) & (trajectories.cluster == pr.cluster)]
        color = PALETTE[int(pr.cluster) - 1]
        ax.plot(t.year, t.median_index, color=color, lw=2.2,
                label=f"C{int(pr.cluster)}: {pr.share:.0%} of properties, {pr.median_cagr:.1%}/yr")
        ax.fill_between(t.year, t.p25_index, t.p75_index, color=color, alpha=0.12, lw=0)
    ax.axvline(Y_PEAK, color="#444", lw=0.8, ls=":")
    ax.set_title(f"{seg} (k = {chosen[seg]})", loc="left", fontsize=11)
    ax.set_xticks(YEARS[::4])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
axes[0].set_ylabel("Land value (2006 = 1), median and IQR")
fig.tight_layout()
save_fig(fig, "fig5_cluster_trajectories")

# %%
# Figure 6: zoning mix of each cluster (zoning as recorded in the 2006-2020 files).
main_zones = pdf.zoning_class_legacy.fillna("Unknown").value_counts().head(6).index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), sharex=True)
for ax, seg in zip(axes, SEGMENTS):
    d = zoning_comp[zoning_comp.legal_type == seg].copy()
    d["zoning"] = d["zoning"].where(d["zoning"].isin(main_zones), "Other")
    piv = d.groupby(["cluster", "zoning"])["share"].sum().unstack(fill_value=0)
    piv = piv[[z for z in main_zones + ["Other"] if z in piv.columns]]
    left = np.zeros(len(piv))
    for i, z in enumerate(piv.columns):
        ax.barh([f"C{c}" for c in piv.index], piv[z], left=left, color=PALETTE[i % len(PALETTE)],
                edgecolor="white", lw=0.6, label=z)
        left += piv[z].to_numpy()
    ax.set_title(seg, loc="left", fontsize=11); ax.set_xlim(0, 1); ax.invert_yaxis()
    ax.set_xlabel("Share of the cluster's properties")
handles, labs = axes[0].get_legend_handles_labels()
h2_, l2_ = axes[1].get_legend_handles_labels()
uniq = dict(zip(labs + l2_, handles + h2_))
fig.legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
save_fig(fig, "fig6_zoning_by_cluster")

# %%
# Figure 7: distribution of total growth by tenure.
fig, ax = plt.subplots(figsize=(7.2, 3.4))
bins = np.linspace(pdf.cagr.quantile(0.002), pdf.cagr.quantile(0.998), 70)
for seg in SEGMENTS:
    d = pdf[pdf.legal_type == seg].cagr
    ax.hist(d, bins=bins, color=SEG_COLOR[seg], alpha=0.55, density=True,
            label=f"{seg}: median {d.median():.1%}/yr")
    ax.axvline(d.median(), color=SEG_COLOR[seg], lw=1.5)
ax.set_xlabel("Land-value CAGR, 2006 to 2026"); ax.set_ylabel("Density")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("Growth of the same properties over 20 years, by tenure", loc="left", fontsize=11)
ax.legend(frameon=False)
save_fig(fig, "fig7_cagr_by_tenure")

# %% [markdown]
# ## 6. Gold layer: star schema
#
# `gold_fact_property_year` (one row per property per year) with four dimensions, plus `gold_dim_property`, which
# carries the trajectory features and the cluster label. Power BI can read these tables through the lakehouse SQL
# endpoint.

# %%
silver_all = spark.table(TBL_SILVER)

dim_year = (silver_all.select(F.col("report_year").alias("year")).distinct()
    .withColumn("period", F.when(F.col("year") <= Y_PEAK, "2006-2017 boom")
                           .when(F.col("year") <= Y_TROUGH, "2018-2020 correction")
                           .otherwise("2021-2026 recovery")))
dim_legal_type = spark.createDataFrame(
    [("LAND", "Land parcel (houses, lots, whole buildings)"), ("STRATA", "Strata lot (condominium unit)"),
     ("OTHER", "Other legal type")], ["legal_type", "description"])
dim_neighbourhood = (silver_all.filter(F.col("report_year") == Y1).groupBy("neighbourhood_code")
    .agg(F.count("*").alias("properties_2026")))
zoning_pairs = silver_all.select("zoning_district", "zoning_classification").distinct()
dim_zoning = zoning_pairs.withColumn(
    "zoning_key", F.dense_rank().over(Window.orderBy(F.col("zoning_district").asc_nulls_first(),
                                                     F.col("zoning_classification").asc_nulls_first())))
dim_property = (per_property.select("folio", "legal_type", "n_years")
    .join(labelled.select("folio", *FEATURES, "cagr", "cluster", "tercile", "is_test", "neighbourhood_code",
                          "zoning_class_legacy", "year_built", "land_share_2006"), "folio", "left")
    .withColumn("in_panel", F.col("cluster").isNotNull()))

base_value = (silver_all.filter((F.col("report_year") == Y0) & F.col("has_land_value"))
    .select("folio", F.col("current_land_value").alias("land_value_2006")))
fact = (silver_all
    .join(dim_zoning, (silver_all.zoning_district.eqNullSafe(dim_zoning.zoning_district))
          & (silver_all.zoning_classification.eqNullSafe(dim_zoning.zoning_classification)), "left")
    .join(base_value, "folio", "left")
    .join(labelled.select("folio", "cluster"), "folio", "left")
    .select("folio", F.col("report_year").alias("year"), "legal_type", "neighbourhood_code", "zoning_key",
            "current_land_value", "current_improvement_value", "total_value", "land_share", "tax_levy",
            F.when(F.col("has_land_value"), F.col("current_land_value") / F.col("land_value_2006")).alias("land_index_2006"),
            "cluster"))

gold = {"gold_dim_year": dim_year, "gold_dim_legal_type": dim_legal_type,
        "gold_dim_neighbourhood": dim_neighbourhood, "gold_dim_zoning": dim_zoning,
        "gold_dim_property": dim_property, "gold_fact_property_year": fact}
results["gold_tables"] = {}
for name, df in gold.items():
    spark.sql(f"DROP TABLE IF EXISTS {name}")
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(name)
    results["gold_tables"][name] = spark.table(name).count()
    print(f"{name:28s} {results['gold_tables'][name]:>12,} rows")

# %%
results["k_selection"] = k_pdf.to_dict("records")
results["cluster_profiles"] = profiles.to_dict("records")
results["attribute_tests"] = tests.to_dict("records")
with open(f"{OUT}/results.json", "w") as fh:
    json.dump(results, fh, indent=2, default=str)
print("done")

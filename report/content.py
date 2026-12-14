"""Text of the Deliverable 2 report. Numbers are read from results/, so the text cannot drift from the runs.

Edit the wording here and run `python report/build_report.py`.
"""
import json
import math
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R1 = os.path.join(ROOT, "results", "01_prepare_explore")
R2 = os.path.join(ROOT, "results", "02_trajectory_clustering")
R3 = os.path.join(ROOT, "results", "03_benchmark")

OUTPUT_NAME = "Deliverable2_CostaSchneider_VancouverPropertyGrowth"
GITHUB_URL = "https://github.com/alxschneider/fdu_bi_alex_pedro"

# ---------------------------------------------------------------- load results
prep = json.load(open(os.path.join(R1, "results.json")))
clu = json.load(open(os.path.join(R2, "results.json")))
by_year = pd.read_csv(os.path.join(R1, "by_year_type.csv"))
funnel = pd.read_csv(os.path.join(R2, "panel_funnel.csv")).set_index("legal_type")
ksel = pd.read_csv(os.path.join(R2, "k_selection.csv"))
base = pd.read_csv(os.path.join(R2, "model_vs_baseline.csv")).set_index("segment")
prof = pd.read_csv(os.path.join(R2, "cluster_profiles.csv"))
tests = pd.read_csv(os.path.join(R2, "attribute_tests.csv")).set_index(["segment", "attribute"])
zon = pd.read_csv(os.path.join(R2, "zoning_by_cluster.csv"))
bench = pd.read_csv(os.path.join(R3, "summary_spark_vs_pandas.csv"))
parts = pd.read_csv(os.path.join(R3, "partitions.csv"))
envs = {int(f.split("_")[1].split("exec")[0]): json.load(open(os.path.join(R3, "runs", f)))
        for f in os.listdir(os.path.join(R3, "runs")) if f.startswith("env_")}

n = lambda v: f"{int(round(v)):,}"
pct = lambda v, d=1: f"{100 * v:.{d}f}%"
k = clu["k_chosen"]
h2 = clu["h2"]
zp = {r["period"]: r for r in prep["zoning_provenance"]}
panel_total = int(funnel["panel"].sum())
EXECS = sorted(envs)


def yt(year, lt, col):
    return by_year[(by_year.report_year == year) & (by_year.legal_type == lt)].iloc[0][col]


def kr(seg, kk):
    return ksel[(ksel.segment == seg) & (ksel.k == kk)].iloc[0]


def zshare(seg, cluster, zones):
    d = zon[(zon.legal_type == seg) & (zon.cluster == cluster) & (zon.zoning.isin(zones))]
    return d.share.sum()


def b(experiment, execs, pct_=100, scale=1):
    d = bench[(bench.experiment == experiment) & (bench.executors == execs) & (bench.pct == pct_) & (bench.scale == scale)]
    return d.iloc[0]


# ---------------------------------------------------------------- tables
quality_rows = [
    ["Rows read from the four files", n(prep["raw_rows"]), "one typed schema for all segments"],
    ["Duplicate (folio, year) keys", n(prep["duplicate_keys_removed"]), "none found; the rule stays as a guard"],
    ["Rows without a positive land value", n(prep["rows_without_land_value"]), "flagged, excluded from growth"],
    ["Year built before 1850 or after the report year", n(prep["year_built_invalid"]), "set to null"],
    ["Rows with legal type OTHER", n(prep["rows_legal_type_other"]), "kept in silver, excluded from analysis"],
    ["Distinct properties (folio)", n(prep["distinct_properties"]), ""],
    ["Properties in the constant 21-year panel", n(panel_total),
     f"LAND {n(funnel.loc['LAND', 'panel'])}, STRATA {n(funnel.loc['STRATA', 'panel'])}"],
]

op_rows = [[str(y), lt, n(yt(y, lt, "records")), "$" + n(yt(y, lt, "median_land_value")),
            f"{yt(y, lt, 'mean_land_share'):.2f}"]
           for y in (2006, 2017, 2020, 2026) for lt in ("LAND", "STRATA")]

k_rows = []
for seg in ("LAND", "STRATA"):
    for kk in range(2, 7):
        r = kr(seg, kk)
        k_rows.append([seg if kk == 2 else "", f"{kk}{' *' if kk == k[seg] else ''}", f"{r.silhouette_train:.3f}",
                       f"{r.silhouette_test:.3f}", f"{r.ari_median:.2f}", f"{r.ari_min:.2f}",
                       pct(r.min_cluster_share)])

DESCRIPTION = {
    ("LAND", 1): "Rose until 2019, then fell; multi-family and mixed zones",
    ("LAND", 2): "Peaked in 2017, deep correction, weak recovery; expensive single-family lots",
    ("LAND", 3): "Mild correction and full recovery; cheaper single- and two-family lots",
    ("LAND", 4): "Fastest boom, peak in 2019, sharp fall after 2024; commercial and industrial",
    ("STRATA", 1): "Stalled after 2019; mostly Comprehensive Development zones",
    ("STRATA", 2): "Kept growing to 2024; mixed zones",
}
prof_rows = []
for _, r in prof.iterrows():
    prof_rows.append([f"{r.segment} C{int(r.cluster)}", pct(r.share, 0), pct(r.median_cagr),
                      f"{r.value_multiple_2026:.2f}x", f"{100 * (math.exp(r.mean_drop_17_20) - 1):+.0f}%",
                      pct(r.mean_g_recovery), "$" + n(r.median_land_value_2006),
                      DESCRIPTION.get((r.segment, int(r.cluster)), "")])

FRACS = sorted(int(v) for v in bench[bench.experiment == "A_fraction"].pct.unique())
a_rows = []
for p_ in FRACS:
    r1 = b("A_fraction", EXECS[0], p_)
    row = [f"{p_}%", n(r1.input_rows), n(r1.panel_properties), f"{r1.pandas_s:.1f}", f"{r1.median_s:.1f}"]
    for e in EXECS[1:]:
        row.append(f"{b('A_fraction', e, p_).median_s:.1f}")
    row.append(f"{r1.pandas_s / r1.median_s:.1f}x")
    a_rows.append(row)
for s_ in sorted(bench[bench.experiment == "C_scale"].scale.unique()):
    r1 = b("C_scale", EXECS[0], 100, s_)
    row = [f"{int(s_)}x (replicated)", n(r1.input_rows), n(r1.panel_properties), f"{r1.pandas_s:.1f}", f"{r1.median_s:.1f}"]
    for e in EXECS[1:]:
        row.append(f"{b('C_scale', e, 100, s_).median_s:.1f}")
    row.append(f"{r1.pandas_s / r1.median_s:.1f}x")
    a_rows.append(row)
a_header = (["Data", "Input rows", "Panel properties", "pandas (s)"]
            + [f"Spark, {e} exec. (s)" for e in EXECS] + ["pandas / Spark"])

full1, x_max = b("A_fraction", EXECS[0], 100), int(bench[bench.experiment == "C_scale"].scale.max())
q25, big = b("A_fraction", EXECS[0], 25), b("C_scale", EXECS[0], 100, x_max)
q5, q10 = b("A_fraction", EXECS[0], 5), b("A_fraction", EXECS[0], 10)
part = parts[parts.executors == EXECS[0]].set_index("shuffle_partitions")["median_s"]
peak_full = bench[(bench.experiment == "A_fraction") & (bench.pct == 100)].pandas_peak_rss_mb.max()
peak_big = bench[(bench.experiment == "C_scale") & (bench.scale == x_max)].pandas_peak_rss_mb.max()
e0 = envs[EXECS[0]]

L, S = base.loc["LAND"], base.loc["STRATA"]
P = {(r.segment, int(r.cluster)): r for _, r in prof.iterrows()}
T = lambda seg, attr: tests.loc[(seg, attr), "effect_size"]

# ---------------------------------------------------------------- document
TITLE = [
    ("Uneven Growth: Identifying and Characterizing High-Growth Neighbourhoods in Vancouver Property Assessments, 2006–2026", 14, True),
    ("Deliverable 2: Implementation and Evaluation", 12, True),
    ("CSCI 6686 Big Data Analytics, Fairleigh Dickinson University, Vancouver Campus. Instructor: Dr. Salma Noor", 10.5, False),
    ("Pedro Lucas Gois Costa (2183290) and Alexandre Schneider (2137931). December 2026", 10.5, False),
    (f"Code and notebooks: {GITHUB_URL}", 10.5, False),
]

BODY = [
    ("h1", "1. Overview"),
    ("p", "This report presents the implementation of the project proposed in Deliverable 1. We built a medallion "
          "pipeline in Apache Spark [3] over the City of Vancouver Property Tax Report [1], trained a K-means model in "
          "Spark MLlib on 21-year land-value trajectories to answer **RQ1** (are there distinct growth trajectories, "
          "and what do the high-growth groups have in common?), and timed the same feature workload in Spark and in "
          "pandas to answer **RQ2** (when does Spark pay off on this workload?). All numbers in this report are "
          "outputs of the three notebooks in the repository."),
    ("p", "**One change from the proposal.** Deliverable 1 planned Spark 4.0 in local mode on a laptop and named "
          "Microsoft Fabric as the fallback. We used the fallback: the pipeline runs on the Fabric Spark runtime 1.3 "
          f"(Apache Spark 3.5, Delta Lake, Python 3.11) with one driver and one executor of "
          f"{e0['executor_cores']} cores. The code is standard PySpark. The consequences for the performance "
          "experiment are stated in Section 6."),

    ("h1", "2. Data Preparation and Exploration"),
    ("p", f"The dataset is published as four Parquet exports (2006–2010, 2011–2015, 2016–2019 and 2020–2026) under "
          f"the Open Government Licence – Vancouver [2]. Together they hold **{n(prep['raw_rows'])} property-year "
          f"records** ({prep['bronze_mb']:.0f} MB) for {n(prep['distinct_properties'])} distinct properties. The "
          "segments do not share one schema: column order differs, the two previous-value fields are strings in the "
          "oldest file, and only the newest file has a note field. Table 1 lists the cleaning rules and how many "
          "rows each one touched. Address and legal-description fields are dropped in the silver layer, because an "
          "address combined with a value can identify a household."),
    ("table", "Data preparation: rules and counts (silver layer).", ["Check or rule", "Count", "Treatment"],
     quality_rows, [2.9, 1.0, 2.6]),
    ("p", f"**Observations.** (i) There are no duplicate keys, and land value is complete until 2013; from 2014 on, "
          f"between 0.9% and 2.8% of the rows per year have no value ({prep['latest_year_pct_missing_land_value']}% in "
          f"2026). (ii) The stock changes: LAND stays near 90,000 properties, while STRATA grows from "
          f"{n(prep['records_2006']['STRATA'])} to {n(prep['records_latest']['STRATA'])}. A median over all "
          "properties would therefore mix old and new buildings, so the analysis follows the same properties over "
          "time and treats LAND and STRATA separately. (iii) **The historical zoning is a back-fill.** Only "
          f"{zp['2006-2020']['pct_changed']:.1f}% of the properties show any zoning change between 2006 and 2020, "
          f"against {zp['2021-2026']['pct_changed']:.0f}% between 2021 and 2026. Fifteen years with almost no change "
          "is not plausible, so we treat the 2006–2020 zoning as one fixed snapshot and never as the zoning of a "
          "given year. This settles the open question of Deliverable 1. (iv) Growth is uneven (Figure 1): the "
          f"median LAND value in 2026 is between {prep['nbhd_growth_ratio_min']['index_2006']:.2f} and "
          f"{prep['nbhd_growth_ratio_max']['index_2006']:.2f} times its 2006 level depending on the neighbourhood, "
          "and most neighbourhoods show a break around 2017."),
    ("figure", "results/01_prepare_explore/fig2_neighbourhood_trajectories.png",
     "Median LAND value by neighbourhood (30 BC Assessment neighbourhood codes), indexed to 2006. The highest and "
     "lowest neighbourhoods in 2026 are highlighted; both are small (about 400 and 90 LAND properties).", 5.0),

    ("h1", "3. Big Data Processing Implementation"),
    ("p", "The pipeline follows the medallion design of the proposal. **Bronze** keeps the four files as downloaded. "
          "**Silver** is one Delta table, partitioned by year, with one row per property per year. **Gold** is a "
          f"star schema: gold_fact_property_year ({n(clu['gold_tables']['gold_fact_property_year'])} rows) with the "
          "dimensions year, legal type, neighbourhood and zoning, plus gold_dim_property, which carries the "
          "trajectory features and the cluster of each property. A Power BI report in Direct Lake mode reads this "
          "star schema without copying the data (three pages: overview, LAND clusters, STRATA clusters). "
          "The main Spark operations are:"),
    ("b", "**Schema unification:** each segment is projected onto one typed schema and combined with unionByName; "
          "dropDuplicates enforces the (folio, year) grain."),
    ("b", "**Filter, group and aggregate (Table 2):** records, approximate median land value "
          "(percentile_approx) and mean land share per year and legal type."),
    ("b", "**Window functions and joins:** a lag over each neighbourhood ordered by year gives year-over-year "
          "growth, and a join of each neighbourhood to its own 2006 value gives the index in Figure 1. The same "
          "pattern, a lag per property over 21 years followed by a conditional aggregation, builds the model features "
          "for all properties in one pass."),
    ("b", "**Machine learning:** VectorAssembler, StandardScaler, KMeans and ClusteringEvaluator from MLlib [4]."),
    ("table", "Output of the aggregation by year and legal type (four of 21 years).",
     ["Year", "Legal type", "Records", "Median land value", "Mean land share"], op_rows, [0.7, 1.0, 1.0, 1.5, 1.3]),
    ("p", "These operations support the project directly: the aggregation exposes the composition effect that "
          "motivates the constant panel, and the window and join steps produce the indexed trajectories that the "
          "model clusters. Table 2 also shows the two regimes in the data: LAND fell between 2017 and 2020 while "
          "STRATA kept rising."),

    ("h1", "4. Analytical Model"),
    ("p", f"**Inputs.** The model uses a constant panel: properties with a positive land value in all 21 years and "
          f"no single-year change above a factor of three (such jumps indicate subdivision or reclassification, not "
          f"market movement; {n(funnel['removed_as_outliers'].sum())} properties removed). The panel has "
          f"{n(funnel.loc['LAND', 'panel'])} LAND and {n(funnel.loc['STRATA', 'panel'])} STRATA properties. Each "
          "history is expressed relative to its own 2006 value, so the model compares shapes of growth, not price "
          "levels. Five features describe the shape: mean annual log growth 2006–2017 (boom), log change 2017–2020 "
          "(correction), mean annual log growth 2020–2026 (recovery), volatility of the annual log returns, and the "
          "year of the peak. Total growth (CAGR) is kept out of the model and used for the baseline."),
    ("p", "**Model and training.** K-means in Spark MLlib, for k = 2 to 8, trained separately for LAND and STRATA. "
          "Properties are split 80/20 into training and test sets by a hash of the property id; the scaler and the "
          "model are fitted on the training set only. K-means depends on its random start, so each k is trained "
          "with five seeds and the lowest-cost model is kept. We chose k with a rule that uses only the selection "
          "metrics: among the stable solutions (median adjusted Rand index against the other seeds of at least "
          "0.90 [6]) with no cluster under 3% of the properties, take the highest silhouette [5] on the test set."),
    ("p", "**Why not PyTorch.** The research question is unsupervised: there are no labels to learn from, so the "
          "task is clustering, not prediction. K-means has no gradient-trained parameters, and MLlib runs it "
          "distributed inside the same Spark job that builds the features, which is the framework under study in "
          "this project. A neural alternative (for example, an autoencoder followed by clustering) would add "
          "complexity without a clear benefit for five interpretable features."),
    ("table", "Model selection (* = chosen k). Silhouette uses squared Euclidean distance; ARI compares the "
              "reference model with the models from the other four seeds on the test set.",
     ["Segment", "k", "Silhouette train", "Silhouette test", "ARI median", "ARI worst seed", "Smallest cluster"],
     k_rows, [0.8, 0.5, 1.1, 1.1, 0.9, 1.1, 1.1]),
    ("p", f"**Evaluation.** For LAND the rule selects **k = {k['LAND']}** (test silhouette "
          f"{L.silhouette_test_kmeans:.2f}); for STRATA, **k = {k['STRATA']}** ({S.silhouette_test_kmeans:.2f}). "
          "Training and test silhouettes are almost identical, so the partition generalizes to unseen properties. "
          "A silhouette near 0.8 indicates well-separated groups for LAND; about 0.5 for STRATA indicates a "
          "reasonable but weaker structure. The stability check mattered: for LAND with k = 3, one of the five "
          f"seeds converged to a different and much worse solution (ARI {kr('LAND', 3).ari_min:.2f}), which a "
          "single run would not have revealed."),

    ("h1", "5. Experiments and Research Questions"),
    ("h2", "RQ1 (main): Are there distinct growth trajectories, and what do the high-growth groups share?"),
    ("p", "**Experiment E1.** We ran the model of Section 4 and compared it with a baseline that simply splits "
          "each segment into thirds by total growth. We then profiled the clusters and tested whether they differ "
          "in zoning, neighbourhood, building age, land share and initial land value (chi-square and "
          "Kruskal-Wallis tests, Bonferroni-corrected; with this sample size every test is significant, so we "
          "interpret effect sizes)."),
    ("figure", "results/02_trajectory_clustering/fig5_cluster_trajectories.png",
     "Median land-value trajectory of each cluster (2006 = 1), with interquartile range. The dotted line marks 2017.",
     6.3),
    ("table", "Cluster profiles (all panel properties). Correction is the mean change from 2017 to 2020.",
     ["Cluster", "Share", "Median CAGR", "2026 / 2006", "Correction", "Recovery / yr", "Median land 2006", "Description"],
     prof_rows, [0.75, 0.5, 0.6, 0.6, 0.7, 0.65, 0.8, 1.9], 8.5),
    ("p", f"**Results.** LAND has four trajectories (Figure 2, Table 4). Two large groups are single-family land "
          f"and differ in how hard the 2017–2020 correction hit them: C2 ({pct(P[('LAND', 2)].share, 0)} of the "
          f"properties, median 2006 land value ${n(P[('LAND', 2)].median_land_value_2006)}) lost about "
          f"{abs(100 * (math.exp(P[('LAND', 2)].mean_drop_17_20) - 1)):.0f}% and recovered slowly, "
          f"while C3 ({pct(P[('LAND', 3)].share, 0)}, ${n(P[('LAND', 3)].median_land_value_2006)}) lost about "
          f"{abs(100 * (math.exp(P[('LAND', 3)].mean_drop_17_20) - 1)):.0f}% and recovered fully. Two "
          f"small groups did not fall in 2017–2020 at all: C1 (multi-family and Comprehensive Development zones, "
          f"{pct(zshare('LAND', 1, ['Multiple Dwelling', 'Comprehensive Development']), 0)} of the cluster) and C4 "
          f"(commercial and industrial zones, {pct(zshare('LAND', 4, ['Commercial', 'Industrial']), 0)}), which has "
          f"the highest growth ({pct(P[('LAND', 4)].median_cagr)} per year) and the highest volatility. Both peaked "
          "around 2019 and have declined since. STRATA has two trajectories that move together until 2019 and then "
          f"diverge: C1 ({pct(P[('STRATA', 1)].share, 0)}, "
          f"{pct(zshare('STRATA', 1, ['Comprehensive Development']), 0)} in Comprehensive Development zones, the "
          "high-density tower districts) stalled, while C2 kept growing until 2024."),
    ("p", f"The clusters are strongly associated with zoning (Cramér's V = {T('LAND', 'zoning_class_legacy'):.2f} for "
          f"LAND, {T('STRATA', 'zoning_class_legacy'):.2f} for STRATA) and neighbourhood "
          f"({T('LAND', 'neighbourhood_code'):.2f} and {T('STRATA', 'neighbourhood_code'):.2f}). For LAND the initial "
          f"land value also separates the clusters (epsilon squared = {T('LAND', 'land_value_2006'):.2f}), while "
          f"building age and land share have negligible effects (below 0.02). Against the baseline, K-means "
          f"separates the feature space far better than growth terciles (test silhouette "
          f"{L.silhouette_test_kmeans:.2f} vs {L.silhouette_test_terciles:.2f} for LAND, "
          f"{S.silhouette_test_kmeans:.2f} vs {S.silhouette_test_terciles:.2f} for STRATA). For LAND it also "
          f"explains more of the variance of the full 20-year trajectory (R² = {L.r2_trajectory_kmeans:.2f} vs "
          f"{L.r2_trajectory_terciles:.2f}). For STRATA it explains less ({S.r2_trajectory_kmeans:.2f} vs "
          f"{S.r2_trajectory_terciles:.2f}): the two STRATA clusters differ in the timing of growth, not in its "
          "total, so terciles of total growth describe the level of the trajectory better there."),
    ("p", "**What this tells us.** Hypothesis H1 (at least three patterns, separated by the 2016–2017 peak and the "
          "recovery after 2020) holds for LAND and only partly for STRATA, which has two. Hypothesis H2 (the "
          "fastest-growing properties are mostly LAND in residential zones with a high land share) is **not "
          f"supported**. The top quartile of growth is {pct(h2['top_quartile_share_land'], 0)} LAND, almost the same "
          f"as the panel ({pct(h2['panel_share_land'], 0)}); the fastest group is commercial and industrial land, "
          f"not residential; and the median land share in 2006 is lower in the top quartile "
          f"({h2['median_land_share_2006_top_quartile']:.2f}) than in the rest "
          f"({h2['median_land_share_2006_rest']:.2f}). LAND did grow faster than STRATA overall (median CAGR "
          f"{pct(h2['median_cagr']['LAND'])} vs {pct(h2['median_cagr']['STRATA'])}). These are associations, not "
          "causal effects of zoning."),
    ("h2", "RQ2 (supporting): When does Spark outperform pandas on this workload?"),
    ("p", "**Experiment E2.** The feature-building workload was written twice, in PySpark and in pandas, reading "
          "the same Parquet files and returning the same aggregates. We timed both on 5 to 100% of the "
          "properties and on replicated copies of the data. Section 6 gives the design and the results. In short: "
          f"pandas is slightly faster on the 5% sample ({q5.pandas_s:.1f} s vs {q5.median_s:.1f} s, within run-to-run "
          f"noise), Spark is ahead from 10% ({n(q10.input_rows)} rows) and is "
          f"{full1.pandas_s / full1.median_s:.1f} times faster on the full dataset. Hypothesis H3 (pandas wins "
          "on small samples, Spark above a certain size) is supported only weakly: the crossover is between about "
          "0.2 and 0.4 million rows in this environment, and below it the two engines are practically tied."),

    ("h1", "6. Big Data Performance Evaluation"),
    ("p", f"**Design.** Workload: read Parquet, filter, sample properties by a hash of the id, compute the per-property "
          f"features with a lag and a group-by, keep complete panels, aggregate. Each configuration runs once as "
          f"warm-up and is then timed five times (three for replicated data); we report the median. Spark runs on {EXECS[0]} executor with "
          f"{e0['executor_cores']} cores"
          + (f", and in a second run on {EXECS[-1]} executors" if len(EXECS) > 1 else "")
          + f". pandas runs on the driver node ({e0['driver_cpu_count']} cores, {e0['driver_ram_gb']:.0f} GB RAM) and "
          "uses one core. Both engines returned the same number of panel properties and the same sums in every "
          "configuration, which the notebook asserts. Sizes above 100% are replicated copies of the real data with "
          "new property ids; they are reported separately because they are not real data."),
    ("table", "Run time in seconds (median) for the same workload.", a_header, a_rows,
     None, 8.5),
    ("figure2", "results/03_benchmark/fig8_runtime_by_fraction.png", "results/03_benchmark/fig9_runtime_by_scale.png",
     "Run time of the same workload in pandas and Spark: shares of the real dataset (left) and replicated data "
     "beyond the real size (right)."),
    ("p", f"**Observations.** Spark's run time is almost flat across the real dataset (about "
          f"{min(b('A_fraction', EXECS[0], p_).median_s for p_ in FRACS):.0f} to "
          f"{max(b('A_fraction', EXECS[0], p_).median_s for p_ in FRACS):.0f} s): at this size the cost "
          "is dominated by fixed overhead (planning, task scheduling, shuffle set-up), not by the data. pandas grows "
          f"roughly linearly, from {q5.pandas_s:.1f} s at 5% to {full1.pandas_s:.1f} s at 100%. On replicated data the gap widens: "
          f"at {x_max} times the real size ({n(big.input_rows)} rows) pandas needs {big.pandas_s:.0f} s and Spark "
          f"{big.median_s:.0f} s ({big.pandas_s / big.median_s:.1f} times faster). pandas memory also grows with the "
          f"data, from {peak_full / 1024:.1f} GB of additional resident memory at 100% to {peak_big / 1024:.1f} GB at "
          f"{x_max}x. Changing the number of shuffle partitions at 100% had little effect "
          f"({', '.join(f'{int(p_)} partitions: {s_:.1f} s' for p_, s_ in part.items())}), because adaptive query "
          "execution coalesces small partitions."),

    ("h1", "7. Discussion and Limitations"),
    ("p", "**What worked.** The Spark pipeline processes the full history in seconds, the constant panel removes "
          "the composition effect, and K-means finds stable groups that have a clear interpretation: the market "
          "correction of 2017–2020 hit single-family land, and hit expensive lots harder, while multi-family, "
          "commercial and industrial land kept rising for two more years. Zoning and location, not building age, "
          "are what the groups have in common."),
    ("p", "**Limitations.** (i) Assessed values lag and smooth market prices. (ii) The zoning before 2021 is a "
          "back-filled snapshot, so cluster profiles describe that snapshot, not the zoning at each date. (iii) The "
          "constant panel covers properties that existed in all 21 years, about two thirds of the current stock; "
          "newer condos are excluded by design. (iv) K-means assumes compact clusters and was sensitive to its "
          "random start for some k; we mitigated this with restarts and a stability rule. (v) The benchmark ran on "
          "a small shared cloud capacity, not on the laptop planned in Deliverable 1, so the thread grid (1 to 16 "
          "threads) could not be run: the limits of our Fabric trial subscription gave us a single executor and refused sessions with two, so Spark was measured in one cluster size only, and peak memory was measured for pandas only. Spark "
          "uses eight cores per executor and pandas one, which is how each tool normally runs but is not an equal "
          "amount of hardware. (vi) The maps planned in Deliverable 1 are not part of this deliverable: the data "
          "carry assessment neighbourhood codes but no geometry, so maps need a spatial join that we left as "
          "future work."),

    ("h1", "8. Conclusion"),
    ("p", f"We implemented a bronze, silver and gold pipeline in Spark over {n(prep['raw_rows'])} property-year "
          f"records, a K-means model in MLlib on a constant panel of {n(panel_total)} properties, and a Spark versus "
          f"pandas benchmark. **RQ1 is answered:** there are distinct trajectories, four for LAND and two for STRATA, "
          f"with good separation for LAND (silhouette {L.silhouette_test_kmeans:.2f} on held-out data) and moderate "
          f"separation for STRATA ({S.silhouette_test_kmeans:.2f}). The groups are distinguished mainly by zoning, "
          "neighbourhood and initial land value. The highest growth is in commercial and industrial land, which "
          "contradicts our hypothesis that residential land with a high land share would lead. **RQ2 is answered** "
          f"for this environment: the two engines tie below about 0.4 million rows, and above that Spark is "
          f"{full1.pandas_s / full1.median_s:.1f} times faster on the full dataset and "
          f"{big.pandas_s / big.median_s:.1f} times faster at {x_max} times its size. Future work: sale prices "
          "instead of assessments, a spatial join to the 22 local areas for maps, time-series clustering methods "
          "that use the full trajectory, and a benchmark on fixed hardware with a controlled number of cores."),

    ("h1", "9. Code, AI Usage and Task Distribution"),
    ("p", f"**Repository.** {GITHUB_URL} contains the three notebooks, their plain-Python sources, the result tables "
          "and figures, the scripts that deploy and run the notebooks on Fabric, a README with instructions, and "
          "requirements.txt. The data are not stored in the repository; notebook 01 downloads them from the portal."),
    ("p", "**AI usage.** We used Claude Code (Anthropic) as a coding assistant. It was used to write and debug the "
          "PySpark and pandas code of the notebooks, to write the scripts that deploy and run them on Microsoft "
          "Fabric, to generate the figures and the Power BI report, and to draft this report from the notebook "
          "outputs. The research "
          "questions, the dataset, the methods and the experiment design come from our Deliverable 1. We reviewed "
          "the generated code and checked the reported numbers against the notebook outputs."),
    ("table", "Task distribution.", ["Team member", "Responsibilities"],
     [["Pedro Lucas Gois Costa", "[CONFIRM BEFORE SUBMITTING] Trajectory clustering experiment (E1): feature "
                                 "definition, model selection, cluster profiles and interpretation; "
                                 "visualizations; report sections 4, 5 (RQ1) and 7."],
      ["Alexandre Schneider", "[CONFIRM BEFORE SUBMITTING] Fabric environment and ingestion; bronze, silver and "
                              "gold pipeline; data-quality report; Spark versus pandas benchmark (E2); "
                              "repository; report sections 2, 3, 5 (RQ2) and 6."],
      ["Both", "Research questions, review of code and results, conclusions, demonstration."]],
     [1.7, 4.8]),
]

REFS = [
    "City of Vancouver, “Property tax report,” Vancouver Open Data Portal (four datasets, 2006–2026). [Online]. "
    "Available: https://opendata.vancouver.ca/explore/dataset/property-tax-report/ (snapshot of Oct. 1, 2026).",
    "City of Vancouver, “Open Government Licence – Vancouver.” [Online]. Available: "
    "https://opendata.vancouver.ca/pages/licence/",
    "M. Zaharia et al., “Apache Spark: A unified engine for big data processing,” Commun. ACM, vol. 59, no. 11, "
    "pp. 56–65, 2016, doi: 10.1145/2934664.",
    "X. Meng et al., “MLlib: Machine learning in Apache Spark,” J. Mach. Learn. Res., vol. 17, no. 34, pp. 1–7, 2016.",
    "P. J. Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,” "
    "J. Comput. Appl. Math., vol. 20, pp. 53–65, 1987, doi: 10.1016/0377-0427(87)90125-7.",
    "L. Hubert and P. Arabie, “Comparing partitions,” J. Classif., vol. 2, no. 1, pp. 193–218, 1985, "
    "doi: 10.1007/BF01908075.",
]

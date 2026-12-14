# %% [markdown]
# # 03 · Spark vs pandas performance (RQ2)
#
# **RQ2.** On this workload, how does run time scale with data volume in Spark compared with a single-machine pandas
# implementation, and is there a data size above which Spark is faster?
#
# **Workload (identical for both engines):** read the Parquet files, keep LAND and STRATA rows with a positive land
# value, sample properties, compute per-property trajectory features (log returns with a lag, volatility, peak year,
# values at four reference years), keep complete 21-year panels and aggregate. Both engines must return the same
# numbers, which is checked at the end.
#
# **Experiments**
#
# | Id | What changes | Values |
# |---|---|---|
# | A | share of real properties | 5, 10, 25, 50, 75, 100% |
# | B | Spark shuffle partitions, 100% of the data | 8, 64, 200 |
# | C | data volume beyond the real dataset (replicated copies) | 2x, 4x, 8x |
#
# Experiment C uses replicated data and is reported separately from A: it only shows how the gap between the two
# engines evolves beyond the real data size. Each configuration runs once as warm-up and is then timed five times
# (three times for the replicated data); we report the median.
#
# Every run writes its own file to `runs/`, named after the number of executors it had. The results in the report
# use one executor: the Fabric trial capacity refused sessions with two executors (capacity compute limit).

# %%
import contextlib, json, os, threading, time, traceback, zlib
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from pyspark.sql import Window, functions as F

LAKEHOUSE = "/lakehouse/default"
BRONZE = "Files/bronze/vancouver_property_tax"
BENCH = "Files/d2/bench"
OUT = LAKEHOUSE + "/Files/d2/results/03_benchmark"
os.makedirs(OUT + "/runs", exist_ok=True)

SEGMENTS = ["property-tax-report-2006-2010", "property-tax-report-2011-2015",
            "property-tax-report-2016-2019", "property-tax-report"]
COLS = ["folio", "legal_type", "report_year", "current_land_value"]
FRACTIONS = [5, 10, 25, 50, 75, 100]
PARTITIONS = [8, 64, 200]
SCALES = [2, 4, 8]
REPS, REPS_REPLICATED = 5, 3
Y0, Y_PEAK, Y_TROUGH, Y1 = 2006, 2017, 2020, 2026
N_YEARS = Y1 - Y0 + 1
MAX_YEARLY_RATIO = 3   # a land value that more than triples, or falls below a third, in one year

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
C_SPARK, C_PANDAS = "#2a78d6", "#eb6834"

# %% [markdown]
# ## Environment of this run

# %%
sc = spark.sparkContext
time.sleep(20)   # give requested executors time to register before counting them
n_executors = max(sc._jsc.sc().getExecutorMemoryStatus().size() - 1, 1)
env = {
    "run_at": datetime.now(timezone.utc).isoformat(),
    "spark_version": spark.version,
    "executors": n_executors,
    "executor_cores": spark.conf.get("spark.executor.cores", None),
    "executor_memory": spark.conf.get("spark.executor.memory", None),
    "driver_cores": spark.conf.get("spark.driver.cores", None),
    "driver_memory": spark.conf.get("spark.driver.memory", None),
    "dynamic_allocation": spark.conf.get("spark.dynamicAllocation.enabled", None),
    "default_shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
    "adaptive_enabled": spark.conf.get("spark.sql.adaptive.enabled"),
    "driver_cpu_count": os.cpu_count(),
    "driver_ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
    "pandas_version": pd.__version__,
}
RUN_ID = f"{n_executors}exec"
for stale in (f"{OUT}/runs/error_{RUN_ID}.txt", f"{OUT}/runs/partial_{RUN_ID}.csv"):
    if os.path.exists(stale):
        os.remove(stale)
DEFAULT_PARTITIONS = env["default_shuffle_partitions"]
print(json.dumps(env, indent=2))

# %% [markdown]
# ## The workload, written twice

# %%
def spark_workload(paths, pct):
    df = (spark.read.parquet(*paths).select(*COLS)
        .withColumn("report_year", F.col("report_year").cast("int"))
        .filter(F.col("legal_type").isin("LAND", "STRATA") & (F.col("current_land_value") > 0)))
    if pct < 100:
        df = df.filter(F.crc32(F.col("folio").cast("binary")) % 100 < pct)
    w = Window.partitionBy("folio").orderBy("report_year")
    prev = F.lag("current_land_value").over(w)
    df = (df.withColumn("log_v", F.log("current_land_value"))
            .withColumn("log_ret", F.col("log_v") - F.lag("log_v").over(w))
            # integer comparison, so both engines classify borderline cases identically
            .withColumn("jump", ((F.col("current_land_value") > MAX_YEARLY_RATIO * prev)
                                 | (MAX_YEARLY_RATIO * F.col("current_land_value") < prev)).cast("int")))
    at = lambda y: F.max(F.when(F.col("report_year") == y, F.col("log_v")))
    feats = (df.groupBy("folio").agg(
            F.count("*").alias("n_years"), F.first("legal_type").alias("legal_type"),
            at(Y0).alias("lv0"), at(Y_PEAK).alias("lv_peak"), at(Y_TROUGH).alias("lv_trough"), at(Y1).alias("lv1"),
            F.stddev_samp("log_ret").alias("volatility"),
            F.coalesce(F.sum("jump"), F.lit(0)).alias("n_jumps"),
            F.max_by("report_year", "current_land_value").alias("peak_year"))
        .filter((F.col("n_years") == N_YEARS) & (F.col("n_jumps") == 0))
        .withColumn("g_boom", (F.col("lv_peak") - F.col("lv0")) / (Y_PEAK - Y0))
        .withColumn("drop", F.col("lv_trough") - F.col("lv_peak"))
        .withColumn("g_recovery", (F.col("lv1") - F.col("lv_trough")) / (Y1 - Y_TROUGH))
        .withColumn("cagr", F.exp((F.col("lv1") - F.col("lv0")) / (Y1 - Y0)) - 1))
    out = feats.groupBy("legal_type").agg(
        F.count("*").alias("n"), F.sum("cagr").alias("sum_cagr"), F.sum("volatility").alias("sum_vol"),
        F.sum("g_boom").alias("sum_boom"), F.sum("drop").alias("sum_drop"),
        F.sum("g_recovery").alias("sum_rec")).collect()
    return {r["legal_type"]: (r["n"], r["sum_cagr"], r["sum_vol"]) for r in out}


def pandas_workload(paths, pct):
    df = pd.concat([pd.read_parquet(p, columns=COLS) for p in paths], ignore_index=True)
    df["report_year"] = df["report_year"].astype("int32")
    df = df[df["legal_type"].isin(["LAND", "STRATA"]) & (df["current_land_value"] > 0)]
    if pct < 100:
        folios = pd.Series(df["folio"].unique())
        keep = folios[folios.map(lambda s: zlib.crc32(s.encode()) % 100 < pct)]
        df = df[df["folio"].isin(keep)]
    df = df.sort_values(["folio", "report_year"], kind="stable")
    df["log_v"] = np.log(df["current_land_value"].astype("float64"))
    df["log_ret"] = df.groupby("folio", sort=False)["log_v"].diff()
    prev = df.groupby("folio", sort=False)["current_land_value"].shift()
    df["jump"] = (df["current_land_value"] > MAX_YEARLY_RATIO * prev) | (MAX_YEARLY_RATIO * df["current_land_value"] < prev)
    g = df.groupby("folio", sort=False)
    feats = g.agg(n_years=("report_year", "size"), legal_type=("legal_type", "first"),
                  volatility=("log_ret", "std"), n_jumps=("jump", "sum"))
    feats["peak_year"] = df.loc[g["current_land_value"].idxmax(), "report_year"].to_numpy()
    ref = (df[df["report_year"].isin([Y0, Y_PEAK, Y_TROUGH, Y1])]
           .pivot(index="folio", columns="report_year", values="log_v"))
    feats = feats.join(ref)
    feats = feats[(feats["n_years"] == N_YEARS) & (feats["n_jumps"] == 0)].copy()
    feats["g_boom"] = (feats[Y_PEAK] - feats[Y0]) / (Y_PEAK - Y0)
    feats["drop"] = feats[Y_TROUGH] - feats[Y_PEAK]
    feats["g_recovery"] = (feats[Y1] - feats[Y_TROUGH]) / (Y1 - Y_TROUGH)
    feats["cagr"] = np.exp((feats[Y1] - feats[Y0]) / (Y1 - Y0)) - 1
    out = feats.groupby("legal_type").agg(n=("cagr", "size"), sum_cagr=("cagr", "sum"),
                                          sum_vol=("volatility", "sum"))
    return {k: (int(r.n), float(r.sum_cagr), float(r.sum_vol)) for k, r in out.iterrows()}


class PeakRSS:
    """Samples the resident memory of this Python process while a block runs."""
    def __enter__(self):
        self.proc, self.stop = psutil.Process(), threading.Event()
        self.base = self.peak = self.proc.memory_info().rss
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.proc.memory_info().rss)

    def __exit__(self, *exc):
        self.stop.set(); self.thread.join()
        self.peak_mb = (self.peak - self.base) / 1024 ** 2


rows = []


@contextlib.contextmanager
def logged(step):
    """Fabric job runs do not return cell errors, so write the traceback next to the results."""
    try:
        yield
    except Exception:
        with open(f"{OUT}/runs/error_{RUN_ID}.txt", "w") as fh:
            fh.write(f"step: {step}\n{traceback.format_exc()}")
        raise


def measure(experiment, engine, paths, pct, scale=1, partitions=None, reps=REPS):
    fn = spark_workload if engine == "spark" else pandas_workload
    use = [p if engine == "spark" else f"{LAKEHOUSE}/{p}" for p in paths]
    spark.conf.set("spark.sql.shuffle.partitions", partitions or DEFAULT_PARTITIONS)
    fn(use, pct)                                    # warm-up, not recorded
    for rep in range(1, reps + 1):
        with PeakRSS() as mem:
            t0 = time.perf_counter()
            res = fn(use, pct)
            seconds = time.perf_counter() - t0
        n = sum(v[0] for v in res.values())
        rows.append({"run": RUN_ID, "executors": n_executors, "experiment": experiment, "engine": engine,
                     "pct": pct, "scale": scale, "shuffle_partitions": partitions or DEFAULT_PARTITIONS,
                     "rep": rep, "seconds": seconds, "panel_properties": n,
                     "sum_cagr": sum(v[1] for v in res.values()), "sum_vol": sum(v[2] for v in res.values()),
                     "python_peak_rss_mb": mem.peak_mb if engine == "pandas" else None})
        print(f"{experiment} {engine:6s} pct={pct:3d} scale={scale} parts={partitions or DEFAULT_PARTITIONS} "
              f"rep={rep} {seconds:7.2f}s  n={n:,}")
    spark.conf.set("spark.sql.shuffle.partitions", DEFAULT_PARTITIONS)
    pd.DataFrame(rows).to_csv(f"{OUT}/runs/partial_{RUN_ID}.csv", index=False)   # survives a failed run

# %% [markdown]
# ## Replicated datasets for experiment C
#
# Written once, before any timing. Each copy gets its own property ids, so the number of groups grows with the data.
# Both engines read the same replicated Parquet folder. pandas reads through the lakehouse file mount, which can take
# several minutes to show a folder that Spark has just written, so the cell waits for it.

# %%
bronze_paths = [f"{BRONZE}/{ds}.parquet" for ds in SEGMENTS]
replica_path = lambda scale: f"{BENCH}/replica_x{scale}"

with logged("replicas"):
    base = spark.read.parquet(*bronze_paths).select(*COLS)
    for scale in SCALES:
        if not os.path.exists(f"{LAKEHOUSE}/{replica_path(scale)}/_SUCCESS"):
            (base.crossJoin(spark.range(scale).withColumnRenamed("id", "copy"))
                 .withColumn("folio", F.concat_ws("-", "folio", "copy")).drop("copy")
                 .repartition(4 * scale).write.mode("overwrite").parquet(replica_path(scale)))
    deadline = time.time() + 1800
    while not all(os.path.exists(f"{LAKEHOUSE}/{replica_path(sc_)}/_SUCCESS") for sc_ in SCALES):
        if time.time() > deadline:
            raise TimeoutError("replicated data not visible on the lakehouse mount")
        time.sleep(10)

# %% [markdown]
# ## Experiment A: share of the real dataset

# %%
input_rows = {100: spark.read.parquet(*bronze_paths).count()}
with logged("A"):
    for pct in FRACTIONS:
        for engine in ["spark", "pandas"]:
            measure("A_fraction", engine, bronze_paths, pct)

# %% [markdown]
# ## Experiment B: Spark shuffle partitions

# %%
with logged("B"):
    for parts in PARTITIONS:
        measure("B_partitions", "spark", bronze_paths, 100, partitions=parts)

# %% [markdown]
# ## Experiment C: beyond the real data size (replicated copies)

# %%
with logged("C"):
    for scale in SCALES:
        for engine in ["spark", "pandas"]:
            measure("C_scale", engine, [replica_path(scale)], 100, scale=scale, reps=REPS_REPLICATED)

# %% [markdown]
# ## Results of this run

# %%
runs = pd.DataFrame(rows)
runs["input_rows"] = (input_rows[100] * runs["scale"] * runs["pct"] / 100).round().astype("int64")
runs.to_csv(f"{OUT}/runs/run_{RUN_ID}.csv", index=False)
os.remove(f"{OUT}/runs/partial_{RUN_ID}.csv")
with open(f"{OUT}/runs/env_{RUN_ID}.json", "w") as fh:
    json.dump(env, fh, indent=2)

# Correctness: for the same configuration both engines must agree.
check = (runs[runs.experiment != "B_partitions"]
    .groupby(["experiment", "pct", "scale", "engine"])[["panel_properties", "sum_cagr", "sum_vol"]].first().unstack("engine"))
check["same_count"] = check[("panel_properties", "spark")] == check[("panel_properties", "pandas")]
check["rel_diff_cagr"] = (check[("sum_cagr", "spark")] / check[("sum_cagr", "pandas")] - 1).abs()
check["rel_diff_vol"] = (check[("sum_vol", "spark")] / check[("sum_vol", "pandas")] - 1).abs()
print(check[["same_count", "rel_diff_cagr", "rel_diff_vol"]].to_string())
with logged("check"):
    assert check["same_count"].all() and (check["rel_diff_cagr"] < 1e-6).all(), "engines disagree"

# %% [markdown]
# ## Summary across all runs recorded so far

# %%
all_runs = pd.concat([pd.read_csv(f"{OUT}/runs/{f}") for f in sorted(os.listdir(f"{OUT}/runs")) if f.startswith("run_")],
                     ignore_index=True)
summary = (all_runs.groupby(["experiment", "engine", "executors", "pct", "scale", "shuffle_partitions", "input_rows"])
    .agg(median_s=("seconds", "median"), min_s=("seconds", "min"), max_s=("seconds", "max"),
         peak_rss_mb=("python_peak_rss_mb", "max"), panel_properties=("panel_properties", "first"))
    .reset_index())
# pandas does not use executors: keep one pandas series (median over runs) to compare against.
pandas_ref = (summary[summary.engine == "pandas"].groupby(["experiment", "pct", "scale"])
    .agg(pandas_s=("median_s", "median"), pandas_peak_rss_mb=("peak_rss_mb", "max")).reset_index())
spark_s = summary[summary.engine == "spark"].merge(pandas_ref, on=["experiment", "pct", "scale"], how="left")
spark_s["pandas_over_spark"] = spark_s["pandas_s"] / spark_s["median_s"]
summary.to_csv(f"{OUT}/summary_all.csv", index=False)
spark_s.to_csv(f"{OUT}/summary_spark_vs_pandas.csv", index=False)
pd.set_option("display.width", 250)
print(spark_s.round(3).to_string(index=False))

# %%
# Figure 8: run time by share of the real data (experiment A).
a = spark_s[spark_s.experiment == "A_fraction"]
fig, ax = plt.subplots(figsize=(7.2, 3.7))
pa = pandas_ref[pandas_ref.experiment == "A_fraction"].sort_values("pct")
ax.plot(pa.pct, pa.pandas_s, marker="s", color=C_PANDAS, lw=2.2, label="pandas (driver node, 1 thread)")
styles = ["-", "--", ":", "-."]
for i, (n_ex, d) in enumerate(sorted(a.groupby("executors"))):
    d = d.sort_values("pct")
    ax.plot(d.pct, d.median_s, marker="o", color=C_SPARK, lw=2.2, ls=styles[i % 4],
            label=f"Spark, {n_ex} executor{'s' if n_ex > 1 else ''}")
ax.set_xticks([5, 25, 50, 75, 100]); ax.set_xlabel("Share of properties processed (%)")
ax.set_ylabel("Run time, median (s)"); ax.set_ylim(0)
ax.set_title("Experiment A: run time on the real dataset", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9)
fig.savefig(f"{OUT}/fig8_runtime_by_fraction.png", bbox_inches="tight"); plt.show()

# %%
# Figure 9: run time as data grows beyond the real size (experiments A at 100% and C).
c = spark_s[(spark_s.experiment == "C_scale") | ((spark_s.experiment == "A_fraction") & (spark_s.pct == 100))]
pc = pandas_ref[(pandas_ref.experiment == "C_scale") | ((pandas_ref.experiment == "A_fraction") & (pandas_ref.pct == 100))]
fig, ax = plt.subplots(figsize=(7.2, 3.7))
pc = pc.sort_values("scale")
rows_m = input_rows[100] / 1e6
ax.plot(pc.scale * rows_m, pc.pandas_s, marker="s", color=C_PANDAS, lw=2.2, label="pandas (driver node, 1 thread)")
for i, (n_ex, d) in enumerate(sorted(c.groupby("executors"))):
    d = d.sort_values("scale")
    ax.plot(d.scale * rows_m, d.median_s, marker="o", color=C_SPARK, lw=2.2, ls=styles[i % 4],
            label=f"Spark, {n_ex} executor{'s' if n_ex > 1 else ''}")
ax.set_xlabel("Input rows (millions); 4.26 M is the real dataset, larger sizes are replicated")
ax.set_ylabel("Run time, median (s)"); ax.set_ylim(0)
ax.set_title("Experiment C: scaling beyond the real data size", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9)
fig.savefig(f"{OUT}/fig9_runtime_by_scale.png", bbox_inches="tight"); plt.show()

# %%
b = summary[summary.experiment == "B_partitions"][["executors", "shuffle_partitions", "median_s", "min_s", "max_s"]]
b.to_csv(f"{OUT}/partitions.csv", index=False)
print(b.round(3).to_string(index=False))

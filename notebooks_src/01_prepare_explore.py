# %% [markdown]
# # 01 · Data preparation and exploration
#
# **Project:** Uneven Growth: High-Growth Neighbourhoods in Vancouver Property Assessments, 2006–2026
# **Course:** CSCI 6686 Big Data Analytics, FDU Vancouver · Deliverable 2
#
# This notebook builds the first two layers of the medallion pipeline on Microsoft Fabric (Apache Spark):
#
# 1. **Bronze**: the four Property Tax Report Parquet exports, stored exactly as downloaded.
# 2. **Silver**: one cleaned Delta table, one row per property per year.
# 3. **Data-quality report** and **exploratory analysis** with Spark.
#
# Attach a lakehouse as the default lakehouse before running.

# %%
import json, os, time
from datetime import datetime, timezone

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import requests
from pyspark.sql import Window, functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType

PORTAL = "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets"
SEGMENTS = [
    "property-tax-report-2006-2010",
    "property-tax-report-2011-2015",
    "property-tax-report-2016-2019",
    "property-tax-report",            # 2020 onwards; only this one is still refreshed
]

LAKEHOUSE = "/lakehouse/default"
BRONZE_POSIX = LAKEHOUSE + "/Files/bronze/vancouver_property_tax"
BRONZE_SPARK = "Files/bronze/vancouver_property_tax"
OUT = LAKEHOUSE + "/Files/d2/results/01_prepare_explore"
TBL_SILVER = "silver_property_year"

if not os.path.isdir(LAKEHOUSE + "/Files"):
    raise RuntimeError("No default lakehouse attached to this notebook.")
os.makedirs(BRONZE_POSIX, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
C_LAND, C_STRATA, C_GREY = "#2a78d6", "#eb6834", "#9aa0a6"
results = {"run_at": datetime.now(timezone.utc).isoformat(), "spark_version": spark.version}


def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.show()


def save_csv(pdf, name):
    pdf.to_csv(f"{OUT}/{name}.csv", index=False)
    return pdf

# %% [markdown]
# ## 1. Bronze: raw files
#
# The files are downloaded once and never modified. Re-running the cell reuses what is already in the lakehouse.

# %%
def download(dataset):
    target = f"{BRONZE_POSIX}/{dataset}.parquet"
    if os.path.exists(target):
        return {"dataset": dataset, "bytes": os.path.getsize(target), "cached": True}
    tmp = target + ".part"
    # The export is generated on demand, so the first byte can take minutes.
    with requests.get(f"{PORTAL}/{dataset}/exports/parquet", stream=True, timeout=(30, 1800)) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=8 * 1024 ** 2):
                fh.write(chunk)
    os.replace(tmp, target)   # atomic: Spark never sees a partial file
    return {"dataset": dataset, "bytes": os.path.getsize(target), "cached": False}


manifest = [download(ds) for ds in SEGMENTS]
for m in manifest:
    print(f"{m['dataset']:34s} {m['bytes'] / 1024 ** 2:7.1f} MB  {'cached' if m['cached'] else 'downloaded'}")
results["bronze_mb"] = round(sum(m["bytes"] for m in manifest) / 1024 ** 2, 1)
print("bronze total:", results["bronze_mb"], "MB")

# %% [markdown]
# ## 2. Load and examine the raw data with Spark
#
# The four segments do not share one schema: column order and some types differ, and only the 2020+ segment has `note`.

# %%
raw = {ds: spark.read.parquet(f"{BRONZE_SPARK}/{ds}.parquet") for ds in SEGMENTS}
schema_rows = []
for ds, df in raw.items():
    n = df.count()
    schema_rows.append({"segment": ds, "rows": n, "columns": len(df.columns),
                        "previous_land_value_type": dict(df.dtypes).get("previous_land_value"),
                        "has_note": "note" in df.columns})
schema_pdf = save_csv(pd.DataFrame(schema_rows), "bronze_segments")
results["raw_rows"] = int(schema_pdf["rows"].sum())
print(schema_pdf.to_string(index=False))
print("total raw rows:", f"{results['raw_rows']:,}")
raw[SEGMENTS[-1]].printSchema()

# %% [markdown]
# ## 3. Silver: one cleaned table
#
# Cleaning rules, each one counted below:
#
# | Rule | Reason |
# |---|---|
# | Project every segment onto one typed schema | segments differ in column order and types |
# | Drop address and legal-description fields | privacy: address plus value identifies a household |
# | Remove duplicate `(folio, report_year)` keys | the grain is one property per year |
# | `year_built` before 1850 or after the report year set to null | implausible, or a building not finished at the snapshot |
# | Flag rows without a positive land value | they cannot enter a growth calculation |
# | Keep `LAND` and `STRATA`, flag `OTHER` | `OTHER` is under 0.7% and not comparable |

# %%
CANONICAL = {
    "folio": StringType(), "pid": StringType(), "legal_type": StringType(),
    "land_coordinate": StringType(), "neighbourhood_code": StringType(),
    "zoning_district": StringType(), "zoning_classification": StringType(),
    "current_land_value": LongType(), "current_improvement_value": LongType(),
    "previous_land_value": LongType(), "previous_improvement_value": LongType(),
    "year_built": IntegerType(), "big_improvement_year": IntegerType(),
    "report_year": IntegerType(), "tax_levy": DoubleType(),
}


def project(dataset):
    df = raw[dataset]
    cols = [(F.col(c).cast(t) if c in df.columns else F.lit(None).cast(t)).alias(c)
            for c, t in CANONICAL.items()]
    return df.select(*cols, F.lit(dataset).alias("source_file"))


unioned = None
for ds in SEGMENTS:
    unioned = project(ds) if unioned is None else unioned.unionByName(project(ds))

n_union = unioned.count()
deduped = unioned.dropDuplicates(["folio", "report_year"])
n_dedup = deduped.count()

bad_year_built = (F.col("year_built") < 1850) | (F.col("year_built") > F.col("report_year"))
year_built_counts = deduped.agg(
    F.sum((F.col("year_built") < 1850).cast("int")).alias("year_built_before_1850"),
    F.sum((F.col("year_built") > F.col("report_year")).cast("int")).alias("year_built_after_report_year"),
).first().asDict()
silver = (deduped
    .withColumn("year_built_invalid", F.coalesce(bad_year_built, F.lit(False)))
    .withColumn("year_built", F.when(~F.col("year_built_invalid"), F.col("year_built")))
    .withColumn("has_land_value", F.coalesce(F.col("current_land_value") > 0, F.lit(False)))
    .withColumn("total_value", F.col("current_land_value") + F.col("current_improvement_value"))
    .withColumn("land_share", F.when(F.col("total_value") > 0,
                                     F.col("current_land_value") / F.col("total_value")))
    .withColumn("building_age", F.col("report_year") - F.col("year_built")))

spark.sql(f"DROP TABLE IF EXISTS {TBL_SILVER}")
(silver.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    .partitionBy("report_year").saveAsTable(TBL_SILVER))
silver = spark.table(TBL_SILVER).cache()

results.update(
    rows_after_union=n_union,
    duplicate_keys_removed=n_union - n_dedup,
    silver_rows=silver.count(),
    year_built_invalid=silver.filter("year_built_invalid").count(),
    rows_without_land_value=silver.filter("NOT has_land_value").count(),
    rows_legal_type_other=silver.filter("legal_type NOT IN ('LAND', 'STRATA')").count(),
    distinct_properties=silver.select("folio").distinct().count(),
    **year_built_counts,
)
for k in ["rows_after_union", "duplicate_keys_removed", "silver_rows", "year_built_invalid",
          "year_built_before_1850", "year_built_after_report_year",
          "rows_without_land_value", "rows_legal_type_other", "distinct_properties"]:
    print(f"{k:28s} {results[k]:>12,}")

# %% [markdown]
# ## 4. Data-quality report: missing values by year

# %%
QUALITY_COLS = ["current_land_value", "current_improvement_value", "year_built",
                "zoning_district", "neighbourhood_code", "tax_levy", "previous_land_value"]
quality = (silver.groupBy("report_year")
    .agg(F.count("*").alias("rows"),
         *[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in QUALITY_COLS],
         F.sum((F.col("current_land_value") == 0).cast("int")).alias("zero_land_value"))
    .orderBy("report_year"))
quality_pdf = save_csv(quality.toPandas(), "quality_by_year")
print(quality_pdf.to_string(index=False))

last = quality_pdf.iloc[-1]
results["latest_year"] = int(last["report_year"])
results["latest_year_pct_missing_land_value"] = round(100 * last["null_current_land_value"] / last["rows"], 2)
results["latest_year_pct_missing_year_built"] = round(100 * last["null_year_built"] / last["rows"], 2)

# %% [markdown]
# ### Is the historical zoning real, or a back-fill?
#
# The portal states that zoning is not available in historical files, yet the field is filled. If it were recorded each
# year, some properties would change zoning between 2006 and 2020. We count, per property, the number of distinct
# zoning districts in each period.

# %%
zon = (silver.filter("zoning_district IS NOT NULL")
    .withColumn("period", F.when(F.col("report_year") <= 2020, "2006-2020").otherwise("2021-2026"))
    .groupBy("folio", "period")
    .agg(F.countDistinct("zoning_district").alias("n_zonings"), F.countDistinct("report_year").alias("n_years"))
    .filter("n_years >= 2")
    .groupBy("period")
    .agg(F.count("*").alias("properties"),
         F.sum((F.col("n_zonings") > 1).cast("int")).alias("properties_with_zoning_change"))
    .orderBy("period"))
zon_pdf = save_csv(zon.toPandas(), "zoning_provenance")
zon_pdf["pct_changed"] = (100 * zon_pdf["properties_with_zoning_change"] / zon_pdf["properties"]).round(3)
print(zon_pdf.to_string(index=False))
results["zoning_provenance"] = zon_pdf.to_dict("records")

# %% [markdown]
# ## 5. Spark processing operations
#
# ### Operation 1: filter, group and aggregate
# Records, distinct properties and median land value per year and legal type.

# %%
analysis = silver.filter("legal_type IN ('LAND', 'STRATA')")

by_year_type = (analysis.groupBy("report_year", "legal_type")
    .agg(F.count("*").alias("records"),
         F.sum(F.col("has_land_value").cast("int")).alias("with_land_value"),
         F.percentile_approx("current_land_value", 0.5, 10000).alias("median_land_value"),
         F.percentile_approx("total_value", 0.5, 10000).alias("median_total_value"),
         F.round(F.avg("land_share"), 4).alias("mean_land_share"))
    .orderBy("report_year", "legal_type"))
by_year_type.show(42, truncate=False)
by_year_type_pdf = save_csv(by_year_type.toPandas(), "by_year_type")

# %% [markdown]
# ### Operation 2: window functions and a self-join
# Median land value per neighbourhood and year (LAND only), year-over-year growth with `lag` over a window, and an index
# relative to 2006 obtained by joining each neighbourhood to its own 2006 value.

# %%
nbhd_year = (analysis.filter("legal_type = 'LAND' AND has_land_value")
    .groupBy("neighbourhood_code", "report_year")
    .agg(F.percentile_approx("current_land_value", 0.5, 10000).alias("median_land_value"),
         F.count("*").alias("properties")))

w = Window.partitionBy("neighbourhood_code").orderBy("report_year")
base = (nbhd_year.filter("report_year = 2006")
    .select("neighbourhood_code", F.col("median_land_value").alias("median_2006")))

nbhd_growth = (nbhd_year
    .withColumn("yoy_growth", F.col("median_land_value") / F.lag("median_land_value").over(w) - 1)
    .join(base, "neighbourhood_code")
    .withColumn("index_2006", F.round(F.col("median_land_value") / F.col("median_2006"), 4))
    .withColumn("yoy_growth", F.round("yoy_growth", 4))
    .orderBy("neighbourhood_code", "report_year"))
nbhd_growth.filter("report_year IN (2006, 2017, 2020, 2026)").show(20, truncate=False)
nbhd_pdf = save_csv(nbhd_growth.toPandas(), "neighbourhood_year")

ratio = (nbhd_pdf[nbhd_pdf.report_year == results["latest_year"]]
         .sort_values("index_2006")[["neighbourhood_code", "index_2006"]])
results["nbhd_growth_ratio_min"] = ratio.iloc[0].to_dict()
results["nbhd_growth_ratio_max"] = ratio.iloc[-1].to_dict()
print("lowest :", results["nbhd_growth_ratio_min"])
print("highest:", results["nbhd_growth_ratio_max"])

# %% [markdown]
# ## 6. Exploratory visualizations

# %%
# Figure 1: the stock of properties changes over time (composition effect).
piv = by_year_type_pdf.pivot(index="report_year", columns="legal_type", values="records")
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.bar(piv.index, piv["LAND"] / 1e3, color=C_LAND, label="LAND (houses, lots)")
ax.bar(piv.index, piv["STRATA"] / 1e3, bottom=piv["LAND"] / 1e3, color=C_STRATA, label="STRATA (condos)")
ax.set_ylabel("Properties (thousands)")
ax.set_xticks(piv.index[::2])
ax.set_title("LAND stays flat while STRATA grows every year", loc="left", fontsize=11)
ax.legend(frameon=False, ncol=2, loc="upper left")
ax.set_ylim(0, piv.sum(axis=1).max() / 1e3 * 1.18)
save_fig(fig, "fig1_records_by_year")
results["records_2006"] = {k: int(v) for k, v in piv.iloc[0].items()}
results["records_latest"] = {k: int(v) for k, v in piv.iloc[-1].items()}

# %%
# Figure 2: neighbourhood land-value trajectories, indexed to 2006.
traj = nbhd_pdf.pivot(index="report_year", columns="neighbourhood_code", values="index_2006")
top, bottom = ratio.iloc[-1]["neighbourhood_code"], ratio.iloc[0]["neighbourhood_code"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for code in traj.columns:
    if code not in (top, bottom):
        ax.plot(traj.index, traj[code], color=C_GREY, lw=0.8, alpha=0.6)
ax.plot(traj.index, traj[top], color=C_LAND, lw=2.2)
ax.plot(traj.index, traj[bottom], color=C_STRATA, lw=2.2)
ax.annotate(f"{top}: {traj[top].iloc[-1]:.2f}x", (traj.index[-1], traj[top].iloc[-1]),
            xytext=(4, 0), textcoords="offset points", color=C_LAND, va="center", fontsize=9)
ax.annotate(f"{bottom}: {traj[bottom].iloc[-1]:.2f}x", (traj.index[-1], traj[bottom].iloc[-1]),
            xytext=(4, 0), textcoords="offset points", color=C_STRATA, va="center", fontsize=9)
ax.axvline(2017, color="#444", lw=0.8, ls=":")
ax.set_ylabel("Median land value (2006 = 1)")
ax.set_xticks(traj.index[::2])
ax.set_xlim(traj.index[0], traj.index[-1] + 2.2)
ax.set_title("Median LAND value by neighbourhood: growth is uneven, with a break in 2017",
             loc="left", fontsize=11)
save_fig(fig, "fig2_neighbourhood_trajectories")

# %%
# Figure 3: missing land value and year built by year.
fig, ax = plt.subplots(figsize=(7.2, 3.2))
q = quality_pdf
ax.plot(q.report_year, 100 * q.null_current_land_value / q.rows, color=C_LAND, lw=2, marker="o", ms=3,
        label="land value")
ax.plot(q.report_year, 100 * q.null_year_built / q.rows, color=C_STRATA, lw=2, marker="o", ms=3,
        label="year built")
ax.set_ylabel("Missing (% of rows)")
ax.set_xticks(q.report_year[::2])
ax.set_ylim(0)
ax.set_title("Land value is complete until 2013; gaps stay below 6% of rows", loc="left", fontsize=11)
ax.legend(frameon=False)
save_fig(fig, "fig3_missing_by_year")

# %%
with open(f"{OUT}/results.json", "w") as fh:
    json.dump(results, fh, indent=2, default=str)
print(json.dumps(results, indent=2, default=str))

# Uneven Growth: Vancouver Property Assessments, 2006–2026

Big Data Analytics term project (CSCI 6686, FDU Vancouver), Deliverable 2: implementation and evaluation.

**Team:** Pedro Lucas Gois Costa and Alexandre Schneider

**Report:** [report/Deliverable2_CostaSchneider_VancouverPropertyGrowth.pdf](report/Deliverable2_CostaSchneider_VancouverPropertyGrowth.pdf)

The project follows 21 years of the City of Vancouver Property Tax Report (4.26 million property-year records) to
answer two research questions:

- **RQ1.** Are there distinct land-value growth trajectories among Vancouver properties, and what do the high-growth
  groups have in common (zoning, building age, land share, tenure)?
- **RQ2.** On this workload, how does Apache Spark compare with a single-machine pandas implementation as data volume
  grows, and is there a size above which Spark is faster?

## Main results

- **RQ1.** K-means on a constant panel of 159,018 properties finds four trajectories for LAND (silhouette 0.79 on
  held-out data) and two for STRATA (0.51). The 2017–2020 correction hit single-family land, and expensive lots
  harder; multi-family, commercial and industrial land kept rising until 2019. The groups differ mainly by zoning,
  neighbourhood and initial land value. The fastest-growing group is commercial and industrial land, not residential
  land with a high land share as we had expected.
- **RQ2.** pandas and Spark tie on the smallest sample (5%, about 0.2 million rows). From 10% on Spark is faster:
  2.3 times on the full dataset and 6.5 times on the data replicated eight times (34 million rows).

Details, tables and limitations are in the report.

## Pipeline

```
City of Vancouver Open Data (4 Parquet exports)
        │
        ▼
 BRONZE  raw files, unchanged                      Files/bronze/vancouver_property_tax/
        │  01_prepare_explore
        ▼
 SILVER  one cleaned row per property per year     silver_property_year (Delta)
        │  02_trajectory_clustering
        ▼
 GOLD    star schema + cluster labels              gold_fact_property_year, gold_dim_* (Delta)
        │
        ├── K-means on growth trajectories (Spark MLlib)        → RQ1
        └── 03_benchmark: Spark vs pandas on the same workload  → RQ2
```

| Notebook | What it does |
|---|---|
| `notebooks/01_prepare_explore.ipynb` | Downloads the data, builds the silver table, data-quality report, exploratory analysis, Spark aggregations, window functions and joins |
| `notebooks/02_trajectory_clustering.ipynb` | Constant 21-year panel, trajectory features, K-means for k = 2..8 with train/test split, silhouette, stability, baseline, cluster profiles, gold star schema |
| `notebooks/03_benchmark.ipynb` | The same feature workload written in PySpark and in pandas, timed on 5 to 100% of the data, with different shuffle partitions, and on replicated data (2x, 4x, 8x) |

Every notebook saves its tables and figures; a copy is in `results/`. The notebooks in `notebooks/` are generated from
the plain Python files in `notebooks_src/`, which are easier to read and to review in a diff.

## Data

Source: [City of Vancouver Open Data Portal, Property Tax Report](https://opendata.vancouver.ca/explore/dataset/property-tax-report/),
published under the [Open Government Licence – Vancouver](https://opendata.vancouver.ca/pages/licence/).

| Dataset id | Years |
|---|---|
| `property-tax-report-2006-2010` | 2006–2010 |
| `property-tax-report-2011-2015` | 2011–2015 |
| `property-tax-report-2016-2019` | 2016–2019 |
| `property-tax-report` | 2020–2026 |

The data files are not stored in this repository (about 330 MB). Notebook 01 downloads them from the portal the first
time it runs. Only the current-year file is still updated by the city, so counts can differ slightly from the report,
which uses a snapshot taken on October 1, 2026 (4,255,213 rows).

## How to run

The project runs on **Microsoft Fabric** (Spark runtime 1.3: Apache Spark 3.5, Delta Lake, Python 3.11). A Fabric trial
capacity is enough. Nothing has to be installed: the runtime already includes every library in `requirements.txt`.

### Option A: in the Fabric portal

1. Create a workspace and a lakehouse.
2. Import the three notebooks from `notebooks/` (Workspace → Import → Notebook).
3. Open each notebook, attach the lakehouse as the **default lakehouse**, and run them in order: 01, 02, 03.
4. Results appear under `Files/d2/results/` in the lakehouse, and the tables under `Tables`.

Notebook 03 records one result file per cluster size (`runs/run_<N>exec.csv`). Our results use one executor: the
Fabric trial capacity we used refused sessions with two executors (HTTP 430, capacity compute limit). On a larger
capacity, run the notebook again with more executors and its tables and figures will include both runs.

### Option B: from the command line

Requires Python 3.11+ and the Azure CLI, signed in with `az login` to an account that can edit the workspace.

```powershell
$env:FABRIC_WORKSPACE_ID   = "<workspace id>"
$env:FABRIC_LAKEHOUSE_ID   = "<lakehouse id>"
$env:FABRIC_LAKEHOUSE_NAME = "<lakehouse name>"

.\tools\run_notebook.ps1 01_prepare_explore        # build, deploy, run, download results
.\tools\run_notebook.ps1 02_trajectory_clustering
.\tools\run_notebook.ps1 03_benchmark
```

To run the benchmark with extra Spark session settings (JSON object) and download the results:

```powershell
python tools/fabric.py run 03_benchmark '{"spark.sql.shuffle.partitions": "200"}'
python tools/fabric.py pull d2/results/03_benchmark results/03_benchmark
```

### Power BI report

```powershell
python tools/build_powerbi.py model    # semantic model, Direct Lake over the gold tables
python tools/build_powerbi.py report   # three-page report on that model
```

The report has three pages: overview, LAND clusters and STRATA clusters. `powerbi/Vancouver_Property_Growth.pdf` is
an export of it, and `powerbi/Vancouver Property Growth.pbip` is the same report and model as a Power BI project.
The project points to our Fabric workspace, so opening it in Power BI Desktop needs access to that workspace; to use
your own, run the two commands above instead.

### Rebuilding the report

```powershell
pip install python-docx pandas
python report/build_report.py
```

The script reads the numbers from `results/`, so the report always matches the notebook outputs.

## Repository layout

```
notebooks/        Jupyter notebooks (generated; import these into Fabric)
notebooks_src/    the same notebooks as percent-format Python files
results/          tables (CSV, JSON) and figures (PNG) written by each notebook
report/           implementation report and the script that builds it
tools/            py2nb.py (source → notebook), fabric.py (deploy/run/download), run_notebook.ps1,
                  build_powerbi.py (semantic model and Power BI report)
powerbi/          Power BI report: PDF export and Power BI project (.pbip)
requirements.txt  library versions used
```

## Team contributions

See the "Task distribution" section of the report.

## AI usage

We used Claude Code (Anthropic) as a coding assistant. It was used to write and debug the PySpark and pandas code of
the notebooks, to write the scripts that deploy and run them on Microsoft Fabric, to generate the figures and the
Power BI report, and to draft the report from the notebook outputs. The research questions, the dataset, the methods
and the experiment design come from our Deliverable 1. We reviewed the generated code and checked the reported
numbers against the notebook outputs.

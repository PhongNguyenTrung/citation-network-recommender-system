# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

PySpark-based citation network analytics platform over the AMiner DBLP dataset (Apache Spark 3.5 + GraphFrames + MLlib ALS). It targets both local `local[*]` runs and Databricks. It is a university Big Data course project (HPC Lab, HCMUT), so notebooks, comments, and docs mix English and Vietnamese.

## Commands

Requires Python 3.10+ and Java 11/17 (`.tool-versions` pins Zulu 17). Spark won't start without a JVM.

```bash
make install-dev          # pip install -r requirements-dev.txt + pre-commit install
make lint                 # ruff check src tests
make format               # ruff format src tests
make typecheck            # mypy src
make test                 # pytest with coverage (addopts in pyproject.toml)
make test-fast            # pytest without coverage
make run-demo             # streamlit run streamlit_app/app.py

# Single test (pytest config already adds src/ to pythonpath)
pytest tests/test_graph.py::test_pagerank_analyzer -o addopts=""

# Pipeline CLI (package is not pip-installed by requirements; set PYTHONPATH)
PYTHONPATH=src python -m citation_network.pipeline.runner --data data/sample/sample_papers.json [--dry-run]

# Regenerate the synthetic Barabási-Albert benchmark dataset
python scripts/generate_tier1_dataset.py --num-papers 5000 --output data/sample/tier1_papers.json
```

`make run-sample` appears in the Makefile help and README but **has no target**. Use the runner command above instead.

CI (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`, and `mypy src` on `src tests`, then pytest on Python 3.10 / Java 17. It runs on PRs to `main` and `feat/**`. Commits follow Conventional Commits with a scope, e.g. `feat(graph): ...` or `fix(als): ...`. Branches use the `feat/`, `fix/`, `perf/`, `docs/`, `refactor/`, and `test/` prefixes.

## Architecture

The data flows through layers under `src/citation_network/`. Each layer works on Spark DataFrames:

1. **`config/spark.py`**: `SparkSessionManager` builds the SparkSession from `conf/base/spark.yaml`, and falls back to hardcoded defaults if the file is missing. The path is relative, so code must run from the repo root. It skips `.master()` when `DATABRICKS_RUNTIME_VERSION` is set.
2. **`data/`**: `DataIngestionPipeline.process(path)` returns `(papers_df, citations_df)`.
   - It reads JSON with the explicit schema in `schemas.py` and auto-detects the layout. One record per line (the real AMiner dump: `[`, then records with leading commas, then `]`) is read as text + `from_json`, so the file splits across tasks. Pretty-printed sample files are read with `multiLine`, which uses a single task and would not fit a 12GB dump.
   - DBLP v12 stores `venue` as an object `{"raw": ...}`. The StringType schema keeps it as JSON text, and `extract_papers_df` unwraps `raw`. Numeric ids and references are read as strings.
   - It explodes `references` into `src -> dst` edges. It drops self-citations and dangling edges whose endpoints aren't in `papers_df`, because GraphFrames requires every edge endpoint to exist as a vertex.
   - `create_interactions_df` builds the implicit-feedback ALS matrix (author → cited paper, or paper → paper if there are no authors) with dense `user_idx`/`item_idx` ints.
3. **`graph/`**: `CitationGraphBuilder` wraps the DataFrames into a GraphFrame. `PageRankAnalyzer`, `CommunityDetector` (LPA), and `MotifAnalyzer` (reciprocal 2-cycles, PageRank anomalies) accept either a GraphFrame (`graph=`) or raw `vertices_df`/`edges_df`.
   - **Dual-path design:** if the `graph` object has the GraphFrames method (`pageRank`, `labelPropagation`, ...), they use it. Otherwise they run a native PySpark DataFrame implementation (power iteration, SQL-based LPA).
   - `graphframes` is **not** in `requirements.txt`, so local runs and CI always use the native fallback. Tests construct analyzers with `vertices_df`/`edges_df` for this reason. Keep both paths working and output columns identical (`id`, `global_pagerank`, `ppr_score`, `community`, ...).
   - PPR walks citations in both directions by default (`direction="both"`), so a seed with no in-dataset references (any old or foundational paper) still reaches the papers that build on it. GraphFrames PageRank is directed, so it is only used with `direction="out"`; "both" always runs natively.
   - Graph signals are judged against a null model, because raw scores mislead on real DBLP data. Research gaps (`find_research_gaps`) compare observed bridges between large communities with the configuration-model expectation, restricted to topically related pairs (IDF-weighted shared `fos`) with at least 10 expected bridges. Reciprocal pairs are classified as data error (year gap), self-citation (shared author id or normalized name), or REVIEW; cartels are author pairs that repeat across REVIEW pairs and have never co-authored. PageRank anomalies compare PageRank per in-graph citation with the median of its publication-year cohort, and verdicts take the 1% tails of each cohort. The top tail (with at least 3 citations) is a "hidden gem"; the bottom tail (with at least 10 citations, published from 2000) is the inflation suspect that `PredatoryRingDetector` reports.
   - Native iterative loops (PageRank, LPA) accept `checkpoint_dir`/`checkpoint_interval`. `utils/checkpoint.py` `LineageCheckpointer` writes intermediate results to Parquet and reads them back to stop the query plan from growing each iteration. This is required for real data on Databricks Serverless, which has no `cache()` or `setCheckpointDir`. With `checkpoint_dir=None`, the code is purely lazy, as before.
4. **`recommender/`**: `ALSRecommender` (MLlib ALS) and `HybridRanker`, which blends ALS + PPR + recency scores.
5. **`features/`**: these are the five product capabilities (paper rec, research gap, rising star, predatory ring, venue rec). `CitationNetworkPlatform` in `platform.py` is the facade over them.
   - Unlike `graph/`, several feature modules call GraphFrame methods directly with **no fallback**: `self.graph.pageRank`, `.labelPropagation`, `.find`. They need a real GraphFrame, which in practice means Databricks with the `graphframes` library installed.
6. **`pipeline/runner.py`**: CLI entrypoint. It currently only does ingestion, counts, and previews.

Other pieces:
- `conf/base/pipeline.yaml` holds algorithm hyperparameters (PageRank, ALS, hybrid weights, MLflow), but **no code loads it yet**. Defaults are duplicated as constructor arguments.
- `notebooks/*.py` are Databricks source-format notebooks (`# COMMAND ----------`, `# MAGIC`). They add `src/` to `sys.path` themselves. Ruff relaxes F821/E402/F401 for them.
- Real data flow on Databricks:
  - `notebooks/00_ingest_aminer.py` parses the raw dump once into Delta tables `aminer_raw` (bronze), then `papers` and `citations` (silver), under `workspace.default`.
  - Notebooks 02 and 03 read those tables on Databricks and raise if they are missing (they use `data/sample/` only when run locally). Notebook 03 saves `global_pagerank`, `communities` and `pagerank_anomalies`.
  - Notebook 00 drops all derived tables and graph checkpoints before rebuilding (`RESET_DERIVED`). The full run order and expected numbers are in `docs/runbook_real_data.md`.
- `streamlit_app/app.py` is a standalone pandas/plotly demo that reads `data/sample/sample_papers.json` directly. It doesn't use Spark or the `citation_network` package.
- `data/sample/sample_papers.json` is a tiny handcrafted fixture (ids `p_001`...) used by tests via the `sample_data_path` fixture. `tier1_papers.json` is the larger synthetic set. `raw.json` is a realistic sample extracted from Kaggle AMiner DBLP V12 (see `docs/dataset_sample_notes.md`). Real full datasets go in `data/raw/` (gitignored).
- Design docs: `docs/architecture.md` (system design), `docs/detailed_implementation_plan.md` (algorithm formulations and roadmap).

## Conventions

- Ruff line length is 100, the target is py310, and the rule sets are E/W/F/I/C4/B/UP. Use modern typing (`X | None`, `list[str]`).
- Tests are Spark integration tests. Each one builds its own SparkSession via `SparkSessionManager().build()` and calls `spark.stop()` in `finally`.

# Citation Network Recommender System 📚⚡

[![CI](https://github.com/PhongNguyenTrung/citation-network-recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/PhongNguyenTrung/citation-network-recommender-system/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5%2B%20%7C%204.2-orange.svg)](https://spark.apache.org/)
[![Databricks Serverless](https://img.shields.io/badge/Databricks-Serverless%20%2B%20Delta%20Lake-00A4E4.svg)](https://databricks.com/)

> **Big Data Recommender System & Graph Analytics Platform** built on **Apache Spark (Pure PySpark DataFrame Graph Engine + MLlib ALS + Delta Lake)** to analyze and recommend scientific literature at full **AMiner DBLP V12** scale (**4,894,081 papers**, **45,564,149 directed citation edges**).

---

## 🎯 Executive Summary

With hundreds of thousands of scientific publications released every month, researchers face severe information overload. Keyword search frequently misses foundational works or cross-disciplinary breakthroughs that use different terminology.

This project builds a distributed academic intelligence platform using a unified **Dual-Track Medallion Architecture**: **5 distinct capabilities** running on top of **one shared Apache Spark + Delta Lake infrastructure** (supporting both local execution and **Databricks Serverless Spark Connect**).

```text
   [AMiner DBLP V12: 4,894,081 papers | 45,564,149 citation edges]
                                  │
                    ┌─────────────┴─────────────┐
                    │   Delta Lake Silver Tables │
                    │  (papers, citations, ALS)  │
                    └─────────────┬─────────────┘
                                  │
            ┌─────────────────────┴─────────────────────┐
            ▼                                           ▼
   Track A: Pure DataFrame Graph Engine        Track B: Collaborative Filtering
   (PageRank, Multi-Seed PPR, LPA, Motifs      (MLlib ALS Implicit Feedback on
    with Parquet LineageCheckpointer)           42.23M Core Author-Paper Pairs)
            └─────────────────────┬─────────────────────┘
                                  │
       ┌───────────┬──────────────┼──────────────┬───────────┐
       ▼           ▼              ▼              ▼           ▼
  Feature 1    Feature 2      Feature 3      Feature 4   Feature 5
  📄 Hybrid    🧭 Research    🔮 Rising      🚨 Anomaly  🎯 Target
  Paper Rec    Gap Detector   Star Finder    & Cartel    Venue Rec
  (ALS+PPR)    (LPA + Null    (PageRank +    (2-Cycles + (ALS Factors +
               Config Model)  Velocity)      Cohort 1%)  Venue PR)
```

---

## 🌟 5 Core Capabilities

| # | Capability | Problem Solved | Core Algorithm / Spark Module |
|---|---|---|---|
| **1** | **📄 Hybrid Paper Recommender** | Personalized paper discovery from a researcher's citation history | **MLlib ALS (`rank=12`) + 1-Hop/2-Hop Personalized PageRank (PPR) + Recency Boost** |
| **2** | **🧭 Research Gap Detector** | Uncover under-explored interdisciplinary bridges between related communities | **Label Propagation (LPA) + Configuration Null Model (`bridge_ratio = observed / expected`)** |
| **3** | **🔮 Rising Star Predictor** | Detect high-impact recent papers and under-cited foundational works | **Cohort-Normalized PageRank Residual (`top 1%` per publication year) + Citation Velocity** |
| **4** | **🚨 Predatory & Cartel Detector**| Audit reciprocal citation rings and self-citation vs. suspicious mutual loops | **Graph Motif Finding (`(a)->(b)->(a)`) + Author Identity Normalization** |
| **5** | **🎯 Target Venue Recommender** | Recommend top conferences/journals matching a manuscript's bibliography | **ALS Item Factor Cosine Similarity + Venue PageRank Prestige** |

---

## 📊 Real Experimental Results on Full AMiner DBLP V12

All production benchmarks were executed on **Databricks Serverless (`Spark 4.2.0` Connect)** over the complete **AMiner DBLP V12** graph (**4,894,081 vertices**, **45,564,149 edges**, density $\rho \approx 1.9 \times 10^{-6}$).

### 1. Hybrid Recommender Ablation Study (`notebooks/04_hybrid_recommender.py`)
Evaluated using a strict **temporal split (`SPLIT_YEAR = 2018`)**: **37.81M** training citations ($< 2018$) and **7.05M** future test citations ($\ge 2018 \to < 2018$), ranking across the **entire ALS catalog of 373,213 papers** (no ground-truth injection into candidates) for $N = 150$ deterministically sampled active researchers (`2,112` future test citations, `68,381` retrieved candidate pairs, `Pool Recall = 21.79%`):

| Configuration | Weights $(\alpha, \beta, \gamma)$ | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---:|---:|---:|---:|
| **Baseline: Random** ($\mathbb{E}[\text{P@10}] = 0.000038$) | `—` | `0.0000` | `0.0000` | `0.0000` | `0.00%` |
| **Baseline: Popularity** (Top-10 train cited) | `—` | `0.0040` | `0.0027` | `0.0041` | `3.33%` |
| **Exp 2: CF-only (ALS)** | `(1.00, 0.00, 0.00)` | `0.0187` | `0.0130` | `0.0198` | `12.67%` |
| **Exp 1: Graph-only (PPR)** | `(0.00, 1.00, 0.00)` | `0.0273` | `0.0227` | `0.0314` | `22.00%` |
| **Exp 3: Hybrid (ALS + PPR) [Recommended]** | `(0.70, 0.30, 0.00)` | **`0.0333`** | **`0.0242`** | **`0.0381`** | `23.33%` |
| **Exp 4: Full Hybrid (ALS + PPR + Recency)** | `(0.65, 0.25, 0.10)` | `0.0320` | `0.0227` | `0.0347` | **`24.00%`** |

> **Key Finding & Paired Bootstrap ($B = 10{,}000$, $N = 150$, 95% CI):** Under full-catalog ranking across 373,213 papers, `Exp 2 (ALS)` exceeds the analytical Random baseline (`0.000038`) by **492×** and Popularity (`0.0040`) by **4.7×**; `Exp 1 (PPR)` exceeds them by **718×** and **6.8×**; and `Exp 3 (Hybrid ALS + PPR)` achieves **876×** Random and **8.3×** Popularity. In paired user bootstrap tests, `Exp 3` significantly outperforms `ALS-only` (**+78.1%** Precision@10, $\Delta = +0.0147$, 95% CI `[+0.0047, +0.0247]`), whereas its **+22.0%** observed sample gain over `PPR-only` ($\Delta = +0.0060$, 95% CI `[-0.0060, +0.0187]`) and the difference between `PPR-only` and `ALS-only` ($\Delta = +0.0087$, 95% CI `[-0.0060, +0.0227]`) have confidence intervals crossing zero at $N = 150$. Adding publication recency (`Exp 4`) slightly lowers `Precision@10` (`0.0320` vs `0.0333`) and `NDCG@10` (`0.0347` vs `0.0381`) while increasing `HitRate@10` by only 1 researcher (`36/150` vs `35/150`, $\Delta\text{P@10} = -0.0013$ `[-0.0053, +0.0027]`), so **Recency does not improve ranking quality and `Exp 3: Hybrid (ALS + PPR)` is the recommended configuration**.

### 2. Multi-Tier Scalability Benchmark (`notebooks/05_scalability_benchmark.py`)

| Dataset Tier | Papers ($V$) | Citation Edges ($E$) | ALS Interactions | Global PageRank (15 iter) | Community LPA (5 iter) | ALS Fit (`rank=12`) | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1 (`year ≤ 2005`)** | `1,259,385` | `7,294,520` | `7,822,327` | `44.0s` (`165K` edges/s) | `28.4s` (`257K` edges/s) | `40.0s` (`196K` int/s) | **`112.4s`** |
| **Tier 2 (`year ≤ 2012`)** | `2,761,610` | `20,765,818` | `22,273,874` | `46.9s` (`443K` edges/s) | `57.6s` (`361K` edges/s) | `70.8s` (`314K` int/s) | **`175.3s`** |
| **Tier 3 (`Full DBLP V12`)** | `4,894,081` | `45,564,149` | `42,230,238` | `68.8s` (`662K` edges/s) | `98.7s` (`462K` edges/s) | `108.5s` (`389K` int/s) | **`276.0s`** |

> **Sub-Linear Scaling:** When graph size increases by **6.25×** (`7.29M` $\to$ `45.56M` edges), total distributed execution time grows by only **2.46×** (`112.4s` $\to$ `276.0s`), while PageRank throughput scales **4.0×** (`165K` $\to$ `662K` edges/sec). In contrast, an in-memory single-node `NetworkX DiGraph` is estimated at **~25.5 GB RAM**, exceeding the RAM of standard 16–24 GB machines.

---

## 🏗️ Repository Architecture

```text
citation-network-recommender-system/
├── .github/workflows/            # CI pipeline (Ruff, Mypy, Pytest, Gitleaks)
├── .streamlit/config.toml        # Dual Light/Dark dense dashboard theme configuration
├── conf/
│   ├── base/                     # Spark & pipeline YAML configurations
│   └── databricks/               # Databricks cluster configuration
├── data/
│   └── sample/
│       ├── dblp_v12_snapshot.json # Real DBLP V12 subgraph & pre-computed Databricks outputs
│       ├── raw.json               # 10,000-paper DBLP V12 slice for local Spark testing
│       └── sample_papers.json     # Lightweight unit-test fixture
├── docs/
│   ├── architecture.md           # System architecture & Mermaid flowcharts
│   ├── progress.md               # Project progress tracker & experimental changelog
│   ├── runbook_real_data.md      # Runbook for Databricks Serverless execution
│   └── report/                   # LaTeX slides & Vietnamese Final Technical Report (PDF)
├── notebooks/
│   ├── 00_ingest_aminer.py       # Bronze JSON -> Silver Delta tables (papers, citations)
│   ├── 01_databricks_quickstart.py # End-to-end quickstart pipeline walkthrough
│   ├── 02_eda_aminer.py          # Power-law degree analysis & temporal integrity checks
│   ├── 03_graph_analytics.py     # PageRank, PPR, LPA gaps & cartel anomaly audit
│   ├── 04_hybrid_recommender.py  # Temporal split, MLlib ALS, Hybrid Ranker & Ablation
│   ├── 04a_als_smoke_test.py     # Serverless MLlib Connect 100 MB & gRPC verification
│   └── 05_scalability_benchmark.py # 3-Tier Spark scalability vs Single-Node benchmark
├── src/citation_network/
│   ├── config/                   # SparkSession factory & environment manager
│   ├── data/                     # Ingestion pipeline, k-core filter & explicit SQL schemas
│   ├── graph/                    # Pure DataFrame PageRank, PPR, LPA, Motifs & Checkpointer
│   ├── recommender/              # MLlib ALS (zip_with dot-product) & Min-Max HybridRanker
│   ├── features/                 # 5 analytics capabilities & AcademicIntelligencePlatform
│   ├── pipeline/                 # CLI pipeline runner
│   └── utils/                    # Logging & Top-K ranking metrics (P@K, R@K, NDCG@K, HitRate@K)
├── streamlit_app/
│   └── app.py                    # Interactive ECharts dashboard (Snapshot + Live Databricks)
└── tests/                        # Comprehensive Pytest unit & integration test suite
```

---

## 🚀 Getting Started

### 1. Environment Setup

```bash
git clone https://github.com/PhongNguyenTrung/citation-network-recommender-system.git
cd citation-network-recommender-system

# Create Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# Install development & local Spark dependencies
make install-dev

# Or create Python 3.12 venv for Live Databricks Connect mode
make install-databricks
```

### 2. Run Interactive Streamlit Demo (`streamlit_app/app.py`)

The Streamlit application features an interactive **ECharts** dashboard with two data modes:
- **DBLP V12 Snapshot (Instant Local)**: Loads pre-computed Databricks Serverless results on real DBLP V12 papers (`data/sample/dblp_v12_snapshot.json`) with zero cloud setup required.
- **Live Databricks Serverless**: Connects directly to `workspace.default` Delta tables (`papers`, `citations`, `global_pagerank`, `als_user_factors`, `als_item_factors`) via `databricks-connect==17.3.15` for real-time hybrid recommendation on any researcher ID.

```bash
make run-demo
# Open http://localhost:8501 in your browser
```

### 3. Run Quality Checks & Unit Tests

```bash
make lint       # Ruff linter + format check
make typecheck  # Mypy static type verification
make test       # Pytest unit test suite
```

---

## 📄 License & Author

- **License**: Distributed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) for details.
- **Author**: **Nguyễn Trung Phong** (`MSSV: 2570047` · [@PhongNguyenTrung](https://github.com/PhongNguyenTrung))
- **Advisor**: **PGS.TS. Thoại Nam**
- **Institution**: Faculty of Computer Science & Engineering – Ho Chi Minh City University of Technology (**HCMUT – VNU-HCM**)

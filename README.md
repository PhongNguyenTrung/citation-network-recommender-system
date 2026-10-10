# Citation Network Recommender System 📚⚡

[![CI](https://github.com/PhongNguyenTrung/citation-network-recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/PhongNguyenTrung/citation-network-recommender-system/actions/workflows/ci.yml)
[![CodeQL](https://github.com/PhongNguyenTrung/citation-network-recommender-system/actions/workflows/codeql.yml/badge.svg)](https://github.com/PhongNguyenTrung/citation-network-recommender-system/actions/workflows/codeql.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5%2B-orange.svg)](https://spark.apache.org/)
[![Databricks Ready](https://img.shields.io/badge/Databricks-Certified%20Architecture-00A4E4.svg)](https://databricks.com/)

> **Big Data Recommender System & Graph Analytics Platform** built on **Apache Spark 3.x (GraphX / GraphFrames + MLlib ALS)** to analyze large-scale citation networks (AMiner DBLP: 4.9M papers, 45.5M citation edges).

---

## 🎯 Executive Summary

With hundreds of thousands of scientific publications released every month, researchers face severe information overload. This project builds an enterprise-grade academic intelligence platform using a unified **"Swiss Army Knife" architecture**: 5 distinct capabilities running on top of **one shared distributed Spark infrastructure**.

```
[AMiner DBLP V12: 4.9M papers, 45.5M citation edges]
                        │
          ┌─────────────┴─────────────┐
          │      Spark GraphX         │
          │      + MLlib ALS          │
          │   (Shared Infrastructure) │
          └─────────────┬─────────────┘
                        │
     ┌───────┬──────────┼──────────┬──────────┐
     ▼       ▼          ▼          ▼          ▼
Feature 1  Feature 2  Feature 3  Feature 4  Feature 5
📄 Paper   🧭 Research  🔮 Rising   🚨 Predatory  🎯 Venue
   Rec        Gap         Star       Detector      Rec
 (ALS+PPR) (Community  (Authority   (Cycles +    (Item
            Detection) + Velocity)  Anomaly)   Embedding)
```

---

## 🌟 5 Core Capabilities

| # | Capability | Problem Solved | Core Algorithm / Spark Module |
|---|---|---|---|
| **1** | **📄 Paper Recommender** | Tailored paper discovery based on reading history | **MLlib ALS + GraphFrames Personalized PageRank (PPR)** |
| **2** | **🧭 Research Gap Detector** | Uncover high-potential, under-explored interdisciplinary fields | **Label Propagation Community Detection + Cross-Cluster Density** |
| **3** | **🔮 Rising Star Predictor** | Detect emerging breakthrough papers before viral citation count | **Authority Scoring (PageRank weighted citations) + Citation Velocity** |
| **4** | **🚨 Predatory Ring Detector**| Identify fraudulent mutual citation cartels | **Graph Motif Finding (2-cycles) + PageRank Discrepancy Anomaly** |
| **5** | **🎯 Target Venue Recommender** | Recommend best-fit conferences/journals for paper submission | **Reference Item Factors Cosine Similarity + Venue PageRank Prestige** |

---

## 🏗️ Repository Architecture

```
citation-network-recommender-system/
├── .github/
│   ├── ISSUE_TEMPLATE/           # Bug report & feature request YAML templates
│   ├── workflows/
│   │   ├── ci.yml                # Lint, format, type check, unit tests & secret scan
│   │   └── codeql.yml            # Automated CodeQL security analysis
│   ├── CODEOWNERS                # Repository code ownership rules
│   └── pull_request_template.md  # Standardized PR review checklist
├── conf/
│   ├── base/
│   │   ├── spark.yaml            # Spark driver, memory, and partition configurations
│   │   └── pipeline.yaml         # Dataset paths, hyperparams, MLflow settings
│   └── databricks/
│       └── cluster_config.json   # Databricks Runtime 14.3 LTS cluster specification
├── data/
│   ├── raw/                      # Raw datasets (excluded from git)
│   ├── processed/                # Transformed Delta / Parquet tables (excluded from git)
│   └── sample/
│       └── sample_papers.json    # Lightweight mock AMiner dataset for testing
├── docs/
│   ├── architecture.md               # System architecture & Mermaid flowcharts
│   ├── detailed_implementation_plan.md # 9-week detailed WBS, math formulas & benchmark
│   └── seminar_plan.md               # Course seminar roadmap & Q&A defense
├── notebooks/                    # EDA, demonstration & Databricks export notebooks
├── src/
│   └── citation_network/
│       ├── config/               # SparkSession factory & environment manager
│       ├── data/                 # Ingestion pipeline & explicit Spark SQL schemas
│       ├── graph/                # Graph builder, Global PageRank & Personalized PageRank
│       ├── recommender/          # MLlib ALS collaborative filtering & Hybrid ranker
│       ├── features/             # 5 analytics modules & unified platform facade
│       ├── pipeline/             # Automated pipeline runner & CLI entrypoint
│       └── utils/                # Structured logging, evaluation metrics (NDCG, Recall)
├── tests/                        # Comprehensive Pytest suite
├── .editorconfig                 # IDE formatting standards
├── .gitattributes                # Line endings (LF) normalization
├── .gitignore                    # Enterprise PySpark, Big Data & MLflow ignore patterns
├── .pre-commit-config.yaml       # Pre-commit quality hooks
├── CHANGELOG.md                  # Semantic Versioning change log
├── CONTRIBUTING.md               # Contribution guidelines & Conventional Commits
├── LICENSE                       # Apache License 2.0
├── Makefile                      # Developer workflow orchestration
└── pyproject.toml                # Project metadata & tool settings (Ruff, Mypy, Pytest)
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python**: 3.10+
- **Java**: OpenJDK 11 or 17 (required for Apache Spark)
- **Git**

### 2. Environment Setup

```bash
# Clone the repository
git clone https://github.com/PhongNguyenTrung/citation-network-recommender-system.git
cd citation-network-recommender-system

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install development dependencies and configure pre-commit
make install-dev
```

### 3. Verification & Local Pipeline Run

Execute the pipeline on the included sample dataset:

```bash
# Run unit tests
make test

# Execute sample pipeline
make run-sample
```

---

## 📊 Dataset: AMiner DBLP V12

The project supports tiered dataset scales:

- **Tier 1 (Development / Testing)**: `data/sample/sample_papers.json` (Included in repo)
- **Tier 2 (Demo / Seminar)**: Full AMiner DBLP V12 (~4.9M papers, 45.5M citation edges). [Download from Kaggle](https://www.kaggle.com/datasets/mathurinache/citation-network-dataset).
- **Tier 3 (Scalability Stress Test)**: AMiner Latest (>10.3M papers, 104M edges).

Place downloaded dataset files into `data/raw/` (ignored by git to prevent committing large binaries).

---

## 💻 Local PySpark Execution & Optimization

The platform is engineered to execute directly on local developer workstations and lab machines without cloud dependencies:
- **Zero-Cloud Requirement**: Runs seamlessly on local multi-core CPUs via `local[*]`.
- **Memory Optimization**: Employs `KryoSerializer`, explicit schema definitions, partition tuning (`spark.sql.shuffle.partitions = 8-16` for development), and iterative graph checkpointing.
- **Detailed Roadmap & Formulations**: See comprehensive guide in [docs/detailed_implementation_plan.md](docs/detailed_implementation_plan.md).

---

## ☁️ Optional: Databricks Deployment

1. Create a cluster on **Databricks Community Edition** (or Databricks on AWS/Azure/GCP).
2. Configure cluster using settings from [conf/databricks/cluster_config.json](conf/databricks/cluster_config.json):
   - **Runtime**: `14.3 LTS (Apache Spark 3.5.0, Scala 2.12)`
   - **Spark Config**:
     ```properties
     spark.sql.shuffle.partitions 400
     spark.serializer org.apache.spark.serializer.KryoSerializer
     ```
3. Install PyPI library: `graphframes==0.8.3` and `delta-spark==3.2.0`.
4. Import repository via Databricks Repos / Git Integration.

---

## 📈 Evaluation & Benchmarks

The system is evaluated across standard recommender & graph metrics:
- **Accuracy**: RMSE, MAE on interaction predictions.
- **Top-K Ranking Quality**: Precision@10, Recall@10, and Normalized Discounted Cumulative Gain (NDCG@10).
- **Scalability**: Training time scaling across Tier 1, Tier 2, and Tier 3 datasets against single-machine baselines.

---

## 🛡️ Enterprise Governance & Quality Gates

This repository adheres to enterprise software standards:
- **Code Formatting & Linting**: Enforced via [Ruff](https://astral.sh/ruff) (`make lint && make format`).
- **Static Typing**: Enforced via [Mypy](https://mypy-lang.org/) (`make typecheck`).
- **Security & Secret Scanning**: Automated on every push using [Gitleaks](https://github.com/gitleaks/gitleaks) and [GitHub CodeQL](https://codeql.github.com/).
- **Branch Protection**: All pull requests must pass automated CI checks and code review approvals before merging.

---

## 📄 License

Distributed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) for details.

---

## 👥 Authors & Maintainers

- **Phong Nguyen Trung** ([@PhongNguyenTrung](https://github.com/PhongNguyenTrung))
- HPC Lab – Department of Computer Science & Engineering – Ho Chi Minh City University of Technology (HCMUT)

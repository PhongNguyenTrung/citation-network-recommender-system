# Architecture & Technical Design

## 1. System Overview

The **Citation Network Recommender System** is an enterprise-grade Big Data platform designed to analyze massive scholarly citation networks (such as the AMiner DBLP dataset with 4.9+ million papers and 45+ million citation edges).

The core architectural paradigm is the **"Swiss Army Knife" design**: multiple high-value analytics features share a unified data ingestion pipeline, graph representation, and collaborative filtering embedding layer on Apache Spark.

```mermaid
flowchart TD
    subgraph Storage ["Data Sources & Storage"]
        Raw["AMiner DBLP V12<br/>4.9M papers / 45M edges"]
        Delta["Delta Lake / Parquet<br/>papers_df & citations_df"]
    end

    subgraph SparkCore ["Shared Apache Spark 3.x Infrastructure"]
        Ingest["Data Ingestion & Explicit Schema Validation"]
        GraphCore["GraphFrames / Spark GraphX<br/>Distributed Citation Graph"]
        ALSCore["Spark MLlib ALS<br/>Implicit Feedback Matrix Factorization"]
        PPRCore["Personalized PageRank<br/>User Seed Biasing Engine"]
    end

    subgraph Platform ["5 Enterprise Analytics Capabilities"]
        F1["📄 1. Hybrid Paper Recommender<br/>(ALS + PPR + Recency Boost)"]
        F2["🧭 2. Research Gap Detector<br/>(Label Propagation + Bridge Density)"]
        F3["🔮 3. Rising Star Predictor<br/>(Authority Score + Citation Velocity)"]
        F4["🚨 4. Predatory Ring Detector<br/>(Graph Cycles + PageRank Anomalies)"]
        F5["🎯 5. Target Venue Recommender<br/>(Item Embeddings + Venue Prestige)"]
    end

    Raw --> Ingest
    Ingest --> Delta
    Delta --> GraphCore
    Delta --> ALSCore
    GraphCore --> PPRCore

    PPRCore --> F1
    ALSCore --> F1
    GraphCore --> F2
    GraphCore --> F3
    GraphCore --> F4
    ALSCore --> F5
    GraphCore --> F5
```

---

## 2. Shared Pipeline Components

### 2.1 Ingestion & Normalization (`src/citation_network/data`)
- **Explicit Schemas**: Prevents runtime overhead of full JSON schema inference over millions of records.
- **Bi-relational Modeling**:
  - `papers_df`: Attributes including `id`, `title`, `year`, `venue`, `n_citation`, `fos`, `keywords`.
  - `citations_df`: Directed citation pairs `src` -> `dst` filtered to remove self-citations.

### 2.2 Graph Modeling & PageRank (`src/citation_network/graph`)
- **Global PageRank**: Computes prestige score across all papers.
- **Personalized PageRank (PPR)**: Sets `sourceId` or reset probabilities biased towards user-read papers, yielding topic-tailored ranking.

### 2.3 Collaborative Filtering (`src/citation_network/recommender`)
- **MLlib ALS**: Scalable Alternating Least Squares with implicit feedback.
- **Co-citation Proxy**: Papers co-cited in reference lists act as implicit co-interest signals.
- **Hybrid Ranker**: Integrates ALS latent scores with graph authority and recency decay.

---

## 3. Scalability & Databricks Execution

| Component | Single Machine (Local) | Databricks Cluster (Distributed) |
|---|---|---|
| Graph Analytics | Memory overflow on NetworkX (>20GB) | GraphFrames distributed across worker nodes |
| ALS Training | OOM during matrix decomposition | Parallel block ALS partitions via Spark MLlib |
| Storage Format | Local JSON files | Snappy-compressed Parquet / Delta Lake |
| Experiment Tracking | Local filesystem | Databricks Managed MLflow with auto-logging |

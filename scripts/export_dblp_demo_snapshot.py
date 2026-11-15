"""Export a compact real-data snapshot from Databricks Delta tables for the Streamlit demo app."""

import json
import os
import sys

import pyspark.sql.functions as F

possible_roots = [os.path.abspath(".."), os.path.abspath(".")]
for root in possible_roots:
    src_dir = os.path.join(root, "src")
    if os.path.exists(src_dir) and src_dir not in sys.path:
        sys.path.append(src_dir)
        repo_root = root
        break
else:
    repo_root = os.path.abspath(".")

if "spark" not in globals():
    from citation_network.config.spark import SparkSessionManager

    spark = SparkSessionManager().build()

TARGET_SCHEMA = "workspace.default"
papers_df = spark.table(f"{TARGET_SCHEMA}.papers")
citations_df = spark.table(f"{TARGET_SCHEMA}.citations")
pr_df = spark.table(f"{TARGET_SCHEMA}.global_pagerank")
anom_df = spark.table(f"{TARGET_SCHEMA}.pagerank_anomalies")

# 1. Select iconic + well-connected AI/Systems/Theory papers from DBLP V12
TARGET_IDS = [
    "2041404167",  # Shannon 1949 - Mathematical Theory of Communication
    "2036265926",  # Cook 1971 - Complexity of theorem-proving procedures
    "1655990431",  # Aho, Hopcroft, Ullman 1974 - Design and Analysis of Computer Algorithms
    "2156186849",  # Diffie & Hellman 1976 - New Directions in Cryptography
    "1996360405",  # RSA 1978 - Public-key cryptosystems
    "2163605009",  # ImageNet 2009 / CVPR
    "2117539524",  # AlexNet 2012
    "2194775991",  # ResNet 2016
    "2963403868",  # Attention Is All You Need 2017
]

# Find top 35 high-PageRank papers from 2005-2020 with non-empty venue and fos
top_modern_rows = (
    papers_df.filter(
        F.col("year").between(2005, 2020)
        & F.col("venue").isNotNull()
        & (F.col("venue") != "Unknown")
        & (F.col("venue") != "")
        & (F.size("fos") >= 2)
    )
    .join(pr_df, on="id", how="inner")
    .sort(F.col("global_pagerank").desc())
    .limit(35)
    .select("id")
    .collect()
)

seed_ids = list({r.id for r in top_modern_rows} | set(TARGET_IDS))

# Also include direct neighbors among top cited papers so the subgraph has dense internal edges
nbr_rows = (
    citations_df.filter(F.col("src").isin(seed_ids))
    .groupBy("dst")
    .agg(F.count("*").alias("shared_cnt"))
    .filter(F.col("shared_cnt") >= 2)
    .sort(F.col("shared_cnt").desc())
    .limit(25)
    .collect()
)
all_ids = list(set(seed_ids) | {r.dst for r in nbr_rows})

sub_edges_rows = (
    citations_df.filter(F.col("src").isin(all_ids) & F.col("dst").isin(all_ids))
    .select("src", "dst")
    .collect()
)
refs_by_src: dict[str, list[str]] = {}
for r in sub_edges_rows:
    refs_by_src.setdefault(r.src, []).append(r.dst)

sub_papers_rows = (
    papers_df.filter(F.col("id").isin(all_ids))
    .join(pr_df, on="id", how="left")
    .select("id", "title", "venue", "year", "n_citation", "authors", "fos", "global_pagerank")
    .collect()
)

papers_list = []
for r in sub_papers_rows:
    authors = (
        [{"id": str(a.id or ""), "name": str(a.name or "")} for a in (r.authors or [])[:6]]
        if r.authors
        else []
    )
    keywords = (
        [str(f.name) for f in sorted(r.fos, key=lambda x: x.w or 0.0, reverse=True)[:6] if f.name]
        if r.fos
        else []
    )
    papers_list.append(
        {
            "id": str(r.id),
            "title": str(r.title or "Untitled"),
            "venue": str(r.venue or "Unknown"),
            "year": int(r.year or 2015),
            "n_citation": int(r.n_citation or 0),
            "authors": authors,
            "keywords": keywords,
            "references": refs_by_src.get(str(r.id), []),
            "global_pagerank": float(r.global_pagerank or 0.0),
        }
    )

papers_list.sort(key=lambda x: x["global_pagerank"], reverse=True)

# 2. Extract top PageRank Anomalies (Hidden Gems & Inflation Suspects)
gems_rows = (
    anom_df.filter(F.col("verdict").contains("Hidden Gem"))
    .sort(F.col("anomaly_ratio").desc())
    .limit(6)
    .collect()
)
suspects_rows = (
    anom_df.filter(F.col("verdict").contains("Inflation Suspect") & (F.col("year") >= 2005))
    .sort(F.col("anomaly_ratio").asc())
    .limit(6)
    .collect()
)

anomalies_list = []
for r in list(suspects_rows) + list(gems_rows):
    d = r.asDict()
    cites_val = d.get("citations") if d.get("citations") is not None else d.get("in_citations", 0)
    anomalies_list.append(
        {
            "Paper ID": str(d.get("id", "")),
            "Title": str(d.get("title", "")),
            "Venue": str(d.get("venue") or "Unknown"),
            "Year": int(d.get("year") or 0),
            "Citations": int(cites_val or 0),
            "Observed PageRank": float(d.get("global_pagerank") or 0.0),
            "Anomaly Ratio": f"{float(d.get('anomaly_ratio') or 0.0):.2f}x",
            "Verdict": str(d.get("verdict", "")),
        }
    )

snapshot = {
    "dataset_name": "AMiner DBLP V12 (Databricks Serverless Snapshot)",
    "corpus_stats": {
        "total_papers": 4894081,
        "total_edges": 45564149,
        "density": 1.902e-6,
        "spearman_r": 0.8977,
        "als_interactions": 42230238,
        "als_users": 430930,
        "als_items": 373213,
        "als_model_mb": 38.6,
        "communities_total": 876981,
        "communities_large": 547,
        "reciprocal_total": 87396,
        "reciprocal_self": 49973,
        "reciprocal_review": 24167,
        "reciprocal_error": 13256,
        "suspicious_author_pairs": 10297,
    },
    "ablation_study": [
        {
            "Experiment": "Baseline: Random",
            "Weights (α, β, γ)": "—",
            "Precision@10": 0.0,
            "Recall@10": 0.0,
            "NDCG@10": 0.0,
            "HitRate@10": 0.0,
        },
        {
            "Experiment": "Baseline: Popularity",
            "Weights (α, β, γ)": "—",
            "Precision@10": 0.0040,
            "Recall@10": 0.0027,
            "NDCG@10": 0.0041,
            "HitRate@10": 0.0333,
        },
        {
            "Experiment": "Exp 1: Graph-only (PPR)",
            "Weights (α, β, γ)": "(0.00, 1.00, 0.00)",
            "Precision@10": 0.0273,
            "Recall@10": 0.0227,
            "NDCG@10": 0.0313,
            "HitRate@10": 0.2200,
        },
        {
            "Experiment": "Exp 2: CF-only (ALS)",
            "Weights (α, β, γ)": "(1.00, 0.00, 0.00)",
            "Precision@10": 0.0187,
            "Recall@10": 0.0130,
            "NDCG@10": 0.0198,
            "HitRate@10": 0.1267,
        },
        {
            "Experiment": "Exp 3: Hybrid (ALS + PPR)",
            "Weights (α, β, γ)": "(0.70, 0.30, 0.00)",
            "Precision@10": 0.0333,
            "Recall@10": 0.0242,
            "NDCG@10": 0.0381,
            "HitRate@10": 0.2333,
        },
        {
            "Experiment": "Exp 4: Hybrid + Recency Boost",
            "Weights (α, β, γ)": "(0.65, 0.25, 0.10)",
            "Precision@10": 0.0320,
            "Recall@10": 0.0227,
            "NDCG@10": 0.0347,
            "HitRate@10": 0.2400,
        },
    ],
    "scalability_benchmark": [
        {
            "Tier": "Tier 1 (≤ 2005)",
            "Papers (V)": 1259385,
            "Edges (E)": 7294520,
            "ALS Interactions": 7822327,
            "PageRank (s)": 44.0,
            "LPA (s)": 28.4,
            "ALS Fit (s)": 40.0,
            "Total (s)": 112.4,
        },
        {
            "Tier": "Tier 2 (≤ 2012)",
            "Papers (V)": 2761610,
            "Edges (E)": 20765818,
            "ALS Interactions": 22273874,
            "PageRank (s)": 46.9,
            "LPA (s)": 57.6,
            "ALS Fit (s)": 70.8,
            "Total (s)": 175.3,
        },
        {
            "Tier": "Tier 3 (Full DBLP V12)",
            "Papers (V)": 4894081,
            "Edges (E)": 45564149,
            "ALS Interactions": 42230238,
            "PageRank (s)": 68.8,
            "LPA (s)": 98.7,
            "ALS Fit (s)": 108.5,
            "Total (s)": 276.0,
        },
    ],
    "case_study_researcher": {
        "user_id": "2343918166",
        "domain": "Computer Vision & Deep Learning (Rank 150/150 in Full-Catalog Eval; Hit dist: 0-hit: 114, 1-hit: 27, 2-hit: 7, 3-hit: 1, 4-hit: 1)",
        "n_test_citations": 19,
        "hits_at_10": 4,
        "recommendations": [
            {
                "rank": 1,
                "id": "2117539524",
                "title": "ImageNet Large Scale Visual Recognition Challenge",
                "venue": "International Journal of Computer Vision",
                "year": 2015,
                "als_score": 1.0000,
                "ppr_score": 0.9191,
                "recency_score": 0.6000,
                "hybrid_score": 0.9398,
                "is_hit": True,
            },
            {
                "rank": 2,
                "id": "2102605133",
                "title": "Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation",
                "venue": "Computer Vision and Pattern Recognition",
                "year": 2014,
                "als_score": 0.9839,
                "ppr_score": 0.9987,
                "recency_score": 0.4000,
                "hybrid_score": 0.9292,
                "is_hit": False,
            },
            {
                "rank": 3,
                "id": "2949650786",
                "title": "Deep Residual Learning for Image Recognition",
                "venue": "Computer Vision and Pattern Recognition",
                "year": 2015,
                "als_score": 0.9875,
                "ppr_score": 0.7598,
                "recency_score": 0.6000,
                "hybrid_score": 0.8918,
                "is_hit": True,
            },
            {
                "rank": 4,
                "id": "2155893237",
                "title": "Caffe: Convolutional Architecture for Fast Feature Embedding",
                "venue": "ACM Multimedia",
                "year": 2014,
                "als_score": 0.9909,
                "ppr_score": 0.8044,
                "recency_score": 0.4000,
                "hybrid_score": 0.8852,
                "is_hit": True,
            },
            {
                "rank": 5,
                "id": "2194775991",
                "title": "Deep Residual Learning for Image Recognition",
                "venue": "CVPR",
                "year": 2016,
                "als_score": 0.9500,
                "ppr_score": 0.7287,
                "recency_score": 0.8000,
                "hybrid_score": 0.8797,
                "is_hit": False,
            },
            {
                "rank": 6,
                "id": "2097117768",
                "title": "Going deeper with convolutions",
                "venue": "Computer Vision and Pattern Recognition",
                "year": 2015,
                "als_score": 0.9909,
                "ppr_score": 0.6883,
                "recency_score": 0.6000,
                "hybrid_score": 0.8762,
                "is_hit": False,
            },
            {
                "rank": 7,
                "id": "1677182931",
                "title": "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification",
                "venue": "International Conference on Computer Vision",
                "year": 2015,
                "als_score": 0.9173,
                "ppr_score": 0.7633,
                "recency_score": 0.6000,
                "hybrid_score": 0.8471,
                "is_hit": False,
            },
            {
                "rank": 8,
                "id": "2168356304",
                "title": "Object Detection with Discriminatively Trained Part-Based Models",
                "venue": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
                "year": 2010,
                "als_score": 0.9615,
                "ppr_score": 0.8791,
                "recency_score": 0.0000,
                "hybrid_score": 0.8447,
                "is_hit": False,
            },
            {
                "rank": 9,
                "id": "2163605009",
                "title": "ImageNet Classification with Deep Convolutional Neural Networks",
                "venue": "Neural Information Processing Systems",
                "year": 2012,
                "als_score": 0.9985,
                "ppr_score": 0.7800,
                "recency_score": 0.0000,
                "hybrid_score": 0.8440,
                "is_hit": True,
            },
            {
                "rank": 10,
                "id": "2108598243",
                "title": "ImageNet: A large-scale hierarchical image database",
                "venue": "Computer Vision and Pattern Recognition",
                "year": 2009,
                "als_score": 0.9715,
                "ppr_score": 0.8361,
                "recency_score": 0.0000,
                "hybrid_score": 0.8405,
                "is_hit": False,
            },
        ],
    },
    "research_gaps": [
        {
            "Domain A": "Community #110175884 (1,277 papers · Data Mining & Algorithms)",
            "Domain B": "Community #137285897 (1,624 papers · Pattern Recognition & ML)",
            "Semantic Similarity": 0.89,
            "Bridge Citations": 0,
            "Expected Bridges": 20.6,
            "Gap Score": 0.89,
            "Discovered Opportunity": "Shared Topics: Algorithm, Machine learning, Pattern recognition (20.6 expected bridges vs 0 observed)",
            "Urgency": "High breakthrough potential",
        },
        {
            "Domain A": "Community #138290785 (1,359 papers · Discrete Math & Theory)",
            "Domain B": "Community #1512015702 (1,170 papers · Theoretical CS & Algorithms)",
            "Semantic Similarity": 0.86,
            "Bridge Citations": 0,
            "Expected Bridges": 20.0,
            "Gap Score": 0.86,
            "Discovered Opportunity": "Shared Topics: Algorithm, Discrete mathematics, Theoretical computer science (20.0 expected bridges vs 0 observed)",
            "Urgency": "Immediate first-mover advantage",
        },
        {
            "Domain A": "Community #108678471 (1,228 papers · Data Mining Foundations)",
            "Domain B": "Community #110175884 (1,277 papers · Algorithmic Graph Mining)",
            "Semantic Similarity": 0.83,
            "Bridge Citations": 0,
            "Expected Bridges": 13.2,
            "Gap Score": 0.83,
            "Discovered Opportunity": "Shared Topics: Algorithm, Data mining, Theoretical computer science (13.2 expected bridges vs 0 observed)",
            "Urgency": "Emerging cross-discipline",
        },
        {
            "Domain A": "Community #1001130741 (1,252 papers · Computer Vision)",
            "Domain B": "Community #1036054171 (1,432 papers · Statistical Pattern Recognition)",
            "Semantic Similarity": 0.79,
            "Bridge Citations": 0,
            "Expected Bridges": 6.9,
            "Gap Score": 0.79,
            "Discovered Opportunity": "Shared Topics: Computer vision, Machine learning, Pattern recognition (6.9 expected bridges vs 0 observed)",
            "Urgency": "High societal impact",
        },
        {
            "Domain A": "Community #1039749162 (1,497 papers · Distributed Computing)",
            "Domain B": "Community #1588462524 (1,040 papers · Real-Time Packet Networks)",
            "Semantic Similarity": 0.76,
            "Bridge Citations": 0,
            "Expected Bridges": 6.6,
            "Gap Score": 0.76,
            "Discovered Opportunity": "Shared Topics: Computer network, Distributed computing, Network packet, Real-time computing",
            "Urgency": "Emerging cross-discipline",
        },
    ],
    "papers": papers_list,
    "anomalies": anomalies_list,
}

out_path = os.path.join(repo_root, "data", "sample", "dblp_v12_snapshot.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(snapshot, f, indent=2, ensure_ascii=False)

print(
    f"✅ Exported DBLP V12 snapshot to {out_path}: "
    f"{len(papers_list)} papers, {sum(len(p['references']) for p in papers_list)} internal edges, "
    f"{len(anomalies_list)} anomalies."
)

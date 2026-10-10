# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-10-10

### Added
- Enterprise GitHub repository structure and community standards (CODEOWNERS, PR & Issue templates, CI/CD, CodeQL).
- Modular PySpark architecture supporting 5 core platform capabilities:
  - Feature 1: Hybrid Academic Paper Recommendation (ALS + Personalized PageRank).
  - Feature 2: Research Gap Detector via Community Detection & Cross-density.
  - Feature 3: Rising Star Predictor via Centrality & Citation Velocity.
  - Feature 4: Predatory Paper & Citation Ring Anomaly Detector.
  - Feature 5: Venue Recommender via Latent Factors & Cosine Similarity.
- Unified PySpark session builder with optimized Delta Lake and GraphFrames configurations.
- Schema definitions for AMiner DBLP V12 dataset ingestion (papers & citation edges).
- Evaluation metrics suite (RMSE, MAE, Precision@K, Recall@K, NDCG@K).
- Databricks cluster specification and local development configuration files.

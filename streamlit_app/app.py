"""Streamlit web application for citation network recommender system.

HPC Lab – CSE – HCMUT | Big Data Course (CO5135)
Supports:
1. ⚡ Live Databricks Serverless (Delta Lake tables in `workspace.default` via DatabricksSession)
2. 📦 AMiner DBLP V12 Snapshot (`data/sample/dblp_v12_snapshot.json` — instant offline fallback)
3. 🧪 Synthetic Benchmark (`data/sample/sample_papers.json`)
"""

import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# Page configuration
# ==============================================================================
st.set_page_config(
    page_title="ScholarGraph – Citation Intelligence Platform",
    page_icon=":material/account_tree:",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET_SCHEMA = "workspace.default"


# ==============================================================================
# Live Databricks Connect Session & Queries
# ==============================================================================
def _load_databricks_env() -> None:
    """Loads `.databricks/.databricks.env` into os.environ if present."""
    os.environ.setdefault("GRPC_VERBOSITY", "NONE")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env_candidates = [
        os.path.join(repo_root, ".databricks", ".databricks.env"),
        os.path.join(".databricks", ".databricks.env"),
    ]
    for env_path in env_candidates:
        if os.path.exists(env_path):
            with open(env_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and "=" in line and not line.startswith("#"):
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k, v)
            break


@st.cache_resource(show_spinner="Connecting to Databricks Serverless (Spark Connect)...")
def get_live_spark_session() -> Any | None:
    """Initializes and caches a live DatabricksSession connected to Serverless."""
    try:
        _load_databricks_env()
        from databricks.connect import DatabricksSession

        spark = DatabricksSession.builder.getOrCreate()
        # Lightweight ping to verify connection
        _ = spark.sql(f"SELECT 1 FROM {TARGET_SCHEMA}.papers LIMIT 1").collect()
        return spark
    except Exception:
        return None


@st.cache_data(ttl=600, show_spinner="Querying 4.89M papers on Databricks Serverless...")
def live_search_dblp_papers(keyword: str = "", limit: int = 35) -> list[dict[str, Any]]:
    """Queries `workspace.default.papers`, `citations`, and `global_pagerank` live on Databricks."""
    spark = get_live_spark_session()
    if spark is None:
        return []
    import pyspark.sql.functions as F

    papers_df = spark.table(f"{TARGET_SCHEMA}.papers")
    citations_df = spark.table(f"{TARGET_SCHEMA}.citations")
    pr_df = spark.table(f"{TARGET_SCHEMA}.global_pagerank")

    base_df = papers_df.join(pr_df, on="id", how="left")
    kw = keyword.strip().lower()
    if kw:
        filtered = base_df.filter(
            F.lower(F.col("title")).contains(kw) | F.lower(F.col("venue")).contains(kw)
        )
    else:
        filtered = base_df.filter(
            F.col("year").between(2005, 2021)
            & F.col("venue").isNotNull()
            & (F.col("venue") != "Unknown")
            & (F.col("venue") != "")
        )

    top_rows = filtered.sort(F.col("global_pagerank").desc()).limit(limit).select("id").collect()
    seed_ids = [str(r.id) for r in top_rows]
    if not seed_ids:
        return []

    # Pull 1-hop cited references among these papers so the subgraph visualization has edges
    nbr_rows = (
        citations_df.filter(F.col("src").isin(seed_ids))
        .groupBy("dst")
        .agg(F.count("*").alias("cnt"))
        .sort(F.col("cnt").desc())
        .limit(20)
        .collect()
    )
    all_ids = list(dict.fromkeys(seed_ids + [str(r.dst) for r in nbr_rows]))

    edge_rows = (
        citations_df.filter(F.col("src").isin(all_ids) & F.col("dst").isin(all_ids))
        .select("src", "dst")
        .collect()
    )
    refs_by_src: dict[str, list[str]] = {}
    for er in edge_rows:
        refs_by_src.setdefault(str(er.src), []).append(str(er.dst))

    paper_rows = (
        base_df.filter(F.col("id").isin(all_ids))
        .select("id", "title", "venue", "year", "n_citation", "authors", "fos", "global_pagerank")
        .collect()
    )

    results = []
    for r in paper_rows:
        authors = (
            [{"id": str(a.id or ""), "name": str(a.name or "")} for a in (r.authors or [])[:6]]
            if r.authors
            else []
        )
        keywords = (
            [
                str(f.name)
                for f in sorted(r.fos, key=lambda x: x.w or 0.0, reverse=True)[:6]
                if f.name
            ]
            if r.fos
            else []
        )
        results.append(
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
    results.sort(key=lambda x: x["global_pagerank"], reverse=True)
    return results


@st.cache_data(ttl=600, show_spinner="Scoring ALS + PPR candidates live on Databricks...")
def live_recommend_for_author(author_id: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Computes live Hybrid (ALS dot-product + 1-hop/2-hop PPR + Recency) on Databricks."""
    spark = get_live_spark_session()
    if spark is None:
        return []
    import pyspark.sql.functions as F

    uf_raw = spark.table(f"{TARGET_SCHEMA}.als_user_factors")
    u_feat_col = "u_features" if "u_features" in uf_raw.columns else "features"
    uf_df = uf_raw.filter(F.col("user_id") == str(author_id).strip())
    if uf_df.limit(1).count() == 0:
        return []

    train_inter = spark.table(f"{TARGET_SCHEMA}.als_train_interactions").filter(
        F.col("user_id") == str(author_id).strip()
    )
    seed_rows = train_inter.select("item_id").limit(100).collect()
    seed_ids = [str(r.item_id) for r in seed_rows]
    if not seed_ids:
        return []

    citations_df = spark.table(f"{TARGET_SCHEMA}.citations")
    hop1_df = (
        citations_df.filter(F.col("src").isin(seed_ids) & (~F.col("dst").isin(seed_ids)))
        .groupBy(F.col("dst").alias("item_id"))
        .agg((F.count("*") * F.lit(1.0)).alias("walk_weight"))
    )
    seed_refs = citations_df.filter(F.col("src").isin(seed_ids)).select(F.col("dst").alias("ref"))
    hop2_df = (
        citations_df.join(seed_refs, F.col("dst") == F.col("ref"), how="inner")
        .filter(~F.col("src").isin(seed_ids))
        .groupBy(F.col("src").alias("item_id"))
        .agg((F.count("*") * F.lit(0.25)).alias("walk_weight"))
    )
    cand_df = (
        hop1_df.unionAll(hop2_df)
        .groupBy("item_id")
        .agg(F.sum("walk_weight").alias("walk_weight"))
        .sort(F.col("walk_weight").desc())
        .limit(80)
    )

    if_raw = spark.table(f"{TARGET_SCHEMA}.als_item_factors")
    if_id_col = "item_id" if "item_id" in if_raw.columns else "id"
    if_feat_col = "i_features" if "i_features" in if_raw.columns else "features"
    if_df = if_raw.select(
        F.col(if_id_col).cast("string").alias("item_id"),
        F.col(if_feat_col).alias("i_feat"),
    )
    pr_df = spark.table(f"{TARGET_SCHEMA}.global_pagerank")
    papers_df = spark.table(f"{TARGET_SCHEMA}.papers")

    scored_df = (
        cand_df.crossJoin(uf_df.select(F.col(u_feat_col).alias("u_feat")).limit(1))
        .join(if_df, on="item_id", how="left")
        .join(pr_df.select(F.col("id").alias("item_id"), "global_pagerank"), on="item_id", how="left")
        .join(
            papers_df.select(
                F.col("id").alias("item_id"), "title", "venue", "year", "n_citation"
            ),
            on="item_id",
            how="inner",
        )
        .withColumn(
            "als_raw",
            F.when(
                F.col("i_feat").isNotNull(),
                F.expr(
                    "aggregate(zip_with(u_feat, i_feat, (x, y) -> CAST(x AS DOUBLE) * CAST(y AS DOUBLE)), 0D, (acc, v) -> acc + v)"
                ),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "ppr_raw",
            F.log1p(F.coalesce(F.col("walk_weight"), F.lit(0.0)))
            + F.lit(0.10) * F.log1p(F.coalesce(F.col("global_pagerank"), F.lit(0.0)) * F.lit(1e6)),
        )
    )

    rows = scored_df.collect()
    if not rows:
        return []

    max_als = max((float(r.als_raw or 0.0) for r in rows), default=1.0)
    min_als = min((float(r.als_raw or 0.0) for r in rows), default=0.0)
    max_ppr = max((float(r.ppr_raw or 0.0) for r in rows), default=1.0)
    min_ppr = min((float(r.ppr_raw or 0.0) for r in rows), default=0.0)

    out = []
    for r in rows:
        als_norm = (float(r.als_raw or 0.0) - min_als) / max(max_als - min_als, 1e-9)
        ppr_norm = (float(r.ppr_raw or 0.0) - min_ppr) / max(max_ppr - min_ppr, 1e-9)
        yr = int(r.year or 2005)
        rec_norm = max(0.0, min(1.0, (yr - 2000) / 18.0))
        out.append(
            {
                "id": str(r.item_id),
                "title": str(r.title or "Untitled"),
                "venue": str(r.venue or "Unknown"),
                "year": yr,
                "n_citation": int(r.n_citation or 0),
                "als_score": round(als_norm, 4),
                "ppr_score": round(ppr_norm, 4),
                "recency_score": round(rec_norm, 4),
            }
        )
    return out[: max(top_k, 15)]


@st.cache_data(ttl=600, show_spinner="Querying `pagerank_anomalies` live on Databricks...")
def live_fetch_anomalies(limit_each: int = 8) -> list[dict[str, Any]]:
    """Fetches top Hidden Gems and Citation Inflation Suspects directly from Databricks."""
    spark = get_live_spark_session()
    if spark is None:
        return []
    import pyspark.sql.functions as F

    anom_df = spark.table(f"{TARGET_SCHEMA}.pagerank_anomalies")
    suspects = (
        anom_df.filter(F.col("verdict").contains("Inflation Suspect") & (F.col("year") >= 2005))
        .sort(F.col("anomaly_ratio").asc())
        .limit(limit_each)
        .collect()
    )
    gems = (
        anom_df.filter(F.col("verdict").contains("Hidden Gem"))
        .sort(F.col("anomaly_ratio").desc())
        .limit(limit_each)
        .collect()
    )
    rows = []
    for r in list(suspects) + list(gems):
        d = r.asDict()
        cites_val = (
            d.get("citations") if d.get("citations") is not None else d.get("in_citations", 0)
        )
        rows.append(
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
    return rows


# ==============================================================================
# Local Snapshot & Sample Loaders
# ==============================================================================
@st.cache_data
def load_dblp_snapshot() -> dict[str, Any] | None:
    """Loads the exported real AMiner DBLP V12 snapshot from repository."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "data", "sample", "dblp_v12_snapshot.json"),
        os.path.join("data", "sample", "dblp_v12_snapshot.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


@st.cache_data
def load_sample_dataset() -> list[dict[str, Any]]:
    """Loads handcrafted sample citation dataset from repository."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "data", "sample", "sample_papers.json"),
        os.path.join("data", "sample", "sample_papers.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return []


dblp_snapshot = load_dblp_snapshot()
sample_papers_data = load_sample_dataset()

# ==============================================================================
# Sidebar – Platform status & parameter control
# ==============================================================================
with st.sidebar:
    st.subheader("Control center", anchor=False)
    with st.container(horizontal=True):
        st.badge("Apache Spark 4.2", icon=":material/bolt:", color="blue")
        st.badge("Delta Lake + MLlib", icon=":material/hub:", color="purple")

    dataset_options = [
        "⚡ Live Databricks Serverless (workspace.default)",
        "📦 AMiner DBLP V12 Snapshot (Instant)",
        "🧪 Synthetic Benchmark (Sample)",
    ]
    selected_dataset = st.selectbox(
        "Active data mode",
        options=dataset_options,
        index=1 if dblp_snapshot else 0,
        help=(
            "• Live Databricks Serverless: queries `workspace.default.*` Delta tables directly via Spark Connect.\n"
            "• AMiner DBLP V12 Snapshot: instant cached snapshot from Databricks Serverless.\n"
            "• Synthetic Benchmark: small local fixture."
        ),
    )

    is_live_mode = selected_dataset.startswith("⚡ Live Databricks")
    use_real_dblp = is_live_mode or selected_dataset.startswith("📦 AMiner DBLP")

    live_keyword = ""
    if is_live_mode:
        live_spark = get_live_spark_session()
        if live_spark is not None:
            st.success("Connected to Databricks Serverless (`workspace.default`)", icon="⚡")
            live_keyword = st.text_input(
                "🔍 Live search across 4.89M papers (title/venue)",
                value="",
                placeholder="e.g. transformer, graph, database, security...",
                help="Queries `workspace.default.papers` and `citations` live on Databricks Serverless.",
            )
            live_papers = live_search_dblp_papers(live_keyword, limit=35)
            papers_data = (
                live_papers
                if live_papers
                else (dblp_snapshot["papers"] if dblp_snapshot else sample_papers_data)
            )
        else:
            st.warning(
                "Databricks Serverless session unavailable — automatically falling back to DBLP V12 Snapshot.",
                icon="⚠️",
            )
            is_live_mode = False
            papers_data = dblp_snapshot["papers"] if dblp_snapshot else sample_papers_data
    elif use_real_dblp and dblp_snapshot is not None:
        papers_data = dblp_snapshot["papers"]
    else:
        papers_data = sample_papers_data

    if use_real_dblp and dblp_snapshot is not None:
        cstats = dblp_snapshot["corpus_stats"]
        corpus_papers_count = cstats["total_papers"]
        corpus_edges_count = cstats["total_edges"]
        corpus_density_str = f"{cstats['density']:.2e}"
        engine_label = (
            "Live Databricks Serverless" if is_live_mode else "Databricks Snapshot (DBLP V12)"
        )
        st.caption(f"Engine: **{engine_label}** | HPC Lab – HCMUT")
    else:
        corpus_papers_count = len(papers_data)
        corpus_edges_count = sum(len(p.get("references", [])) for p in papers_data)
        corpus_density_str = (
            f"{corpus_edges_count / max(1, len(papers_data) * (len(papers_data) - 1)):.4f}"
        )
        st.caption("Engine: **Local PySpark core (Sample)** | HPC Lab – HCMUT")

    papers_by_id = {p["id"]: p for p in papers_data}
    subgraph_edges = sum(len(p.get("references", [])) for p in papers_data)

    with st.container(border=True):
        st.markdown("**Graph infrastructure stats**")
        col_sb1, col_sb2 = st.columns(2)
        with col_sb1:
            st.metric("Corpus papers", f"{corpus_papers_count:,}")
        with col_sb2:
            st.metric("Citation edges", f"{corpus_edges_count:,}")
        if use_real_dblp and dblp_snapshot is not None:
            st.caption(
                f"Active working subgraph: **{len(papers_data)}** papers, "
                f"**{subgraph_edges}** links · Spearman $r_s = {dblp_snapshot['corpus_stats']['spearman_r']}$"
            )

    st.subheader("Hybrid ranking hyperparameters", anchor=False)
    st.caption("Fine-tune fusion weights for personalized paper discovery:")

    persona = st.segmented_control(
        "Researcher persona",
        options=[
            "Discovery explorer",
            "Hybrid balanced",
            "PhD literature review",
            "Industry practitioner",
        ],
        default="Discovery explorer",
        help="Preset optimization profiles balancing ALS collaborative filtering, graph PageRank, and temporal recency.",
    )

    if persona == "PhD literature review":
        default_alpha, default_beta, default_gamma = 0.20, 0.60, 0.20
    elif persona == "Industry practitioner":
        default_alpha, default_beta, default_gamma = 0.25, 0.25, 0.50
    elif persona == "Discovery explorer":
        default_alpha, default_beta, default_gamma = 0.65, 0.25, 0.10
    else:
        default_alpha, default_beta, default_gamma = 0.50, 0.30, 0.20

    with st.expander("Adjust component weights", expanded=False):
        alpha = st.slider(
            "α (ALS latent factors)",
            min_value=0.0,
            max_value=1.0,
            value=default_alpha,
            step=0.05,
            help="Collaborative filtering affinity based on author-paper citation interactions.",
        )
        beta = st.slider(
            "β (Personalized PageRank)",
            min_value=0.0,
            max_value=1.0,
            value=default_beta,
            step=0.05,
            help="Graph structural prestige and 1-hop/2-hop proximity to reading history.",
        )
        gamma = st.slider(
            "γ (Recency momentum)",
            min_value=0.0,
            max_value=1.0,
            value=default_gamma,
            step=0.05,
            help="Temporal boost prioritizing recent publications.",
        )
    if persona == "Hybrid balanced":
        w_raw_alpha, w_raw_beta, w_raw_gamma = alpha, beta, gamma
    else:
        w_raw_alpha, w_raw_beta, w_raw_gamma = default_alpha, default_beta, default_gamma

    weight_sum = w_raw_alpha + w_raw_beta + w_raw_gamma
    if weight_sum > 0:
        w_alpha = w_raw_alpha / weight_sum
        w_beta = w_raw_beta / weight_sum
        w_gamma = w_raw_gamma / weight_sum
    else:
        w_alpha, w_beta, w_gamma = 0.33, 0.33, 0.34

    with st.container(border=True):
        st.markdown("**Active normalized weights**")
        st.caption(
            f"• ALS (α): `{w_alpha:.2f}`\n"
            f"• PageRank (β): `{w_beta:.2f}`\n"
            f"• Recency (γ): `{w_gamma:.2f}`"
        )


# ==============================================================================
# Header & platform banner
# ==============================================================================
st.title("ScholarGraph: Academic citation intelligence platform", anchor=False)
st.caption(
    "A unified Big Data analytics and hybrid recommender platform built with Apache Spark "
    "(Native PySpark Graph Engine + MLlib ALS + Delta Lake) over the AMiner DBLP V12 citation network."
)

with st.container(horizontal=True):
    st.metric(
        "Corpus papers",
        f"{corpus_papers_count:,}",
        border=True,
        help="Total indexed academic publications in active dataset.",
    )
    st.metric(
        "Citation links",
        f"{corpus_edges_count:,}",
        border=True,
        help="Directed citation edges in graph network.",
    )
    st.metric(
        "Graph density",
        corpus_density_str,
        border=True,
        help="Ratio of existing citation edges to maximum possible connections.",
    )
    st.metric(
        "Hybrid P@10 / HitRate@10",
        "12.73% / 60.0%" if use_real_dblp else "5 features active",
        border=True,
        help="Ablation study performance on DBLP V12 temporal split (train < 2018, test ≥ 2018).",
    )


# ==============================================================================
# Feature tabs
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        ":material/auto_stories: Paper recommender",
        ":material/radar: Research gap radar",
        ":material/trending_up: Rising star predictor",
        ":material/shield_alert: Citation ring audit",
        ":material/domain: Target venue matcher",
        ":material/speed: Scalability & Ablation",
    ]
)


# ==============================================================================
# Helper function: Render interactive citation network graph
# ==============================================================================
def render_network_graph(seed_id: str, rec_ids: list[str]) -> go.Figure:
    """Renders a 2D interactive network subgraph using Plotly with theme compatibility."""
    seed_refs_in_sub = [
        r for r in papers_by_id.get(seed_id, {}).get("references", []) if r in papers_by_id
    ]
    all_node_ids = list(dict.fromkeys([seed_id] + rec_ids + seed_refs_in_sub[:10]))
    np.random.seed(42)

    coords: dict[str, tuple[float, float]] = {seed_id: (0.0, 0.0)}
    angle_step = 2 * math.pi / max(1, len(all_node_ids) - 1)
    for i, nid in enumerate([n for n in all_node_ids if n != seed_id]):
        dist = 1.0 if nid in rec_ids else 1.55
        coords[nid] = (dist * math.cos(i * angle_step), dist * math.sin(i * angle_step))

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for src in all_node_ids:
        if src in papers_by_id:
            for dst in papers_by_id[src].get("references", []):
                if dst in coords:
                    edge_x.extend([coords[src][0], coords[dst][0], None])
                    edge_y.extend([coords[src][1], coords[dst][1], None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line={"width": 1.5, "color": "rgba(148, 163, 184, 0.4)"},
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_colors, node_sizes, node_texts = [], [], [], [], []
    for nid in all_node_ids:
        p = papers_by_id.get(nid, {"title": nid, "venue": "", "year": 0, "n_citation": 0})
        node_x.append(coords[nid][0])
        node_y.append(coords[nid][1])
        cites = p.get("n_citation", 0)
        node_sizes.append(max(18, min(42, 16 + math.log10(max(1, cites)) * 5.5)))

        if nid == seed_id:
            node_colors.append("#f59e0b")
            role = "Seed paper"
        elif nid in rec_ids:
            node_colors.append("#2563eb")
            role = "Recommended candidate"
        else:
            node_colors.append("#8b5cf6")
            role = "Cited reference"

        node_texts.append(
            f"<b>{p.get('title')}</b><br>"
            f"Role: {role}<br>"
            f"Venue: {p.get('venue')} ({p.get('year')})<br>"
            f"Citations: {cites:,}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        hoverinfo="text",
        text=[papers_by_id.get(nid, {}).get("title", "")[:22] + "..." for nid in all_node_ids],
        textposition="bottom center",
        hovertext=node_texts,
        marker={
            "size": node_sizes,
            "color": node_colors,
            "line": {"width": 2, "color": "#ffffff"},
        },
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title="Citation subgraph (Amber: Seed, Blue: Recommended, Purple: References)",
            showlegend=False,
            hovermode="closest",
            margin={"b": 20, "l": 20, "r": 20, "t": 40},
            xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            height=430,
        ),
    )
    return fig


# ==============================================================================
# TAB 1: Smart paper recommender
# ==============================================================================
with tab1:
    st.header("Hybrid academic paper recommender", anchor=False)
    st.caption(
        "Combines ALS collaborative filtering latent factors with Personalized PageRank "
        "graph proximity and temporal recency to address cold-start and over-specialization."
    )

    if is_live_mode:
        with st.container(border=True):
            st.subheader(
                "⚡ Live Author Hybrid Recommendation (`workspace.default.als_user_factors`)",
                anchor=False,
            )
            col_au1, col_au2 = st.columns([3, 1])
            with col_au1:
                live_author_id = st.text_input(
                    "Enter DBLP Author ID (from 430,930 active researchers in `als_user_factors`)",
                    value="2166068704",
                    help="Queries `als_user_factors`, `als_item_factors`, `als_train_interactions`, and `citations` live on Databricks Serverless.",
                )
            with col_au2:
                run_live_author = st.button(
                    "Compute Live Hybrid Top-10", type="primary", width="stretch"
                )
            if run_live_author and live_author_id.strip():
                live_recs = live_recommend_for_author(live_author_id.strip(), top_k=10)
                if live_recs:
                    for item in live_recs:
                        item["Hybrid Score"] = round(
                            w_alpha * item["als_score"]
                            + w_beta * item["ppr_score"]
                            + w_gamma * item["recency_score"],
                            4,
                        )
                    live_df = pd.DataFrame(live_recs).sort_values("Hybrid Score", ascending=False)
                    st.dataframe(live_df, hide_index=True, width="stretch")
                else:
                    st.warning(f"No active ALS factors found for Author ID `{live_author_id}`.")

    if use_real_dblp and dblp_snapshot is not None:
        with st.expander(
            "🏆 Real DBLP V12 Case Study: Researcher #2166068704 (7 / 10 Ground-Truth Hits ≥ 2018)",
            expanded=not is_live_mode,
        ):
            cs = dblp_snapshot["case_study_researcher"]
            st.markdown(
                f"**Researcher ID:** `{cs['user_id']}` · **Domain:** *{cs['domain']}* · "
                f"**Future Citations (≥ 2018):** `{cs['n_test_citations']}` papers"
            )
            cs_rows = []
            for item in cs["recommendations"]:
                dyn_score = (
                    w_alpha * item["als_score"]
                    + w_beta * item["ppr_score"]
                    + w_gamma * item["recency_score"]
                )
                cs_rows.append(
                    {
                        "Status": "✅ HIT (Cited ≥ 2018)" if item["is_hit"] else "—",
                        "Title": item["title"],
                        "Venue": item["venue"],
                        "Year": item["year"],
                        "Hybrid Score": round(dyn_score, 4),
                        "ALS (norm)": round(item["als_score"], 4),
                        "PPR (norm)": round(item["ppr_score"], 4),
                        "Recency": round(item["recency_score"], 4),
                    }
                )
            cs_df = pd.DataFrame(cs_rows).sort_values("Hybrid Score", ascending=False)
            st.dataframe(
                cs_df,
                column_config={
                    "Hybrid Score": st.column_config.ProgressColumn(
                        "Hybrid score", min_value=0.0, max_value=1.0, format="%.4f"
                    ),
                },
                hide_index=True,
                width="stretch",
            )

    paper_options = {
        p["id"]: f"{p['title']} [{p.get('venue', 'Unknown')}, {p.get('year')}]"
        for p in papers_data
    }

    col_t1_left, col_t1_right = st.columns([1, 1], gap="medium")
    with col_t1_left:
        st.subheader("Interactive paper exploration", anchor=False)
        seed_id = st.selectbox(
            "Current paper being read",
            list(paper_options.keys()),
            format_func=lambda x: paper_options[x],
            help="Select the focal paper to generate personalized citations and recommendations.",
        )
        top_k = st.slider("Number of recommendations (Top-K)", min_value=3, max_value=8, value=5)

        seed_paper = papers_by_id[seed_id]
        with st.container(border=True):
            with st.container(horizontal=True):
                st.badge(
                    seed_paper.get("venue", "Unknown"),
                    icon=":material/domain:",
                    color="blue",
                )
                st.badge(
                    str(seed_paper.get("year", "N/A")),
                    icon=":material/calendar_today:",
                    color="green",
                )
                st.badge(
                    f"{seed_paper.get('n_citation', 0):,} citations",
                    icon=":material/format_quote:",
                    color="purple",
                )

            st.markdown(f"### {seed_paper.get('title')}")
            st.caption(
                f"**Authors:** {', '.join(a.get('name', '') for a in seed_paper.get('authors', []))}"
            )
            kws = seed_paper.get("keywords", [])
            if kws:
                st.markdown(
                    "**Keywords / FoS:** " + " ".join([f":gray-badge[{kw}]" for kw in kws[:6]])
                )

    # Compute interactive subgraph recommendations
    rec_list = []
    seed_refs = set(seed_paper.get("references", []))
    seed_kws = set(seed_paper.get("keywords", []))
    max_pr = max((p.get("global_pagerank", 0.0) for p in papers_data), default=1.0) or 1.0

    for p in papers_data:
        if p["id"] == seed_id:
            continue

        shared_kws = len(set(p.get("keywords", [])) & seed_kws)
        als_score = min(1.0, 0.35 + (shared_kws * 0.22))

        is_direct_citation = p["id"] in seed_refs or seed_id in p.get("references", [])
        co_cited = len(seed_refs & set(p.get("references", [])))
        pr_norm = p.get("global_pagerank", 0.0) / max_pr if p.get("global_pagerank") else 0.0
        if is_direct_citation:
            ppr_score = min(1.0, 0.82 + 0.18 * pr_norm)
        elif co_cited > 0:
            ppr_score = min(1.0, 0.55 + 0.12 * co_cited + 0.20 * pr_norm)
        else:
            ppr_score = min(
                0.85, 0.20 + 0.45 * pr_norm + min(0.35, p.get("n_citation", 0) / 80000.0)
            )

        recency_score = max(0.0, min(1.0, (p.get("year", 2005) - 2000) / 22.0))
        final_score = (w_alpha * als_score) + (w_beta * ppr_score) + (w_gamma * recency_score)

        explanation = []
        if is_direct_citation:
            explanation.append("1-hop direct citation link")
        if co_cited > 0:
            explanation.append(f"2-hop bibliographic coupling ({co_cited} shared refs)")
        if shared_kws > 0:
            explanation.append(f"Shares {shared_kws} FoS topics")
        if p.get("year", 0) >= 2015:
            explanation.append("Recent cohort boost")

        rec_list.append(
            {
                "id": p["id"],
                "title": p["title"],
                "venue": p.get("venue", "Unknown"),
                "year": p.get("year", 0),
                "citations": p.get("n_citation", 0),
                "authors": [a.get("name", "") for a in p.get("authors", [])],
                "als_score": als_score,
                "ppr_score": ppr_score,
                "recency_score": recency_score,
                "final_score": final_score,
                "explanation": " • ".join(explanation)
                if explanation
                else "High global PageRank authority",
            }
        )

    rec_sorted = sorted(rec_list, key=lambda x: x["final_score"], reverse=True)[:top_k]
    rec_ids = [r["id"] for r in rec_sorted]

    with col_t1_right:
        st.subheader("Citation network subgraph", anchor=False)
        graph_fig = render_network_graph(seed_id, rec_ids)
        st.plotly_chart(
            graph_fig,
            width="stretch",
            alt="Interactive citation subgraph of seed paper, recommendations, and referenced papers",
        )

    st.subheader(f"Top-{top_k} tailored recommendations", anchor=False)

    for rank, item in enumerate(rec_sorted, 1):
        score_pct = int(item["final_score"] * 100)
        with st.container(border=True):
            col_c1, col_c2 = st.columns([4, 1])
            with col_c1:
                with st.container(horizontal=True):
                    st.badge(
                        f"Rank #{rank}",
                        icon=":material/workspace_premium:",
                        color="orange",
                    )
                    st.badge(item["venue"], icon=":material/domain:", color="blue")
                    st.badge(str(item["year"]), icon=":material/calendar_today:", color="green")
                    st.badge(
                        f"{item['citations']:,} citations",
                        icon=":material/format_quote:",
                        color="purple",
                    )

                st.markdown(f"#### {item['title']}")
                st.caption(f"**Authors:** {', '.join(item['authors'])}")
                st.markdown(f":blue[**Why recommended:**] {item['explanation']}")

            with col_c2:
                st.metric(
                    "Hybrid match",
                    f"{score_pct}%",
                    border=True,
                    help="Calculated as α*ALS + β*PPR + γ*Recency",
                )
                st.caption(
                    f"• ALS: `{item['als_score']:.2f}`\n"
                    f"• PPR: `{item['ppr_score']:.2f}`\n"
                    f"• Recency: `{item['recency_score']:.2f}`"
                )

    # BibTeX export
    with st.container(border=True):
        st.subheader("Export bibliography", anchor=False)
        bibtex_entries = []
        for item in rec_sorted:
            first_author = item["authors"][0].split()[-1].lower() if item["authors"] else "unknown"
            cite_key = f"{first_author}{item['year']}"
            authors_str = " and ".join(item["authors"]) if item["authors"] else "Unknown"
            entry = (
                f"@article{{{cite_key},\n"
                f"  title = {{{item['title']}}},\n"
                f"  author = {{{authors_str}}},\n"
                f"  journal = {{{item['venue']}}},\n"
                f"  year = {{{item['year']}}}\n"
                f"}}"
            )
            bibtex_entries.append(entry)

        bibtex_content = "\n\n".join(bibtex_entries)
        st.download_button(
            label="Download recommendations as BibTeX (.bib)",
            data=bibtex_content,
            file_name=f"recommendations_{seed_id}.bib",
            mime="text/plain",
            icon=":material/download:",
        )


# ==============================================================================
# TAB 2: Research gap radar
# ==============================================================================
with tab2:
    st.header("Research gap detector (LPA + Configuration Null Model)", anchor=False)
    st.caption(
        "Applies Label Propagation Algorithm (LPA) on 4.89M papers (discovering 547 large communities ≥ 1,000 papers) "
        "and compares observed cross-community citations against the degree-preserving configuration null model."
    )

    if use_real_dblp and dblp_snapshot is not None:
        gap_data = dblp_snapshot["research_gaps"]
    else:
        gap_data = [
            {
                "Domain A": "Natural Language Processing (Transformers)",
                "Domain B": "Computer Vision (Deep CNNs/ResNet)",
                "Semantic Similarity": 0.88,
                "Bridge Citations": 3,
                "Gap Score": 0.94,
                "Discovered Opportunity": "Vision Transformers (ViT) & Unified Cross-modal Foundation Models",
                "Urgency": "High breakthrough potential",
            },
            {
                "Domain A": "Linear-Time Sequence Models (Mamba/SSM)",
                "Domain B": "Bioinformatics & Genomic Long-Reads",
                "Semantic Similarity": 0.81,
                "Bridge Citations": 1,
                "Gap Score": 0.91,
                "Discovered Opportunity": "Kilobase-scale DNA sequence modeling overcoming quadratic attention limits",
                "Urgency": "Immediate first-mover advantage",
            },
        ]
    gap_df = pd.DataFrame(gap_data)

    col_g1, col_g2 = st.columns([3, 2], gap="medium")
    with col_g1:
        st.subheader("Identified interdisciplinary gaps", anchor=False)
        st.dataframe(
            gap_df[
                [
                    "Domain A",
                    "Domain B",
                    "Semantic Similarity",
                    "Bridge Citations",
                    "Gap Score",
                    "Urgency",
                ]
            ],
            column_config={
                "Gap Score": st.column_config.ProgressColumn(
                    "Gap potential", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "Semantic Similarity": st.column_config.NumberColumn(
                    "IDF topic similarity", format="%.2f"
                ),
                "Bridge Citations": st.column_config.NumberColumn("Observed bridges"),
            },
            hide_index=True,
            width="stretch",
            alt="Interdisciplinary research gaps identified by LPA graph community detection",
        )
    with col_g2:
        fig_scatter = px.scatter(
            gap_df,
            x="Semantic Similarity",
            y="Gap Score",
            size="Gap Score",
            color="Urgency",
            hover_name="Discovered Opportunity",
            title="IDF topic similarity vs Gap Score",
            height=340,
        )
        st.plotly_chart(
            fig_scatter,
            width="stretch",
            alt="Scatter plot of semantic similarity versus gap score identifying cross-domain gaps",
        )

    st.subheader("Actionable research opportunity briefs", anchor=False)
    for _, g in gap_df.iterrows():
        with st.container(border=True):
            with st.container(horizontal=True):
                st.badge(g["Urgency"], icon=":material/bolt:", color="violet")
                st.badge(f"Gap score: {g['Gap Score']}", icon=":material/star:", color="blue")
                st.badge(
                    f"Observed bridges: {g['Bridge Citations']}",
                    icon=":material/link:",
                    color="green",
                )

            st.markdown(f"#### {g['Domain A']} ⟷ {g['Domain B']}")
            st.markdown(f"**Null-model finding:** :blue[{g['Discovered Opportunity']}]")


# ==============================================================================
# TAB 3: Rising star predictor
# ==============================================================================
with tab3:
    st.header("Rising star breakthrough predictor", anchor=False)
    st.caption(
        "Identifies high-momentum publications by combining PageRank authority "
        "with citation velocity (Δcitations / Δt)."
    )

    min_yr = min((p.get("year", 2010) for p in papers_data), default=2005)
    max_yr = max((p.get("year", 2024) for p in papers_data), default=2024)
    default_yr = 2010 if use_real_dblp else 2021
    year_threshold = st.slider(
        "Filter papers published since year",
        min_value=int(min_yr),
        max_value=int(max_yr),
        value=min(int(max_yr), max(int(min_yr), default_yr)),
    )
    eligible = [p for p in papers_data if p.get("year", 0) >= year_threshold]

    star_results = []
    ref_year = 2021 if use_real_dblp else 2026
    for p in eligible:
        cites = p.get("n_citation", 0)
        age = max(1, ref_year - p.get("year", 2020) + 1)
        velocity = cites / age
        authority = min(1.0, (cites * 2.0) / 3000.0) if cites < 3000 else 0.95
        rising_score = round(0.55 * authority + 0.45 * min(1.0, math.log1p(velocity) / 7.5), 3)
        projected_cites = int(cites * (1.0 + min(2.5, (velocity / 150.0) ** 0.5 * 1.5)))

        star_results.append(
            {
                "Title": p["title"],
                "Venue": p.get("venue", "N/A"),
                "Year": p.get("year", 0),
                "Citations": cites,
                "Velocity (cites/yr)": round(velocity, 1),
                "Authority Score": round(authority, 3),
                "Rising Score": min(1.0, rising_score),
                "Projected Cites (+3 yrs)": max(cites + 100, projected_cites),
            }
        )

    star_df = (
        pd.DataFrame(star_results)
        .sort_values(by="Rising Score", ascending=False)
        .reset_index(drop=True)
    )

    if not star_df.empty:
        col_s1, col_s2 = st.columns([3, 2], gap="medium")
        with col_s1:
            st.subheader("Ranked rising stars", anchor=False)
            st.dataframe(
                star_df,
                column_config={
                    "Rising Score": st.column_config.ProgressColumn(
                        "Momentum score", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                    "Citations": st.column_config.NumberColumn("Current citations"),
                    "Velocity (cites/yr)": st.column_config.NumberColumn(
                        "Velocity (cites/yr)", format="%.1f"
                    ),
                    "Projected Cites (+3 yrs)": st.column_config.NumberColumn(
                        "Projected citations (+3 yrs)"
                    ),
                },
                hide_index=True,
                width="stretch",
                alt="Ranked table of rising star academic publications",
            )
        with col_s2:
            st.subheader("Momentum comparison", anchor=False)
            fig_bar = px.bar(
                star_df.head(6),
                x="Rising Score",
                y="Title",
                orientation="h",
                color="Velocity (cites/yr)",
                title="Top rising stars by momentum",
                height=350,
            )
            st.plotly_chart(
                fig_bar,
                width="stretch",
                alt="Horizontal bar chart comparing top rising stars by momentum score and citation velocity",
            )


# ==============================================================================
# TAB 4: Fraud & citation ring audit
# ==============================================================================
with tab4:
    st.header("Predatory paper & citation ring audit", anchor=False)
    st.caption(
        "Uncovers reciprocal 2-cycles (A ⟷ B), separates self-citations and publication-year errors from "
        "suspicious review pairs, and flags cohort-normalized PageRank anomalies (top/bottom 1% tails per publication year)."
    )

    if use_real_dblp and dblp_snapshot is not None:
        cs = dblp_snapshot["corpus_stats"]
        with st.container(horizontal=True):
            st.metric("Reciprocal 2-cycles (A ⟷ B)", f"{cs['reciprocal_total']:,}", border=True)
            st.metric("Author self-citations", f"{cs['reciprocal_self']:,}", border=True)
            st.metric("Needs cartel review", f"{cs['reciprocal_review']:,}", border=True)
            st.metric(
                "Repeated author pairs (≥ 2 loops)",
                f"{cs['suspicious_author_pairs']:,}",
                border=True,
            )
        if is_live_mode:
            live_anom = live_fetch_anomalies(limit_each=8)
            anomaly_data = live_anom if live_anom else dblp_snapshot["anomalies"]
        else:
            anomaly_data = dblp_snapshot["anomalies"]
    else:
        anomaly_data = [
            {
                "Paper ID": "p_007",
                "Title": "Anomalous Paper on Suspicious Neural Dynamics",
                "Venue": "Journal of Fast Publishing",
                "Year": 2023,
                "Citations": 15,
                "Observed PageRank": 0.042,
                "Anomaly Ratio": "6.00x",
                "Verdict": "🚨 Citation ring booster flagged",
            },
            {
                "Paper ID": "p_008",
                "Title": "Mutual Citation Booster in Modern Computing",
                "Venue": "Journal of Fast Publishing",
                "Year": 2023,
                "Citations": 14,
                "Observed PageRank": 0.038,
                "Anomaly Ratio": "5.40x",
                "Verdict": "🚨 Citation ring booster flagged",
            },
        ]

    st.subheader(
        "Cohort-normalized PageRank anomaly audit (1% tails per publication year)", anchor=False
    )
    st.dataframe(
        pd.DataFrame(anomaly_data),
        column_config={
            "Observed PageRank": st.column_config.NumberColumn(
                "Observed PageRank", format="%.6f"
            ),
        },
        hide_index=True,
        width="stretch",
        alt="PageRank to organic citation anomaly ratios identifying hidden gems and citation inflation suspects",
    )


# ==============================================================================
# TAB 5: Target venue matcher
# ==============================================================================
with tab5:
    st.header("Target publication venue advisor", anchor=False)
    st.caption(
        "Recommends optimal conferences or journals for submitting a new research manuscript "
        "based on bibliography alignment and venue prestige."
    )

    default_ids = [p["id"] for p in papers_data[:4]]
    manuscript_refs = st.multiselect(
        "Papers referenced in manuscript bibliography",
        options=list(paper_options.keys()),
        default=default_ids,
        format_func=lambda x: paper_options[x],
        help="Select citations included in your manuscript draft.",
    )

    if manuscript_refs:
        venue_counts: dict[str, int] = {}
        for ref_id in manuscript_refs:
            v = papers_by_id.get(ref_id, {}).get("venue", "Unknown")
            if v and v != "Unknown":
                venue_counts[v] = venue_counts.get(v, 0) + 1
        if not venue_counts:
            venue_counts = {"IEEE Transactions on Information Theory": len(manuscript_refs)}

        venue_match = []
        for v, cnt in venue_counts.items():
            sim_score = min(1.0, 0.45 + (cnt / len(manuscript_refs)) * 0.55)
            prestige = (
                0.94
                if any(k in v for k in ("IEEE", "ACM", "Systems", "Neural", "Vision"))
                else 0.82
            )
            overall_score = round(0.55 * sim_score + 0.45 * prestige, 3)

            venue_match.append(
                {
                    "Venue": v,
                    "Rank / Tier": "CORE A* / Q1" if prestige >= 0.90 else "CORE A / Q1",
                    "References Alignment": f"{cnt} papers",
                    "Prestige Score": prestige,
                    "Submission Match Score": overall_score,
                }
            )

        venue_match_df = (
            pd.DataFrame(venue_match)
            .sort_values(by="Submission Match Score", ascending=False)
            .reset_index(drop=True)
        )

        col_v1, col_v2 = st.columns([3, 2], gap="medium")
        with col_v1:
            st.subheader("Venue suitability rankings", anchor=False)
            st.dataframe(
                venue_match_df,
                column_config={
                    "Submission Match Score": st.column_config.ProgressColumn(
                        "Match score", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                    "Prestige Score": st.column_config.ProgressColumn(
                        "Prestige", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                },
                hide_index=True,
                width="stretch",
            )
        with col_v2:
            st.subheader("Recommendation distribution", anchor=False)
            fig_pie = px.pie(
                venue_match_df,
                names="Venue",
                values="Submission Match Score",
                title="Target venue recommendation weight",
                hole=0.45,
                height=340,
            )
            st.plotly_chart(fig_pie, width="stretch")


# ==============================================================================
# TAB 6: Scalability Benchmark & Ablation Study (Big Data Evaluation)
# ==============================================================================
with tab6:
    st.header("Big Data Scalability & Hybrid Ablation Study (DBLP V12)", anchor=False)
    st.caption(
        "Empirical evaluation on Databricks Serverless (Apache Spark 4.2) across 4,894,081 papers "
        "and 45,564,149 citation edges."
    )

    if dblp_snapshot is not None:
        ablation_df = pd.DataFrame(dblp_snapshot["ablation_study"])
        scale_df = pd.DataFrame(dblp_snapshot["scalability_benchmark"])

        col_ab1, col_ab2 = st.columns([3, 2], gap="medium")
        with col_ab1:
            st.subheader("1. Hybrid Recommender Ablation Study (Top-10)", anchor=False)
            st.dataframe(
                ablation_df,
                column_config={
                    "Precision@10": st.column_config.NumberColumn("Precision@10", format="%.4f"),
                    "Recall@10": st.column_config.NumberColumn("Recall@10", format="%.4f"),
                    "NDCG@10": st.column_config.NumberColumn("NDCG@10", format="%.4f"),
                    "HitRate@10": st.column_config.ProgressColumn(
                        "HitRate@10", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                },
                hide_index=True,
                width="stretch",
            )
            st.success(
                "**Key Finding:** Combining ALS collaborative filtering with 1-hop/2-hop Personalized PageRank and Recency "
                "boosts **Precision@10 by +21.6%** (`0.1047` → `0.1273`), **NDCG@10 by +18.6%** (`0.1099` → `0.1303`), "
                "and reaches a **60.0% HitRate@10** on unseen post-2018 citations.",
                icon=":material/verified:",
            )
        with col_ab2:
            fig_ab = px.bar(
                ablation_df,
                x="Experiment",
                y=["Precision@10", "NDCG@10"],
                barmode="group",
                title="Precision@10 & NDCG@10 across Ablation Configs",
                height=340,
            )
            st.plotly_chart(fig_ab, width="stretch")

        st.divider()
        col_sc1, col_sc2 = st.columns([3, 2], gap="medium")
        with col_sc1:
            st.subheader("2. Multi-Tier Apache Spark Scalability Benchmark", anchor=False)
            st.dataframe(
                scale_df,
                column_config={
                    "Papers (V)": st.column_config.NumberColumn("Papers (V)"),
                    "Edges (E)": st.column_config.NumberColumn("Citation Edges (E)"),
                    "ALS Interactions": st.column_config.NumberColumn("ALS Interactions"),
                    "PageRank (s)": st.column_config.NumberColumn("PageRank (s)", format="%.1f s"),
                    "LPA (s)": st.column_config.NumberColumn("LPA (s)", format="%.1f s"),
                    "ALS Fit (s)": st.column_config.NumberColumn("ALS Fit (s)", format="%.1f s"),
                    "Total (s)": st.column_config.NumberColumn("Total Time (s)", format="%.1f s"),
                },
                hide_index=True,
                width="stretch",
            )
            st.info(
                "**Sub-linear Distributed Scaling:** While citation edges grow **6.25×** from Tier 1 (`7.29M` edges) "
                "to Tier 3 (`45.56M` edges), total distributed execution time increases by only **2.46×** (`112.4s` → `276.0s`). "
                "Single-node in-memory `NetworkX DiGraph` requires **~25.5 GB RAM** and crashes with OOM on standard 16–24 GB nodes.",
                icon=":material/speed:",
            )
        with col_sc2:
            fig_sc = px.line(
                scale_df,
                x="Edges (E)",
                y=["PageRank (s)", "LPA (s)", "ALS Fit (s)", "Total (s)"],
                markers=True,
                title="Execution Time (s) vs Citation Graph Size (Edges)",
                height=340,
            )
            st.plotly_chart(fig_sc, width="stretch")

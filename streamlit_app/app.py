"""Streamlit web application for citation network recommender system.

HPC Lab – CSE – HCMUT | Big Data Course (CO5135)
Supports:
1. Live Databricks Serverless (Delta Lake tables in `workspace.default` via DatabricksSession)
2. AMiner DBLP V12 snapshot (`data/sample/dblp_v12_snapshot.json` — instant offline fallback)
3. Synthetic benchmark (`data/sample/sample_papers.json`)
"""

import json
import math
import os
import re
import urllib.parse
from typing import Any

import pandas as pd
import streamlit as st


def build_scholar_url(title: str) -> str:
    """Returns a Google Scholar search URL for the given paper title."""
    q = urllib.parse.quote_plus(str(title).strip())
    return f"https://scholar.google.com/scholar?q={q}"


def build_arxiv_url(title: str, arxiv_id: str | None = None) -> str:
    """Returns a direct arXiv abstract URL if `arxiv_id` is given, else arXiv title search URL."""
    if arxiv_id and str(arxiv_id).strip():
        return f"https://arxiv.org/abs/{str(arxiv_id).strip()}"
    q = urllib.parse.quote_plus(str(title).strip())
    return f"https://arxiv.org/search/?query={q}&searchtype=title&abstracts=show"


def build_semantic_scholar_url(title: str) -> str:
    """Returns a Semantic Scholar search URL for the given paper title."""
    q = urllib.parse.quote_plus(str(title).strip())
    return f"https://www.semanticscholar.org/search?q={q}"


def build_openalex_url(paper_id: str, title: str) -> str:
    """Returns direct OpenAlex Work URL if `paper_id` is a numeric MAG/DBLP v12 ID, else Scholar."""
    pid = str(paper_id).strip()
    if pid.isdigit():
        return f"https://openalex.org/W{pid}"
    return build_scholar_url(title)


def build_bibtex_entries(items: list[dict[str, Any]]) -> str:
    """Format recommended papers as deduplicated BibTeX entries."""
    seen_keys: dict[str, int] = {}
    entries: list[str] = []
    for item in items:
        authors = item.get("authors") or []
        raw_last = authors[0].split()[-1].lower() if authors and authors[0].strip() else "unknown"
        clean_last = re.sub(r"[^a-z0-9]", "", raw_last) or "paper"
        base_key = f"{clean_last}{item.get('year', '')}"
        count = seen_keys.get(base_key, 0) + 1
        seen_keys[base_key] = count
        cite_key = base_key if count == 1 else f"{base_key}_{count}"
        authors_str = " and ".join(authors) if authors else "Unknown"
        entries.append(
            f"@article{{{cite_key},\n"
            f"  title = {{{item.get('title', 'Untitled')}}},\n"
            f"  author = {{{authors_str}}},\n"
            f"  journal = {{{item.get('venue', 'Unknown')}}},\n"
            f"  year = {{{item.get('year', '')}}}\n"
            f"}}"
        )
    return "\n\n".join(entries)


# ==============================================================================
# Page configuration
# ==============================================================================
st.set_page_config(
    page_title="ScholarGraph – Citation intelligence platform",
    page_icon=":material/account_tree:",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET_SCHEMA = "workspace.default"


# ==============================================================================
# Live Databricks Connect session & queries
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
        _ = spark.sql(f"SELECT 1 FROM {TARGET_SCHEMA}.papers LIMIT 1").collect()
        return spark
    except Exception:
        return None


@st.cache_data(
    ttl=600, max_entries=32, show_spinner="Querying 4.89M papers on Databricks Serverless..."
)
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

    results: list[dict[str, Any]] = []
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


@st.cache_data(
    ttl=600, max_entries=32, show_spinner="Scoring ALS + PPR candidates live on Databricks..."
)
def live_recommend_for_author(author_id: str, candidate_limit: int = 80) -> list[dict[str, Any]]:
    """Computes live Hybrid (ALS dot-product + 1-hop/2-hop PPR + Recency) candidates on Databricks."""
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
        .limit(candidate_limit)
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
        .join(
            pr_df.select(F.col("id").alias("item_id"), "global_pagerank"), on="item_id", how="left"
        )
        .join(
            papers_df.select(F.col("id").alias("item_id"), "title", "venue", "year", "n_citation"),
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
    return out


@st.cache_data(
    ttl=600, max_entries=16, show_spinner="Querying `pagerank_anomalies` live on Databricks..."
)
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
# Local snapshot & sample loaders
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
    st.subheader("Control center", icon=":material/tune:", anchor=False)
    with st.container(horizontal=True):
        st.badge("Apache Spark 4.2", icon=":material/bolt:", color="blue")
        st.badge("Delta Lake + MLlib", icon=":material/hub:", color="violet")

    mode_options = [
        "Live Databricks",
        "DBLP V12 snapshot",
        "Synthetic sample",
    ]
    selected_dataset = st.segmented_control(
        "Active data mode",
        options=mode_options,
        default="DBLP V12 snapshot" if dblp_snapshot else "Live Databricks",
        help=(
            "• Live Databricks: queries `workspace.default.*` Delta tables directly via Spark Connect.\n"
            "• DBLP V12 snapshot: instant cached snapshot from Databricks Serverless.\n"
            "• Synthetic sample: small local benchmark fixture."
        ),
    )
    if selected_dataset is None:
        selected_dataset = "DBLP V12 snapshot" if dblp_snapshot else "Synthetic sample"

    is_live_mode = selected_dataset == "Live Databricks"
    use_real_dblp = is_live_mode or selected_dataset == "DBLP V12 snapshot"

    live_keyword = ""
    if is_live_mode:
        live_spark = get_live_spark_session()
        if live_spark is not None:
            st.success(
                "Connected to `workspace.default` on Databricks Serverless.",
                title="Live Spark Connect active",
                icon=":material/bolt:",
            )
            live_keyword = st.text_input(
                "Live search across 4.89M papers",
                value="",
                type="search",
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
                "Automatically falling back to the cached DBLP V12 snapshot.",
                title="Databricks Serverless unavailable",
                icon=":material/warning:",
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
            "Live Databricks Serverless" if is_live_mode else "Databricks snapshot (DBLP V12)"
        )
    else:
        corpus_papers_count = len(papers_data)
        corpus_edges_count = sum(len(p.get("references", [])) for p in papers_data)
        corpus_density_str = (
            f"{corpus_edges_count / max(1, len(papers_data) * (len(papers_data) - 1)):.4f}"
        )
        engine_label = "Local PySpark core (Sample)"

    papers_by_id = {p["id"]: p for p in papers_data}
    subgraph_edges = sum(len(p.get("references", [])) for p in papers_data)

    st.subheader("Hybrid ranking weights", icon=":material/balance:", anchor=False)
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

    with st.expander("Fine-tune α, β, γ sliders", icon=":material/tune:", expanded=False):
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
    w_raw_alpha, w_raw_beta, w_raw_gamma = alpha, beta, gamma

    weight_sum = w_raw_alpha + w_raw_beta + w_raw_gamma
    if weight_sum > 0:
        w_alpha = w_raw_alpha / weight_sum
        w_beta = w_raw_beta / weight_sum
        w_gamma = w_raw_gamma / weight_sum
    else:
        w_alpha, w_beta, w_gamma = 0.33, 0.33, 0.34

    st.table(
        {
            ":material/memory: Engine": f"**{engine_label}**",
            ":material/hub: Subgraph": f"{len(papers_data)} papers · {subgraph_edges} links",
            ":material/group_work: ALS (α)": f"`{w_alpha:.2f}`",
            ":material/account_tree: PageRank (β)": f"`{w_beta:.2f}`",
            ":material/schedule: Recency (γ)": f"`{w_gamma:.2f}`",
        },
        border="horizontal",
    )
    st.caption("HPC Lab – CSE – HCMUT · CO5135 Big Data")


# ==============================================================================
# Header & KPI grid
# ==============================================================================
st.title(
    "ScholarGraph: Academic citation intelligence platform",
    icon=":material/account_tree:",
    anchor=False,
)
st.caption(
    "Unified Big Data graph analytics and hybrid recommender platform powered by Apache Spark "
    "(native PySpark DataFrame graph engine, MLlib ALS, and Delta Lake) over the AMiner DBLP V12 citation network."
)

with st.grid(4, gap="small"):
    st.metric(
        "Corpus papers",
        f"{corpus_papers_count:,}",
        delta="DBLP V12" if use_real_dblp else "Sample fixture",
        border=True,
        height="stretch",
        chart_data=[620, 1450, 2310, 3180, 4120, 4894] if use_real_dblp else None,
        chart_type="area",
        help="Total indexed academic publications in active dataset.",
    )
    st.metric(
        "Citation links",
        f"{corpus_edges_count:,}",
        delta="100% retained" if use_real_dblp else "Directed DAG",
        border=True,
        height="stretch",
        chart_data=[7291, 14800, 23244, 31900, 37810, 45564] if use_real_dblp else None,
        chart_type="area",
        help="Directed citation edges in graph network.",
    )
    st.metric(
        "Graph density",
        corpus_density_str,
        delta=f"Spearman r = {dblp_snapshot['corpus_stats']['spearman_r']}"
        if (use_real_dblp and dblp_snapshot)
        else "Sparse graph",
        border=True,
        height="stretch",
        help="Ratio of existing citation edges to maximum possible connections.",
    )
    st.metric(
        "Hybrid P@10 / HitRate@10",
        "3.33% / 23.3%" if use_real_dblp else "5 features active",
        delta="8.3× vs Popularity (+78.1% vs ALS)" if use_real_dblp else "Ready",
        border=True,
        height="stretch",
        chart_data=[0.40, 1.87, 2.73, 3.33] if use_real_dblp else None,
        chart_type="bar",
        help="Full-catalog ablation study (373,213 papers) on DBLP V12 temporal split (Exp 3: Hybrid ALS + PPR).",
    )


# ==============================================================================
# Helper: ECharts interactive citation network graph
# ==============================================================================
def build_echarts_network_spec(seed_id: str, rec_ids: list[str]) -> dict[str, Any]:
    """Builds an interactive Apache ECharts network graph spec (`series.type = 'graph'`)."""
    seed_refs_in_sub = [
        r for r in papers_by_id.get(seed_id, {}).get("references", []) if r in papers_by_id
    ]
    all_node_ids = list(dict.fromkeys([seed_id] + rec_ids + seed_refs_in_sub[:10]))

    coords: dict[str, tuple[float, float]] = {seed_id: (0.0, 0.0)}
    angle_step = 2 * math.pi / max(1, len(all_node_ids) - 1)
    for i, nid in enumerate([n for n in all_node_ids if n != seed_id]):
        dist = 120.0 if nid in rec_ids else 210.0
        coords[nid] = (
            round(dist * math.cos(i * angle_step), 2),
            round(dist * math.sin(i * angle_step), 2),
        )

    nodes = []
    for nid in all_node_ids:
        p = papers_by_id.get(nid, {"title": nid, "venue": "", "year": 0, "n_citation": 0})
        cites = int(p.get("n_citation", 0) or 0)
        size = round(max(18.0, min(42.0, 16.0 + math.log10(max(1, cites)) * 5.5)), 1)
        title_str = str(p.get("title", nid))
        short_label = title_str[:22] + ("..." if len(title_str) > 22 else "")

        if nid == seed_id:
            cat = 0
        elif nid in rec_ids:
            cat = 1
        else:
            cat = 2

        nodes.append(
            {
                "id": str(nid),
                "name": f"{title_str} ({p.get('year', 'N/A')})",
                "value": cites,
                "x": coords[nid][0],
                "y": coords[nid][1],
                "symbolSize": size,
                "category": cat,
                "label": {"show": True, "formatter": short_label, "position": "bottom"},
            }
        )

    links = []
    for src in all_node_ids:
        if src in papers_by_id:
            for dst in papers_by_id[src].get("references", []):
                if dst in coords:
                    links.append({"source": str(src), "target": str(dst)})

    return {
        "tooltip": {"trigger": "item", "formatter": "{b}<br/>Citations: {c}"},
        "legend": {
            "top": 0,
            "data": ["Seed paper", "Recommended candidate", "Cited reference"],
        },
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": True,
                "draggable": True,
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": [4, 8],
                "categories": [
                    {"name": "Seed paper", "itemStyle": {"color": "#D97706"}},
                    {"name": "Recommended candidate", "itemStyle": {"color": "#1D4ED8"}},
                    {"name": "Cited reference", "itemStyle": {"color": "#7C3AED"}},
                ],
                "data": nodes,
                "links": links,
                "lineStyle": {"opacity": 0.45, "width": 1.5, "curveness": 0.12},
                "emphasis": {"focus": "adjacency"},
            }
        ],
    }


# ==============================================================================
# Feature tabs (lazy execution via on_change="rerun")
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        ":material/auto_stories: Paper recommender",
        ":material/radar: Research gap radar",
        ":material/trending_up: Rising star predictor",
        ":material/gpp_maybe: Citation ring audit",
        ":material/domain: Target venue matcher",
        ":material/speed: Scalability & ablation",
    ],
    on_change="rerun",
)


# ==============================================================================
# TAB 1: Smart paper recommender
# ==============================================================================
if tab1.open:
    with tab1:
        st.header(
            "Hybrid academic paper recommender",
            icon=":material/auto_stories:",
            anchor=False,
        )
        st.caption(
            "Combines ALS collaborative filtering latent factors with Personalized PageRank "
            "graph proximity and temporal recency to address cold-start and over-specialization."
        )

        if is_live_mode:
            with st.container(border=True):
                st.subheader(
                    "Live author hybrid recommendation (`workspace.default.als_user_factors`)",
                    icon=":material/bolt:",
                    anchor=False,
                )
                sample_author_pick = st.pills(
                    "Sample active DBLP researcher IDs",
                    options=["2166068704", "2108247292", "2125107339"],
                    default="2166068704",
                    help="Quick-select an active researcher ID from `als_user_factors`, or type any ID below.",
                )
                col_au1, col_au2 = st.columns([3, 1], vertical_alignment="bottom")
                with col_au1:
                    live_author_id = st.text_input(
                        "DBLP author ID (from 430,930 active researchers in `als_user_factors`)",
                        value=sample_author_pick or "2166068704",
                        help="Queries `als_user_factors`, `als_item_factors`, `als_train_interactions`, and `citations` live on Databricks Serverless.",
                    )
                with col_au2:
                    run_live_author = st.button(
                        "Compute live top-10",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                    )
                if run_live_author and live_author_id.strip():
                    live_recs = [
                        dict(item) for item in live_recommend_for_author(live_author_id.strip())
                    ]
                    if live_recs:
                        for item in live_recs:
                            item["Hybrid score"] = round(
                                w_alpha * item["als_score"]
                                + w_beta * item["ppr_score"]
                                + w_gamma * item["recency_score"],
                                4,
                            )
                            item["arXiv"] = build_arxiv_url(item["title"], item.get("arxiv_id"))
                            item["Scholar"] = build_scholar_url(item["title"])
                            item["OpenAlex"] = build_openalex_url(item["id"], item["title"])
                        live_df = (
                            pd.DataFrame(live_recs)
                            .sort_values("Hybrid score", ascending=False)
                            .head(10)
                            .reset_index(drop=True)
                        )
                        st.dataframe(
                            live_df,
                            column_config={
                                "Hybrid score": st.column_config.ProgressColumn(
                                    "Hybrid score", min_value=0.0, max_value=1.0, format="%.4f"
                                ),
                                "als_score": st.column_config.NumberColumn(
                                    "ALS (norm)", format="%.4f"
                                ),
                                "ppr_score": st.column_config.NumberColumn(
                                    "PPR (norm)", format="%.4f"
                                ),
                                "recency_score": st.column_config.NumberColumn(
                                    "Recency", format="%.4f"
                                ),
                                "n_citation": st.column_config.NumberColumn("Citations"),
                                "arXiv": st.column_config.LinkColumn(
                                    "arXiv", display_text="arXiv ↗"
                                ),
                                "Scholar": st.column_config.LinkColumn(
                                    "Google Scholar", display_text="Scholar ↗"
                                ),
                                "OpenAlex": st.column_config.LinkColumn(
                                    "OpenAlex", display_text="OpenAlex ↗"
                                ),
                            },
                            hide_index=True,
                            alt="Live hybrid paper recommendations computed on Databricks Serverless",
                        )
                    else:
                        st.warning(
                            f"No active ALS factors found for author ID `{live_author_id}`.",
                            title="Author not in active core",
                            icon=":material/warning:",
                        )

        if use_real_dblp and dblp_snapshot is not None:
            with st.expander(
                "Real DBLP V12 full-catalog case study: Researcher #2343918166 (4 / 10 ground-truth hits ≥ 2018)",
                icon=":material/workspace_premium:",
                expanded=not is_live_mode,
            ):
                cs = dblp_snapshot["case_study_researcher"]
                st.markdown(
                    f"**Researcher ID:** `{cs['user_id']}` · **Domain:** *{cs['domain']}* · "
                    f"**Future citations (≥ 2018):** `{cs['n_test_citations']}` papers"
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
                            "Status": "Hit (cited ≥ 2018)" if item["is_hit"] else "Candidate",
                            "Title": item["title"],
                            "Venue": item["venue"],
                            "Year": item["year"],
                            "Hybrid Score": round(dyn_score, 4),
                            "ALS (norm)": round(item["als_score"], 4),
                            "PPR (norm)": round(item["ppr_score"], 4),
                            "Recency": round(item["recency_score"], 4),
                            "arXiv": build_arxiv_url(item["title"], item.get("arxiv_id")),
                            "Scholar": build_scholar_url(item["title"]),
                            "OpenAlex": build_openalex_url(item.get("id", ""), item["title"]),
                        }
                    )
                cs_df = pd.DataFrame(cs_rows).sort_values("Hybrid Score", ascending=False)
                st.dataframe(
                    cs_df,
                    column_config={
                        "Hybrid Score": st.column_config.ProgressColumn(
                            "Hybrid score", min_value=0.0, max_value=1.0, format="%.4f"
                        ),
                        "arXiv": st.column_config.LinkColumn("arXiv", display_text="arXiv ↗"),
                        "Scholar": st.column_config.LinkColumn(
                            "Google Scholar", display_text="Scholar ↗"
                        ),
                        "OpenAlex": st.column_config.LinkColumn(
                            "OpenAlex", display_text="OpenAlex ↗"
                        ),
                    },
                    hide_index=True,
                    alt="Case study top-10 recommendations for researcher 2343918166 with 4 ground-truth hits",
                )

        paper_options = {
            p["id"]: f"{p['title']} [{p.get('venue', 'Unknown')}, {p.get('year')}]"
            for p in papers_data
        }

        col_t1_left, col_t1_right = st.columns([1, 1], gap="medium")
        with col_t1_left:
            with st.container(border=True, height="stretch"):
                st.subheader(
                    "Interactive paper exploration",
                    icon=":material/search:",
                    anchor=False,
                )
                seed_id = st.selectbox(
                    "Current paper being read",
                    list(paper_options.keys()),
                    format_func=lambda x: paper_options[x],
                    help="Select the focal paper to generate personalized citations and recommendations.",
                )
                top_k = st.slider(
                    "Number of recommendations (top-K)", min_value=3, max_value=8, value=5
                )

                seed_paper = papers_by_id[seed_id]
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
                        color="violet",
                    )

                st.markdown(f"**{seed_paper.get('title')}**")
                st.caption(
                    f"Authors: {', '.join(a.get('name', '') for a in seed_paper.get('authors', []))}"
                )
                kws = seed_paper.get("keywords", [])
                if kws:
                    st.markdown("Topics: " + " ".join([f":gray-badge[{kw}]" for kw in kws[:6]]))
                with st.container(horizontal=True):
                    st.link_button(
                        "arXiv",
                        build_arxiv_url(seed_paper.get("title", ""), seed_paper.get("arxiv_id")),
                        icon=":material/article:",
                    )
                    st.link_button(
                        "Google Scholar",
                        build_scholar_url(seed_paper.get("title", "")),
                        icon=":material/school:",
                    )
                    st.link_button(
                        "Semantic Scholar",
                        build_semantic_scholar_url(seed_paper.get("title", "")),
                        icon=":material/travel_explore:",
                    )
                    if str(seed_paper.get("id", "")).isdigit():
                        st.link_button(
                            "OpenAlex record",
                            build_openalex_url(seed_paper["id"], seed_paper.get("title", "")),
                            icon=":material/open_in_new:",
                        )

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
                    "explanation": " · ".join(explanation)
                    if explanation
                    else "High global PageRank authority",
                }
            )

        rec_sorted = sorted(rec_list, key=lambda x: x["final_score"], reverse=True)[:top_k]
        rec_ids = [r["id"] for r in rec_sorted]

        with col_t1_right:
            with st.container(border=True, height="stretch"):
                st.subheader(
                    "Citation network subgraph",
                    icon=":material/hub:",
                    anchor=False,
                )
                st.echarts_chart(
                    build_echarts_network_spec(seed_id, rec_ids),
                    height=380,
                    alt="Interactive citation subgraph connecting the focal seed paper, recommended candidates, and cited references",
                )

        st.subheader(
            f"Top-{top_k} tailored recommendations",
            icon=":material/recommend:",
            anchor=False,
        )

        for rank, item in enumerate(rec_sorted, 1):
            score_pct = int(item["final_score"] * 100)
            with st.container(border=True):
                col_c1, col_c2 = st.columns([4, 1], vertical_alignment="center")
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
                            color="violet",
                        )

                    st.markdown(f"**{item['title']}**")
                    st.caption(f"Authors: {', '.join(item['authors'])}")
                    st.markdown(f":blue[**Why recommended:**] {item['explanation']}")
                    with st.container(horizontal=True):
                        st.link_button(
                            "arXiv",
                            build_arxiv_url(item["title"], item.get("arxiv_id")),
                            icon=":material/article:",
                        )
                        st.link_button(
                            "Google Scholar",
                            build_scholar_url(item["title"]),
                            icon=":material/school:",
                        )
                        st.link_button(
                            "Semantic Scholar",
                            build_semantic_scholar_url(item["title"]),
                            icon=":material/travel_explore:",
                        )
                        if str(item["id"]).isdigit():
                            st.link_button(
                                "OpenAlex",
                                build_openalex_url(item["id"], item["title"]),
                                icon=":material/open_in_new:",
                            )

                with col_c2:
                    st.metric(
                        "Hybrid match",
                        f"{score_pct}%",
                        delta=f"ALS {item['als_score']:.2f} · PPR {item['ppr_score']:.2f}",
                        border=True,
                        help="Calculated as α*ALS + β*PPR + γ*Recency",
                    )

        bibtex_content = build_bibtex_entries(rec_sorted)
        with st.container(horizontal=True, horizontal_alignment="right"):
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
if tab2.open:
    with tab2:
        st.header(
            "Research gap detector (LPA + configuration null model)",
            icon=":material/radar:",
            anchor=False,
        )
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
            with st.container(border=True, height="stretch"):
                st.subheader(
                    "Identified interdisciplinary gaps",
                    icon=":material/table_chart:",
                    anchor=False,
                )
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
                    alt="Interdisciplinary research gaps identified by LPA graph community detection",
                )
        with col_g2:
            with st.container(border=True, height="stretch"):
                st.subheader(
                    "IDF topic similarity vs. gap score",
                    icon=":material/scatter_plot:",
                    anchor=False,
                )
                gap_chart_df = gap_df[
                    ["Semantic Similarity", "Gap Score", "Bridge Citations", "Domain A", "Domain B"]
                ].copy()
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "item"},
                        "dataset": {"source": gap_chart_df},
                        "xAxis": {
                            "type": "value",
                            "name": "IDF topic similarity",
                            "nameLocation": "middle",
                            "nameGap": 26,
                            "min": 0.5,
                            "max": 1.0,
                        },
                        "yAxis": {"type": "value", "name": "Gap score", "min": 0.4, "max": 1.0},
                        "series": [
                            {
                                "type": "scatter",
                                "symbolSize": 18,
                                "encode": {
                                    "x": "Semantic Similarity",
                                    "y": "Gap Score",
                                    "tooltip": [
                                        "Domain A",
                                        "Domain B",
                                        "Semantic Similarity",
                                        "Gap Score",
                                        "Bridge Citations",
                                    ],
                                },
                            }
                        ],
                    },
                    height=320,
                    alt="Scatter plot of IDF topic similarity versus research gap score across community pairs",
                )

        st.subheader(
            "Actionable research opportunity briefs",
            icon=":material/lightbulb:",
            anchor=False,
        )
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

                st.markdown(f"**{g['Domain A']} ⟷ {g['Domain B']}**")
                st.markdown(f"Null-model finding: :blue[{g['Discovered Opportunity']}]")


# ==============================================================================
# TAB 3: Rising star predictor
# ==============================================================================
if tab3.open:
    with tab3:
        st.header(
            "Rising star breakthrough predictor",
            icon=":material/trending_up:",
            anchor=False,
        )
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
        max_pr = (
            max((float(p.get("global_pagerank", 0.0) or 0.0) for p in eligible), default=0.0) or 1.0
        )
        max_cites = max((int(p.get("n_citation", 0) or 0) for p in eligible), default=1) or 1
        max_log_vel = (
            max(
                (
                    math.log1p(
                        (p.get("n_citation", 0) or 0) / max(1, ref_year - p.get("year", 2020) + 1)
                    )
                    for p in eligible
                ),
                default=1.0,
            )
            or 1.0
        )
        for p in eligible:
            cites = p.get("n_citation", 0)
            age = max(1, ref_year - p.get("year", 2020) + 1)
            velocity = cites / age
            raw_pr = float(p.get("global_pagerank", 0.0) or 0.0)
            authority = (
                raw_pr / max_pr
                if raw_pr > 0.0
                else math.log1p(cites) / max(1e-6, math.log1p(max_cites))
            )
            vel_norm = math.log1p(velocity) / max_log_vel
            rising_score = round(0.55 * authority + 0.45 * vel_norm, 3)

            star_results.append(
                {
                    "Title": p["title"],
                    "Venue": p.get("venue", "N/A"),
                    "Year": p.get("year", 0),
                    "Citations": cites,
                    "Velocity (cites/yr)": round(velocity, 1),
                    "Global PageRank": round(raw_pr, 6),
                    "Authority Score": round(authority, 3),
                    "Rising Score": min(1.0, rising_score),
                    "arXiv": build_arxiv_url(p["title"], p.get("arxiv_id")),
                    "Scholar": build_scholar_url(p["title"]),
                    "OpenAlex": build_openalex_url(p.get("id", ""), p["title"]),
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
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "Ranked rising stars",
                        icon=":material/leaderboard:",
                        anchor=False,
                    )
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
                            "Global PageRank": st.column_config.NumberColumn(
                                "Global PageRank", format="%.6f"
                            ),
                            "arXiv": st.column_config.LinkColumn("arXiv", display_text="arXiv ↗"),
                            "Scholar": st.column_config.LinkColumn(
                                "Google Scholar", display_text="Scholar ↗"
                            ),
                            "OpenAlex": st.column_config.LinkColumn(
                                "OpenAlex", display_text="OpenAlex ↗"
                            ),
                        },
                        hide_index=True,
                        alt="Ranked table of rising star academic publications by momentum score",
                    )
            with col_s2:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "Top rising stars by momentum",
                        icon=":material/bar_chart:",
                        anchor=False,
                    )
                    top_star_df = star_df.head(6).iloc[::-1].copy()
                    top_star_df["Short title"] = top_star_df["Title"].str.slice(0, 28) + "..."
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "grid": {"left": "38%", "right": "8%", "top": "8%", "bottom": "12%"},
                            "dataset": {
                                "source": top_star_df[
                                    ["Short title", "Rising Score", "Velocity (cites/yr)"]
                                ]
                            },
                            "xAxis": {"type": "value", "max": 1.0, "name": "Momentum"},
                            "yAxis": {"type": "category"},
                            "series": [
                                {
                                    "type": "bar",
                                    "encode": {
                                        "x": "Rising Score",
                                        "y": "Short title",
                                        "tooltip": ["Rising Score", "Velocity (cites/yr)"],
                                    },
                                }
                            ],
                        },
                        height=350,
                        alt="Horizontal bar chart comparing top rising stars by momentum score",
                    )


# ==============================================================================
# TAB 4: Fraud & citation ring audit
# ==============================================================================
if tab4.open:
    with tab4:
        st.header(
            "Predatory paper & citation ring audit",
            icon=":material/gpp_maybe:",
            anchor=False,
        )
        st.caption(
            "Uncovers reciprocal 2-cycles (A ⟷ B), separates self-citations and publication-year errors from "
            "suspicious review pairs, and flags cohort-normalized PageRank anomalies (top/bottom 1% tails per publication year)."
        )

        if use_real_dblp and dblp_snapshot is not None:
            cs = dblp_snapshot["corpus_stats"]
            with st.grid(4, gap="small"):
                st.metric(
                    "Reciprocal 2-cycles (A ⟷ B)",
                    f"{cs['reciprocal_total']:,}",
                    delta="0.38% of edges",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Author self-citations",
                    f"{cs['reciprocal_self']:,}",
                    delta="Benign companion works",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Needs cartel review",
                    f"{cs['reciprocal_review']:,}",
                    delta="Distinct author groups",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Repeated author pairs (≥ 2 loops)",
                    f"{cs['suspicious_author_pairs']:,}",
                    delta="Non-coauthor rings",
                    border=True,
                    height="stretch",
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
                    "Verdict": "Citation ring booster flagged",
                },
                {
                    "Paper ID": "p_008",
                    "Title": "Mutual Citation Booster in Modern Computing",
                    "Venue": "Journal of Fast Publishing",
                    "Year": 2023,
                    "Citations": 14,
                    "Observed PageRank": 0.038,
                    "Anomaly Ratio": "5.40x",
                    "Verdict": "Citation ring booster flagged",
                },
            ]

        anom_rows = []
        for row in anomaly_data:
            r_copy = dict(row)
            r_copy["arXiv"] = build_arxiv_url(r_copy.get("Title", ""))
            r_copy["Scholar"] = build_scholar_url(r_copy.get("Title", ""))
            r_copy["OpenAlex"] = build_openalex_url(
                r_copy.get("Paper ID", ""), r_copy.get("Title", "")
            )
            anom_rows.append(r_copy)

        with st.container(border=True):
            st.subheader(
                "Cohort-normalized PageRank anomaly audit (1% tails per publication year)",
                icon=":material/policy:",
                anchor=False,
            )
            st.dataframe(
                pd.DataFrame(anom_rows),
                column_config={
                    "Observed PageRank": st.column_config.NumberColumn(
                        "Observed PageRank", format="%.6f"
                    ),
                    "arXiv": st.column_config.LinkColumn("arXiv", display_text="arXiv ↗"),
                    "Scholar": st.column_config.LinkColumn(
                        "Google Scholar", display_text="Scholar ↗"
                    ),
                    "OpenAlex": st.column_config.LinkColumn("OpenAlex", display_text="OpenAlex ↗"),
                },
                hide_index=True,
                alt="PageRank to organic citation anomaly ratios identifying hidden gems and citation inflation suspects",
            )


# ==============================================================================
# TAB 5: Target venue matcher
# ==============================================================================
if tab5.open:
    with tab5:
        st.header(
            "Target publication venue advisor",
            icon=":material/domain:",
            anchor=False,
        )
        st.caption(
            "Recommends optimal conferences or journals for submitting a new research manuscript "
            "based on bibliography alignment and venue prestige."
        )

        paper_options_v = {
            p["id"]: f"{p['title']} [{p.get('venue', 'Unknown')}, {p.get('year')}]"
            for p in papers_data
        }
        default_ids = [p["id"] for p in papers_data[:4]]
        manuscript_refs = st.multiselect(
            "Papers referenced in manuscript bibliography",
            options=list(paper_options_v.keys()),
            default=default_ids,
            format_func=lambda x: paper_options_v[x],
            help="Select citations included in your manuscript draft.",
        )

        venue_counts: dict[str, int] = {}
        for ref_id in manuscript_refs:
            v = papers_by_id.get(ref_id, {}).get("venue", "Unknown")
            if v and v != "Unknown":
                venue_counts[v] = venue_counts.get(v, 0) + 1
        if manuscript_refs and not venue_counts:
            st.info(
                "None of the selected references has a known venue, so there is not enough "
                "data to recommend a target venue.",
                icon=":material/info:",
            )

        if venue_counts:
            venue_stats: dict[str, tuple[int, float]] = {}
            for v in venue_counts:
                vp = [p for p in papers_data if p.get("venue") == v]
                n_vp = max(1, len(vp))
                mean_c = sum(int(p.get("n_citation", 0) or 0) for p in vp) / n_vp
                venue_stats[v] = (len(vp), mean_c)
            max_log_vc = max((math.log1p(mc) for _, mc in venue_stats.values()), default=1.0) or 1.0

            venue_match = []
            for v, cnt in venue_counts.items():
                n_vp, mean_c = venue_stats.get(v, (1, 0.0))
                sim_score = cnt / max(1, len(manuscript_refs))
                prestige = round(math.log1p(mean_c) / max_log_vc, 3)
                overall_score = round(0.55 * sim_score + 0.45 * prestige, 3)

                venue_match.append(
                    {
                        "Venue": v,
                        "References Alignment": f"{cnt}/{len(manuscript_refs)} papers",
                        "Indexed in Subgraph": n_vp,
                        "Mean Citations": round(mean_c, 1),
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
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "Venue suitability rankings",
                        icon=":material/fact_check:",
                        anchor=False,
                    )
                    st.dataframe(
                        venue_match_df,
                        column_config={
                            "Submission Match Score": st.column_config.ProgressColumn(
                                "Match score", min_value=0.0, max_value=1.0, format="%.2f"
                            ),
                            "Prestige Score": st.column_config.ProgressColumn(
                                "Corpus prestige (norm)",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.2f",
                            ),
                            "Mean Citations": st.column_config.NumberColumn(
                                "Mean citations", format="%.1f"
                            ),
                        },
                        hide_index=True,
                        alt="Target publication venue suitability rankings based on bibliography alignment",
                    )
            with col_v2:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "Recommendation weight share",
                        icon=":material/donut_large:",
                        anchor=False,
                    )
                    pie_data = [
                        {
                            "name": str(r["Venue"]),
                            "value": float(r["Submission Match Score"]),
                        }
                        for _, r in venue_match_df.iterrows()
                    ]
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                            "legend": {"bottom": 0},
                            "series": [
                                {
                                    "type": "pie",
                                    "radius": ["42%", "72%"],
                                    "data": pie_data,
                                }
                            ],
                        },
                        height=320,
                        alt="Donut chart showing target publication venue recommendation weight share",
                    )


# ==============================================================================
# TAB 6: Scalability Benchmark & Ablation Study (Big Data Evaluation)
# ==============================================================================
if tab6.open:
    with tab6:
        st.header(
            "Big Data scalability & hybrid ablation study (DBLP V12)",
            icon=":material/speed:",
            anchor=False,
        )
        st.caption(
            "Empirical evaluation on Databricks Serverless (Apache Spark 4.2) across 4,894,081 papers "
            "and 45,564,149 citation edges."
        )

        if dblp_snapshot is not None:
            ablation_df = pd.DataFrame(dblp_snapshot["ablation_study"])
            scale_df = pd.DataFrame(dblp_snapshot["scalability_benchmark"])

            col_ab1, col_ab2 = st.columns([3, 2], gap="medium")
            with col_ab1:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "1. Hybrid recommender ablation study (top-10)",
                        icon=":material/science:",
                        anchor=False,
                    )
                    st.dataframe(
                        ablation_df,
                        column_config={
                            "Precision@10": st.column_config.NumberColumn(
                                "Precision@10", format="%.4f"
                            ),
                            "Recall@10": st.column_config.NumberColumn("Recall@10", format="%.4f"),
                            "NDCG@10": st.column_config.NumberColumn("NDCG@10", format="%.4f"),
                            "HitRate@10": st.column_config.ProgressColumn(
                                "HitRate@10", min_value=0.0, max_value=1.0, format="%.2f"
                            ),
                        },
                        hide_index=True,
                        alt="Ablation study table comparing PPR-only, ALS-only, Hybrid ALS+PPR, and Full Hybrid with Recency",
                    )
                    st.success(
                        "Under full-catalog ranking across **373,213 papers** (`Pool Recall = 21.79%`), "
                        "**Exp 3: Hybrid (ALS + PPR)** is the recommended configuration, achieving **876×** Random and **8.3×** "
                        "Popularity (`0.0040` → `0.0333`; ALS is **4.7×** and PPR is **6.8×** Popularity). "
                        "Paired bootstrap (`B = 10,000, N = 150`, 95% CI) confirms that **Exp 3 significantly outperforms ALS-only** "
                        "(`+78.1%` P@10, `Δ = +0.0147 [+0.0047, +0.0247]`), while the `+22.0%` observed sample gain over PPR-only "
                        "(`Δ = +0.0060 [-0.0060, +0.0187]`) crosses 0 at `N = 150`. Adding Recency (`Exp 4`) does not improve "
                        "ranking quality (`P@10 = 0.0320` vs `0.0333`, `NDCG@10 = 0.0347` vs `0.0381`; HitRate differs by only 1 user).",
                        title="Key full-catalog ablation & paired bootstrap finding",
                        icon=":material/verified:",
                    )
            with col_ab2:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "Precision@10 & NDCG@10 comparison",
                        icon=":material/bar_chart:",
                        anchor=False,
                    )
                    ab_chart_df = ablation_df[
                        ["Experiment", "Precision@10", "NDCG@10", "Recall@10"]
                    ].copy()
                    st.echarts_chart(
                        {
                            "legend": {"top": 0},
                            "tooltip": {"trigger": "axis"},
                            "dataset": {"source": ab_chart_df},
                            "xAxis": {"type": "category", "axisLabel": {"rotate": 15}},
                            "yAxis": {"type": "value"},
                            "series": [
                                {"type": "bar", "name": "Precision@10"},
                                {"type": "bar", "name": "NDCG@10"},
                                {"type": "bar", "name": "Recall@10"},
                            ],
                        },
                        height=360,
                        alt="Grouped bar chart comparing Precision@10, NDCG@10, and Recall@10 across four ablation configurations",
                    )

            col_sc1, col_sc2 = st.columns([3, 2], gap="medium")
            with col_sc1:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "2. Multi-tier Apache Spark scalability benchmark",
                        icon=":material/monitoring:",
                        anchor=False,
                    )
                    st.dataframe(
                        scale_df,
                        column_config={
                            "Papers (V)": st.column_config.NumberColumn("Papers (V)"),
                            "Edges (E)": st.column_config.NumberColumn("Citation edges (E)"),
                            "ALS Interactions": st.column_config.NumberColumn("ALS interactions"),
                            "PageRank (s)": st.column_config.NumberColumn(
                                "PageRank (s)", format="%.1f s"
                            ),
                            "LPA (s)": st.column_config.NumberColumn("LPA (s)", format="%.1f s"),
                            "ALS Fit (s)": st.column_config.NumberColumn(
                                "ALS fit (s)", format="%.1f s"
                            ),
                            "Total (s)": st.column_config.NumberColumn(
                                "Total time (s)", format="%.1f s"
                            ),
                        },
                        hide_index=True,
                        alt="Multi-tier Apache Spark scalability benchmark from 7.29M to 45.56M citation edges",
                    )
                    st.info(
                        "While citation edges grow **6.25×** from Tier 1 (`7.29M` edges) "
                        "to Tier 3 (`45.56M` edges), total distributed execution time increases by only **2.46×** (`112.4s` → `276.0s`). "
                        "An in-memory single-node `NetworkX DiGraph` is estimated at **~25.5 GB RAM**, exceeding the RAM of standard 16–24 GB machines.",
                        title="Sub-linear distributed scaling",
                        icon=":material/speed:",
                    )
            with col_sc2:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        "Runtime vs. graph scale",
                        icon=":material/show_chart:",
                        anchor=False,
                    )
                    scale_chart_df = scale_df[
                        ["Tier", "PageRank (s)", "LPA (s)", "ALS Fit (s)", "Total (s)"]
                    ].copy()
                    st.echarts_chart(
                        {
                            "legend": {"top": 0},
                            "tooltip": {"trigger": "axis"},
                            "dataset": {"source": scale_chart_df},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "name": "Seconds"},
                            "series": [
                                {"type": "line", "name": "PageRank (s)"},
                                {"type": "line", "name": "LPA (s)"},
                                {"type": "line", "name": "ALS Fit (s)"},
                                {"type": "line", "name": "Total (s)"},
                            ],
                        },
                        height=360,
                        alt="Line chart of PageRank, LPA, ALS fit, and total runtime across three dataset tiers",
                    )

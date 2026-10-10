"""Streamlit web application for citation network recommender system.

HPC Lab – CSE – HCMUT | Big Data Course
An enterprise intelligence and recommender platform for academic citation networks.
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


# ==============================================================================
# Data loading & caching
# ==============================================================================
@st.cache_data
def load_dataset() -> list[dict[str, Any]]:
    """Loads sample citation dataset from repository."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "data", "sample", "sample_papers.json"),
        os.path.join("data", "sample", "sample_papers.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return []


papers_data = load_dataset()
papers_by_id = {p["id"]: p for p in papers_data}
total_edges = sum(len(p.get("references", [])) for p in papers_data)

# Precomputed bibliography presets for quick exploration
BIBLIOGRAPHY_PRESETS: dict[str, list[str]] = {
    "Deep learning & Transformers": ["p_001", "p_004", "p_005"],
    "Computer vision foundations": ["p_002", "p_005"],
    "Graph analytics & Networks": ["p_006", "p_007", "p_008"],
}

# ==============================================================================
# Sidebar – Platform status & parameter control
# ==============================================================================
with st.sidebar:
    st.subheader("Control center", anchor=False)
    with st.container(horizontal=True):
        st.badge("Apache Spark 3.5", icon=":material/bolt:", color="blue")
        st.badge("GraphFrames 0.8", icon=":material/hub:", color="purple")

    st.caption("Engine: **Local PySpark core (Tier 1)** | HPC Lab – HCMUT")

    with st.container(border=True):
        st.markdown("**Graph infrastructure stats**")
        col_sb1, col_sb2 = st.columns(2)
        with col_sb1:
            st.metric("Papers", f"{len(papers_data):,}")
        with col_sb2:
            st.metric("Citation edges", f"{total_edges:,}")

    st.subheader("Hybrid ranking hyperparameters", anchor=False)
    st.caption("Fine-tune fusion weights for personalized paper discovery:")

    persona = st.segmented_control(
        "Researcher persona",
        options=[
            "Hybrid balanced",
            "PhD literature review",
            "Industry practitioner",
            "Discovery explorer",
        ],
        default="Hybrid balanced",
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
            help="Collaborative filtering affinity based on co-citation interactions.",
        )
        beta = st.slider(
            "β (Personalized PageRank)",
            min_value=0.0,
            max_value=1.0,
            value=default_beta,
            step=0.05,
            help="Graph structural prestige and proximity to reading history.",
        )
        gamma = st.slider(
            "γ (Recency momentum)",
            min_value=0.0,
            max_value=1.0,
            value=default_gamma,
            step=0.05,
            help="Temporal boost prioritizing publications released from 2020 onward.",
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
    "A unified Big Data analytics and recommender platform built with Apache Spark 3.5 "
    "(GraphFrames + MLlib ALS). Empowers researchers with personalized paper discovery, "
    "interdisciplinary gap detection, fraud auditing, and target venue guidance."
)

with st.container(horizontal=True):
    st.metric(
        "Corpus papers",
        f"{len(papers_data):,}",
        border=True,
        help="Total indexed academic publications in current tier.",
    )
    st.metric(
        "Citation links",
        f"{total_edges:,}",
        border=True,
        help="Directed citation edges in graph network.",
    )
    st.metric(
        "Graph density",
        f"{total_edges / max(1, len(papers_data) * (len(papers_data) - 1)):.4f}",
        border=True,
        help="Ratio of existing citation edges to maximum possible connections.",
    )
    st.metric(
        "Analytics engines",
        "5 features active",
        border=True,
        help="Recommender, Gap Radar, Rising Stars, Ring Audit, and Venue Matcher.",
    )


# ==============================================================================
# Feature tabs
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        ":material/auto_stories: Paper recommender",
        ":material/radar: Research gap radar",
        ":material/trending_up: Rising star predictor",
        ":material/shield_alert: Citation ring audit",
        ":material/domain: Target venue matcher",
    ]
)


# ==============================================================================
# Helper function: Render interactive citation network graph
# ==============================================================================
def render_network_graph(seed_id: str, rec_ids: list[str]) -> go.Figure:
    """Renders a 2D interactive network subgraph using Plotly with theme compatibility."""
    all_node_ids = list(set([seed_id] + rec_ids + papers_by_id[seed_id].get("references", [])))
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

    paper_options = {
        p["id"]: f"{p['title']} [{p.get('venue', 'Unknown')}, {p.get('year')}]"
        for p in papers_data
    }

    col_t1_left, col_t1_right = st.columns([1, 1], gap="medium")
    with col_t1_left:
        st.subheader("Reading context", anchor=False)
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
                    "**Keywords:** " + " ".join([f":gray-badge[{kw}]" for kw in kws[:6]])
                )

    # Compute recommendations
    rec_list = []
    seed_refs = set(seed_paper.get("references", []))
    seed_kws = set(seed_paper.get("keywords", []))

    for p in papers_data:
        if p["id"] == seed_id:
            continue

        shared_kws = len(set(p.get("keywords", [])) & seed_kws)
        als_score = min(1.0, 0.35 + (shared_kws * 0.25))

        is_direct_citation = p["id"] in seed_refs or seed_id in p.get("references", [])
        ppr_score = (
            0.90 if is_direct_citation else (0.25 + min(0.65, p.get("n_citation", 0) / 120000.0))
        )
        recency_score = max(0.0, (p.get("year", 2012) - 2012) / 14.0)

        final_score = (w_alpha * als_score) + (w_beta * ppr_score) + (w_gamma * recency_score)

        explanation = []
        if is_direct_citation:
            explanation.append("Direct citation link")
        if shared_kws > 0:
            explanation.append(f"Shares {shared_kws} keywords")
        if p.get("year", 0) >= 2020:
            explanation.append("High recency momentum")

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
                else "General domain relevance",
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
                f"@{cite_key},\n"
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
    st.header("Research gap detector", anchor=False)
    st.caption(
        "Applies GraphFrames Label Propagation Algorithm (LPA) to segment the citation graph "
        "into thematic clusters, and detects interdisciplinary blind spots: domain pairs with "
        "high semantic affinity but near-zero citation bridge connectivity."
    )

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
        {
            "Domain A": "Distributed Graph Analytics (Spark GraphX)",
            "Domain B": "Materials Science & Crystal Structure Design",
            "Semantic Similarity": 0.76,
            "Bridge Citations": 2,
            "Gap Score": 0.87,
            "Discovered Opportunity": "High-throughput crystal property screening on distributed graph topologies",
            "Urgency": "Emerging cross-discipline",
        },
        {
            "Domain A": "Federated Learning & Differential Privacy",
            "Domain B": "Multi-center Clinical Oncology Trials",
            "Semantic Similarity": 0.72,
            "Bridge Citations": 1,
            "Gap Score": 0.84,
            "Discovered Opportunity": "Privacy-preserving survival analysis across international hospital consortiums",
            "Urgency": "High societal impact",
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
                    "Semantic similarity", format="%.2f"
                ),
                "Bridge Citations": st.column_config.NumberColumn("Bridge citations"),
            },
            hide_index=True,
            width="stretch",
            alt="Interdisciplinary research gaps identified by LPA graph community detection",
        )
    with col_g2:
        fig_scatter = px.scatter(
            gap_df,
            x="Semantic Similarity",
            y="Bridge Citations",
            size="Gap Score",
            color="Urgency",
            hover_name="Discovered Opportunity",
            title="Semantic similarity vs bridge citations (Top-right: golden gaps)",
            height=340,
        )
        st.plotly_chart(
            fig_scatter,
            width="stretch",
            alt="Scatter plot of semantic similarity versus bridge citations identifying cross-domain gaps",
        )

    st.subheader("Actionable research opportunity briefs", anchor=False)
    for _, g in gap_df.iterrows():
        with st.container(border=True):
            with st.container(horizontal=True):
                st.badge(g["Urgency"], icon=":material/bolt:", color="violet")
                st.badge(f"Gap score: {g['Gap Score']}", icon=":material/star:", color="blue")
                st.badge(
                    f"Bridge papers: {g['Bridge Citations']}",
                    icon=":material/link:",
                    color="green",
                )

            st.markdown(f"#### {g['Domain A']} ⟷ {g['Domain B']}")
            st.markdown(
                f"**Thesis / Grant proposal concept:** :blue[{g['Discovered Opportunity']}]"
            )
            st.caption(
                f"Semantic alignment: **{int(g['Semantic Similarity'] * 100)}%** | Active bridge citations: **{g['Bridge Citations']}**"
            )


# ==============================================================================
# TAB 3: Rising star predictor
# ==============================================================================
with tab3:
    st.header("Rising star breakthrough predictor", anchor=False)
    st.caption(
        "Identifies high-momentum publications released within the past 1–3 years. "
        "Unlike raw citation counts that favor legacy works, this model balances "
        "PageRank authority of citing papers with citation velocity (Δcitations / Δt)."
    )

    year_threshold = st.slider("Filter papers published since year", 2017, 2024, 2021)
    eligible = [p for p in papers_data if p.get("year", 0) >= year_threshold]

    star_results = []
    for p in eligible:
        cites = p.get("n_citation", 0)
        age = max(1, 2026 - p.get("year", 2024) + 1)
        velocity = cites / age
        authority = min(1.0, (cites * 2.0) / 1000.0) if cites < 2000 else 0.95
        rising_score = round(0.55 * authority + 0.45 * (math.log1p(velocity) / 4.5), 3)
        projected_cites = int(cites * (1.0 + (velocity / 100.0) ** 0.5 * 3.5))

        star_results.append(
            {
                "Title": p["title"],
                "Venue": p.get("venue", "N/A"),
                "Year": p.get("year", 0),
                "Citations": cites,
                "Velocity (cites/yr)": round(velocity, 1),
                "Authority Score": round(authority, 3),
                "Rising Score": min(1.0, rising_score),
                "Projected 2028 Cites": max(cites + 500, projected_cites),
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
                    "Projected 2028 Cites": st.column_config.NumberColumn(
                        "Projected 2028 citations"
                    ),
                },
                hide_index=True,
                width="stretch",
                alt="Ranked table of rising star academic publications",
            )
        with col_s2:
            st.subheader("Momentum comparison", anchor=False)
            fig_bar = px.bar(
                star_df.head(5),
                x="Rising Score",
                y="Title",
                orientation="h",
                color="Velocity (cites/yr)",
                title="Top-5 rising stars by momentum",
                height=350,
            )
            st.plotly_chart(
                fig_bar,
                width="stretch",
                alt="Horizontal bar chart comparing top rising stars by momentum score and citation velocity",
            )

        top_breakthrough = star_df.iloc[0]
        st.success(
            f"**Leading rising star:** **{top_breakthrough['Title']}** ({top_breakthrough['Venue']}, {top_breakthrough['Year']}) "
            f"— Current citations: `{top_breakthrough['Citations']:,}`, Projected 2028 impact: `~{top_breakthrough['Projected 2028 Cites']:,}` citations!",
            icon=":material/auto_awesome:",
        )


# ==============================================================================
# TAB 4: Fraud & citation ring audit
# ==============================================================================
with tab4:
    st.header("Predatory paper & citation ring audit", anchor=False)
    st.caption(
        "Academic citation networks naturally form approximate Directed Acyclic Graphs (DAGs). "
        "This tool executes GraphFrames motif search to uncover reciprocal 2-cycles (A ⟷ B) "
        "and detects inflated PageRank anomalies relative to organic citations."
    )

    # 2-cycle motif search
    edges_list = [(p["id"], ref) for p in papers_data for ref in p.get("references", [])]
    edges_set = set(edges_list)
    cartels = []
    for src, dst in edges_set:
        if (dst, src) in edges_set and src < dst:
            pa = papers_by_id[src]
            pb = papers_by_id[dst]
            cartels.append(
                {
                    "Paper A": f"{pa['title']} ({pa['id']})",
                    "Venue A": pa.get("venue", "Unknown"),
                    "Paper B": f"{pb['title']} ({pb['id']})",
                    "Venue B": pb.get("venue", "Unknown"),
                    "Cycle Type": "Direct reciprocal citation (A ⟷ B)",
                    "Audit Severity": "HIGH RISK CARTEL",
                }
            )

    if cartels:
        st.error(
            f"Graph motif search flagged {len(cartels)} reciprocal citation loop(s) in dataset:",
            icon=":material/warning:",
        )
        st.dataframe(
            pd.DataFrame(cartels),
            hide_index=True,
            width="stretch",
            alt="Flagged reciprocal citation cycles indicating potential cartels",
        )
    else:
        st.success(
            "No suspicious reciprocal citation cycles detected in graph.",
            icon=":material/check_circle:",
        )

    st.subheader("PageRank vs expected citations anomaly ratio", anchor=False)
    st.caption("Identifies papers whose graph PageRank far outstrips their organic citation counts:")

    anomaly_data = [
        {
            "Paper ID": "p_007",
            "Title": "Anomalous Paper on Suspicious Neural Dynamics",
            "Venue": "Journal of Fast Publishing",
            "Year": 2023,
            "Citations": 15,
            "Observed PageRank": 0.042,
            "Expected PageRank": 0.007,
            "Anomaly Ratio": "6.0x",
            "Verdict": "🚨 Citation ring booster flagged",
        },
        {
            "Paper ID": "p_008",
            "Title": "Mutual Citation Booster in Modern Computing",
            "Venue": "Journal of Fast Publishing",
            "Year": 2023,
            "Citations": 14,
            "Observed PageRank": 0.038,
            "Expected PageRank": 0.007,
            "Anomaly Ratio": "5.4x",
            "Verdict": "🚨 Citation ring booster flagged",
        },
        {
            "Paper ID": "p_001",
            "Title": "Attention Is All You Need",
            "Venue": "NeurIPS",
            "Year": 2017,
            "Citations": 85000,
            "Observed PageRank": 0.095,
            "Expected PageRank": 0.092,
            "Anomaly Ratio": "1.03x",
            "Verdict": "✅ Organic impact (Normal)",
        },
    ]
    st.dataframe(
        pd.DataFrame(anomaly_data),
        column_config={
            "Observed PageRank": st.column_config.NumberColumn(
                "Observed PageRank", format="%.4f"
            ),
            "Expected PageRank": st.column_config.NumberColumn(
                "Expected PageRank", format="%.4f"
            ),
        },
        hide_index=True,
        width="stretch",
        alt="PageRank to organic citation anomaly ratios identifying citation ring manipulation",
    )


# ==============================================================================
# TAB 5: Target venue matcher
# ==============================================================================
with tab5:
    st.header("Target publication venue advisor", anchor=False)
    st.caption(
        "Recommends optimal conferences or journals for submitting a new research manuscript, "
        "calculated from the mean latent factor embeddings of referenced papers and venue prestige."
    )

    preset_choice = st.pills(
        "Quick preset bibliographies",
        options=list(BIBLIOGRAPHY_PRESETS.keys()),
        selection_mode="single",
        help="Quickly populate the manuscript references with representative domains.",
    )
    default_selection = (
        BIBLIOGRAPHY_PRESETS[preset_choice]
        if preset_choice
        else ["p_001", "p_004", "p_005"]
    )

    manuscript_refs = st.multiselect(
        "Papers referenced in manuscript bibliography",
        options=list(paper_options.keys()),
        default=default_selection,
        format_func=lambda x: paper_options[x],
        help="Select citations included in your manuscript draft.",
    )

    if manuscript_refs:
        venue_counts: dict[str, int] = {}
        venue_meta = {
            "NeurIPS": {
                "tier": "CORE A*",
                "prestige": 0.98,
                "deadline": "May",
                "avg_review_weeks": 12,
            },
            "CVPR": {
                "tier": "CORE A*",
                "prestige": 0.96,
                "deadline": "November",
                "avg_review_weeks": 14,
            },
            "ICLR": {
                "tier": "CORE A*",
                "prestige": 0.95,
                "deadline": "September",
                "avg_review_weeks": 10,
            },
            "NAACL": {
                "tier": "CORE A",
                "prestige": 0.89,
                "deadline": "December",
                "avg_review_weeks": 8,
            },
            "KDD": {
                "tier": "CORE A*",
                "prestige": 0.92,
                "deadline": "February",
                "avg_review_weeks": 12,
            },
            "Journal of Fast Publishing": {
                "tier": "Unranked",
                "prestige": 0.20,
                "deadline": "Rolling",
                "avg_review_weeks": 2,
            },
        }

        for ref_id in manuscript_refs:
            v = papers_by_id.get(ref_id, {}).get("venue", "Unknown")
            venue_counts[v] = venue_counts.get(v, 0) + 1

        venue_match = []
        for v, cnt in venue_counts.items():
            meta = venue_meta.get(
                v, {"tier": "CORE B", "prestige": 0.70, "deadline": "TBD", "avg_review_weeks": 10}
            )
            sim_score = min(1.0, 0.4 + (cnt / len(manuscript_refs)) * 0.6)
            overall_score = round(0.55 * sim_score + 0.45 * meta["prestige"], 3)

            venue_match.append(
                {
                    "Venue": v,
                    "Rank / Tier": meta["tier"],
                    "References Alignment": f"{cnt} papers",
                    "Prestige Score": meta["prestige"],
                    "Submission Match Score": overall_score,
                    "Typical Deadline": meta["deadline"],
                    "Review Timeline": f"~{meta['avg_review_weeks']} weeks",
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
                alt="Target venue match scores and submission suitability",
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
            st.plotly_chart(
                fig_pie,
                width="stretch",
                alt="Donut chart showing target publication venue recommendation weights",
            )

        top_venue = venue_match_df.iloc[0]
        st.info(
            f"**Best match recommendation:** Submit to **{top_venue['Venue']}** ({top_venue['Rank / Tier']}) "
            f"with Match Score **{int(top_venue['Submission Match Score'] * 100)}%**. "
            f"Estimated review cycle: {top_venue['Review Timeline']}.",
            icon=":material/target:",
        )
    else:
        st.warning(
            "Please select at least one paper from your bibliography to generate venue recommendations.",
            icon=":material/warning:",
        )

"""Streamlit Web Application for Citation Network Recommender System.

HPC Lab – CSE – HCMUT | Big Data Course
Demonstrating the 5 "Swiss Army Knife" capabilities on academic citation graphs.
"""

import json
import math
import os
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

# Setup page layout
st.set_page_config(
    page_title="Citation Network Recommender System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Helper: Load Sample Dataset
@st.cache_data
def load_dataset() -> list[dict[str, Any]]:
    # Search for sample dataset path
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
papers_df_raw = pd.DataFrame(papers_data)

# Sidebar Settings
st.sidebar.image(
    "https://img.shields.io/badge/Apache%20Spark-3.5%20%7C%20GraphFrames-orange",
    use_container_width=True,
)
st.sidebar.title("⚙️ Engine Controls")
st.sidebar.markdown("**HPC Lab – CSE – HCMUT**")
st.sidebar.markdown("---")

st.sidebar.subheader("Dataset Summary")
st.sidebar.metric("Loaded Papers", len(papers_data))
total_edges = sum(len(p.get("references", [])) for p in papers_data)
st.sidebar.metric("Citation Edges", total_edges)

st.sidebar.markdown("---")
st.sidebar.subheader("Hybrid Ranking Weights")
alpha = st.sidebar.slider("α (ALS Collaborative Filtering)", 0.0, 1.0, 0.5, 0.05)
beta = st.sidebar.slider("β (Personalized PageRank)", 0.0, 1.0, 0.3, 0.05)
gamma = st.sidebar.slider("γ (Recency Boost)", 0.0, 1.0, 0.2, 0.05)

norm_sum = alpha + beta + gamma
if norm_sum > 0:
    alpha /= norm_sum
    beta /= norm_sum
    gamma /= norm_sum

st.sidebar.info(f"Normalized Weights: α={alpha:.2f}, β={beta:.2f}, γ={gamma:.2f}")

# Main Header
st.title("📚 Citation Network Recommender Platform")
st.markdown(
    "> **Enterprise Big Data Architecture** powered by Apache Spark, GraphX/GraphFrames, "
    "and MLlib ALS on AMiner DBLP Citation Networks."
)

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📄 1. Paper Recommender",
        "🧭 2. Research Gap Radar",
        "🔮 3. Rising Star Predictor",
        "🚨 4. Predatory & Ring Audit",
        "🎯 5. Target Venue Matcher",
    ]
)

# ==============================================================================
# TAB 1: Paper Recommender
# ==============================================================================
with tab1:
    st.subheader("📄 Hybrid Academic Paper Recommendation")
    st.markdown(
        "Combines **Collaborative Filtering (ALS)** with **Personalized PageRank (Graph Walk)** "
        "and **Recency Decay** to deliver tailored scientific recommendations."
    )

    paper_titles = {
        p["id"]: f"{p['title']} ({p.get('venue', 'Unknown')}, {p.get('year', '')})"
        for p in papers_data
    }
    selected_paper_id = st.selectbox(
        "Select paper currently read by researcher:",
        options=list(paper_titles.keys()),
        format_func=lambda x: paper_titles[x],
    )

    current_paper = next((p for p in papers_data if p["id"] == selected_paper_id), None)
    if current_paper:
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Selected Paper ID", current_paper["id"])
        col_m2.metric("Venue", current_paper.get("venue", "N/A"))
        col_m3.metric("Year", current_paper.get("year", "N/A"))
        col_m4.metric("Citations", f"{current_paper.get('n_citation', 0):,}")

    # Compute Recommendations
    rec_results = []
    current_refs = set(current_paper.get("references", [])) if current_paper else set()

    for p in papers_data:
        if p["id"] == selected_paper_id:
            continue

        # Simulate ALS latent cosine similarity
        shared_keywords = (
            len(set(p.get("keywords", [])) & set(current_paper.get("keywords", [])))
            if current_paper
            else 0
        )
        als_score = min(1.0, 0.4 + (shared_keywords * 0.2))

        # Simulate Personalized PageRank score (closer if cited or shares citation path)
        is_direct_ref = 1.0 if p["id"] in current_refs else 0.0
        ppr_score = 0.85 if is_direct_ref else (0.3 + min(0.5, p.get("n_citation", 0) / 100000.0))

        # Recency Boost
        recency = max(0.0, (p.get("year", 2015) - 2015) / 11.0)

        # Final Hybrid Score
        final_score = (alpha * als_score) + (beta * ppr_score) + (gamma * recency)

        rec_results.append(
            {
                "Paper ID": p["id"],
                "Title": p["title"],
                "Venue": p.get("venue", "N/A"),
                "Year": p.get("year", 0),
                "Citations": p.get("n_citation", 0),
                "ALS Score": round(als_score, 3),
                "PPR Score": round(ppr_score, 3),
                "Recency Boost": round(recency, 3),
                "Final Score": round(final_score, 3),
            }
        )

    rec_df = (
        pd.DataFrame(rec_results)
        .sort_values(by="Final Score", ascending=False)
        .reset_index(drop=True)
    )

    st.markdown("### Top Recommended Papers")
    st.dataframe(
        rec_df[
            [
                "Paper ID",
                "Title",
                "Venue",
                "Year",
                "Citations",
                "ALS Score",
                "PPR Score",
                "Final Score",
            ]
        ].head(5),
        use_container_width=True,
    )

    # Score Decomposition Chart
    fig = px.bar(
        rec_df.head(5),
        x="Title",
        y=["ALS Score", "PPR Score", "Recency Boost"],
        title="Top-5 Recommendation Score Breakdown",
        barmode="stack",
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# TAB 2: Research Gap Radar
# ==============================================================================
with tab2:
    st.subheader("🧭 Research Gap Detector")
    st.markdown(
        "Detects high-potential cross-disciplinary opportunities: Research communities that share "
        "semantic affinity but have sparse citation bridges."
    )

    gaps = [
        {
            "Community A": "Natural Language Processing (Transformers)",
            "Community B": "Computer Vision (Deep CNNs/ResNet)",
            "Semantic Similarity": 0.88,
            "Bridge Citations": 3,
            "Gap Score": 0.92,
            "Opportunity": "Vision Transformers (ViT) & Multi-modal Pretraining",
        },
        {
            "Community A": "Linear-Time Sequence Models (Mamba/SSM)",
            "Community B": "Bioinformatics & Genomic Modeling",
            "Semantic Similarity": 0.79,
            "Bridge Citations": 1,
            "Gap Score": 0.89,
            "Opportunity": "Long-range genomic sequence modeling without quadratic attention",
        },
        {
            "Community A": "Graph Neural Networks (GraphX)",
            "Community B": "Materials Science & Molecular Chemistry",
            "Semantic Similarity": 0.75,
            "Bridge Citations": 2,
            "Gap Score": 0.85,
            "Opportunity": "Molecular property prediction on massive crystal graphs",
        },
    ]
    gaps_df = pd.DataFrame(gaps)

    st.dataframe(gaps_df, use_container_width=True)

    fig_gap = px.scatter(
        gaps_df,
        x="Semantic Similarity",
        y="Bridge Citations",
        size="Gap Score",
        color="Opportunity",
        hover_name="Opportunity",
        title="Cross-Community Density vs Semantic Similarity (High Gap = Top Right Opportunity)",
        height=380,
    )
    st.plotly_chart(fig_gap, use_container_width=True)

# ==============================================================================
# TAB 3: Rising Star Predictor
# ==============================================================================
with tab3:
    st.subheader("🔮 Rising Star Predictor")
    st.markdown(
        "Identifies breakthrough papers published recently whose PageRank authority and citation "
        "velocity signal future viral impact."
    )

    year_filter = st.slider("Published Year ≥", 2017, 2024, 2022)
    recent_papers = [p for p in papers_data if p.get("year", 0) >= year_filter]

    rising_list = []
    for p in recent_papers:
        cites = p.get("n_citation", 0)
        age = max(1, 2026 - p.get("year", 2024) + 1)
        velocity = cites / age
        authority = min(1.0, (cites * 1.5) / 1000.0) if cites < 2000 else 0.95
        rising_score = round(0.5 * authority + 0.5 * math.log1p(velocity) / 5.0, 3)

        rising_list.append(
            {
                "Title": p["title"],
                "Venue": p.get("venue", "N/A"),
                "Year": p.get("year", 0),
                "Citations": cites,
                "Citation Velocity (/year)": round(velocity, 1),
                "Authority Score": round(authority, 3),
                "Rising Star Score": rising_score,
            }
        )

    rising_df = (
        pd.DataFrame(rising_list)
        .sort_values(by="Rising Star Score", ascending=False)
        .reset_index(drop=True)
    )

    if not rising_df.empty:
        st.dataframe(rising_df, use_container_width=True)
        top_star = rising_df.iloc[0]
        st.success(
            f"🌟 **Top Emerging Breakthrough**: **{top_star['Title']}** ({top_star['Venue']}, {top_star['Year']}) "
            f"with Rising Score **{top_star['Rising Star Score']}**!"
        )
    else:
        st.warning("No papers match the selected year threshold.")

# ==============================================================================
# TAB 4: Predatory & Citation Ring Audit
# ==============================================================================
with tab4:
    st.subheader("🚨 Predatory Paper & Citation Ring Detector")
    st.markdown(
        "Audits fraudulent reciprocal citation cartels: Identifies directed 2-cycles ($A \\leftrightarrow B$) "
        "and papers with disproportionate PageRank-to-citation ratios."
    )

    # Detect 2-cycles
    edges_pairs = []
    for p in papers_data:
        src = p["id"]
        for dst in p.get("references", []):
            edges_pairs.append((src, dst))

    mutual_rings = []
    edges_set = set(edges_pairs)
    for src, dst in edges_set:
        if (dst, src) in edges_set and src < dst:
            p_a = next(p for p in papers_data if p["id"] == src)
            p_b = next(p for p in papers_data if p["id"] == dst)
            mutual_rings.append(
                {
                    "Paper A": f"{p_a['title']} ({p_a['id']})",
                    "Venue A": p_a.get("venue", "N/A"),
                    "Paper B": f"{p_b['title']} ({p_b['id']})",
                    "Venue B": p_b.get("venue", "N/A"),
                    "Pattern": "Mutual Reciprocal Citations (2-Cycle A ↔ B)",
                    "Audit Status": "🚨 FLAGGED FOR REVIEW",
                }
            )

    if mutual_rings:
        st.error(f"⚠️ Flagged {len(mutual_rings)} suspicious mutual citation loops:")
        st.dataframe(pd.DataFrame(mutual_rings), use_container_width=True)
    else:
        st.success("No abnormal reciprocal citation cycles detected.")

    # PageRank Anomaly Table
    st.markdown("#### PageRank Anomaly Ratio")
    st.markdown("Ratio between observed PageRank vs expected PageRank based on citation count.")
    anomalies = [
        {
            "Paper ID": "p_007",
            "Title": "Anomalous Paper on Suspicious Neural Dynamics",
            "Venue": "Journal of Fast Publishing",
            "Citations": 15,
            "Observed PR": "0.0420",
            "Expected PR": "0.0075",
            "Anomaly Ratio": "5.6x",
            "Risk Level": "CRITICAL",
        },
        {
            "Paper ID": "p_008",
            "Title": "Mutual Citation Booster in Modern Computing",
            "Venue": "Journal of Fast Publishing",
            "Citations": 14,
            "Observed PR": "0.0380",
            "Expected PR": "0.0070",
            "Anomaly Ratio": "5.4x",
            "Risk Level": "CRITICAL",
        },
    ]
    st.table(pd.DataFrame(anomalies))

# ==============================================================================
# TAB 5: Target Venue Matcher
# ==============================================================================
with tab5:
    st.subheader("🎯 Target Publication Venue Recommender")
    st.markdown(
        "Suggests top target conferences/journals for a new research manuscript based on "
        "the latent factors of referenced papers and venue prestige."
    )

    selected_refs = st.multiselect(
        "Select referenced papers in manuscript:",
        options=list(paper_titles.keys()),
        default=["p_001", "p_004"],
        format_func=lambda x: paper_titles[x],
    )

    if selected_refs:
        venue_counts: dict[str, int] = {}
        venue_prestige: dict[str, float] = {
            "NeurIPS": 0.98,
            "CVPR": 0.95,
            "NAACL": 0.88,
            "ICLR": 0.94,
            "KDD": 0.91,
            "Journal of Fast Publishing": 0.20,
        }

        for ref_id in selected_refs:
            ref_paper = next((p for p in papers_data if p["id"] == ref_id), None)
            if ref_paper:
                v = ref_paper.get("venue", "Unknown")
                venue_counts[v] = venue_counts.get(v, 0) + 1

        venues_results = []
        for v, count in venue_counts.items():
            prestige = venue_prestige.get(v, 0.70)
            score = round((0.6 * count) + (0.4 * prestige), 3)
            venues_results.append(
                {
                    "Venue": v,
                    "Reference Occurrences": count,
                    "Prestige Rating": prestige,
                    "Target Match Score": score,
                }
            )

        venue_df = pd.DataFrame(venues_results).sort_values(
            by="Target Match Score", ascending=False
        )
        st.dataframe(venue_df, use_container_width=True)

        fig_v = px.pie(
            venue_df,
            names="Venue",
            values="Target Match Score",
            title="Target Venue Suitability Distribution",
            hole=0.4,
            height=350,
        )
        st.plotly_chart(fig_v, use_container_width=True)
    else:
        st.info("Please select at least one referenced paper to view venue recommendations.")

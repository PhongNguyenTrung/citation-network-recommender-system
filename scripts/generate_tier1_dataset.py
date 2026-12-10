"""Generate realistic Tier 1B benchmark academic citation dataset.

Implements Barabási-Albert preferential attachment model to generate a scale-free
citation network matching real-world power-law degree distributions and the AMiner DBLP schema.

Usage:
    python scripts/generate_tier1_dataset.py --num-papers 5000 --output data/sample/tier1_papers.json
"""

import argparse
import json
import os
import random
from typing import Any

VENUES: list[dict[str, Any]] = [
    {"name": "NeurIPS", "tier": "CORE A*", "weight": 0.15},
    {"name": "CVPR", "tier": "CORE A*", "weight": 0.14},
    {"name": "ICLR", "tier": "CORE A*", "weight": 0.12},
    {"name": "ICML", "tier": "CORE A*", "weight": 0.12},
    {"name": "KDD", "tier": "CORE A*", "weight": 0.10},
    {"name": "ACL", "tier": "CORE A*", "weight": 0.10},
    {"name": "AAAI", "tier": "CORE A*", "weight": 0.09},
    {"name": "IEEE TPAMI", "tier": "Journal Tier 1", "weight": 0.08},
    {"name": "Nature Machine Intelligence", "tier": "Journal Tier 1", "weight": 0.05},
    {"name": "Journal of Fast Publishing", "tier": "Unranked", "weight": 0.05},
]

TOPICS: list[dict[str, Any]] = [
    {
        "fos": "Machine Learning",
        "keywords": [
            "deep learning",
            "neural network",
            "transformer",
            "representation learning",
            "optimization",
        ],
        "adjectives": [
            "Efficient",
            "Scalable",
            "Robust",
            "Deep",
            "Adaptive",
            "Self-Supervised",
            "Unified",
        ],
        "nouns": ["Architectures", "Frameworks", "Foundations", "Representations", "Dynamics"],
    },
    {
        "fos": "Computer Vision",
        "keywords": [
            "object detection",
            "image segmentation",
            "convolutional neural network",
            "diffusion model",
            "visual transformer",
        ],
        "adjectives": ["High-Resolution", "Real-Time", "Cross-Modal", "Zero-Shot", "Hierarchical"],
        "nouns": [
            "Visual Recognition",
            "Image Synthesis",
            "Perception Systems",
            "3D Scene Understanding",
        ],
    },
    {
        "fos": "Natural Language Processing",
        "keywords": [
            "large language model",
            "attention mechanism",
            "prompt tuning",
            "semantic parsing",
            "text generation",
        ],
        "adjectives": [
            "Multilingual",
            "Pre-trained",
            "Generative",
            "Instruction-Tuned",
            "Conversational",
        ],
        "nouns": [
            "Language Modeling",
            "Reasoning Benchmarks",
            "Knowledge Retrieval",
            "Dialogue Agents",
        ],
    },
    {
        "fos": "Graph Mining & Analytics",
        "keywords": [
            "graph neural network",
            "pagerank",
            "node embedding",
            "community detection",
            "link prediction",
        ],
        "adjectives": ["Distributed", "Scalable", "Topology-Aware", "Heterogeneous", "Dynamic"],
        "nouns": [
            "Graph Analytics",
            "Network Embeddings",
            "Relational Inference",
            "Structural Motifs",
        ],
    },
]

AUTHORS_POOL: list[dict[str, str]] = [
    {"id": f"a_{i:04d}", "name": name}
    for i, name in enumerate(
        [
            "Yoshua Bengio",
            "Geoffrey Hinton",
            "Yann LeCun",
            "Andrew Ng",
            "Fei-Fei Li",
            "Demis Hassabis",
            "Ilya Sutskever",
            "Kaiming He",
            "Ashish Vaswani",
            "Ian Goodfellow",
            "Christopher Manning",
            "Michael Jordan",
            "Jure Leskovec",
            "Danqi Chen",
            "Oriol Vinyals",
            "Alex Graves",
            "Trevor Darrell",
            "Daphne Koller",
            "Bernhard Scholkopf",
            "David Silver",
            "Dawn Song",
            "Pieter Abbeel",
            "Chelsea Finn",
            "Percy Liang",
            "Sergey Levine",
            "Jian Sun",
            "Ross Girshick",
            "Rich Caruana",
            "Quoc Le",
            "Noam Shazeer",
        ]
    )
]


def generate_title(topic: dict[str, Any]) -> str:
    """Generate a realistic academic paper title."""
    adj = random.choice(topic["adjectives"])
    noun = random.choice(topic["nouns"])
    kw = random.choice(topic["keywords"]).title()
    templates = [
        f"{adj} {noun} for {kw}",
        f"{kw}: A {adj} Approach to {noun}",
        f"Towards {adj} {kw} via {noun}",
        f"{adj} {kw} with {noun}",
        f"Rethinking {kw} in {noun}",
    ]
    return random.choice(templates)


def generate_dataset(num_papers: int = 5000) -> list[dict[str, Any]]:
    """Generates synthetic scale-free academic citation dataset."""
    random.seed(42)
    papers: list[dict[str, Any]] = []
    in_degrees: dict[str, int] = {}

    venue_names = [v["name"] for v in VENUES]
    venue_weights = [v["weight"] for v in VENUES]

    print(
        f"🚀 Generating {num_papers:,} realistic academic papers with scale-free citation network..."
    )

    for i in range(num_papers):
        paper_id = f"p_{i:05d}"
        topic = random.choice(TOPICS)
        venue = random.choices(venue_names, weights=venue_weights)[0]
        year = random.randint(2012, 2024)

        # Select 1 to 4 authors
        num_authors = random.randint(1, 4)
        authors = random.sample(AUTHORS_POOL, min(num_authors, len(AUTHORS_POOL)))

        # Select keywords & FoS
        keywords = random.sample(topic["keywords"], random.randint(2, 4))
        fos = [
            {"name": topic["fos"], "w": round(random.uniform(0.85, 0.99), 2)},
            {"name": "Computer Science", "w": 0.95},
        ]

        # Preferential Attachment (Barabási-Albert model)
        # Papers cite older papers with probability proportional to existing citations
        references: list[str] = []
        eligible_older_papers = [p for p in papers if p["year"] <= year and p["id"] != paper_id]

        if eligible_older_papers:
            # Citation count determined by log-normal distribution (average 4-8 citations per paper)
            num_refs = min(len(eligible_older_papers), max(0, int(random.gauss(6, 3))))

            if num_refs > 0:
                # Preferential attachment weights: citation count + 1 smoothing
                weights = [in_degrees.get(p["id"], 0) + 1 for p in eligible_older_papers]
                total_w = sum(weights)
                norm_weights = [w / total_w for w in weights]

                selected_refs = set()
                # Sample without replacement
                candidates = random.choices(
                    eligible_older_papers, weights=norm_weights, k=num_refs * 2
                )
                for cand in candidates:
                    if cand["id"] not in selected_refs and len(selected_refs) < num_refs:
                        selected_refs.add(cand["id"])
                        in_degrees[cand["id"]] = in_degrees.get(cand["id"], 0) + 1

                references = sorted(selected_refs)

        title = generate_title(topic)
        in_degrees[paper_id] = in_degrees.get(paper_id, 0)

        paper = {
            "id": paper_id,
            "title": title,
            "authors": authors,
            "venue": venue,
            "year": year,
            "keywords": keywords,
            "fos": fos,
            "references": references,
            "n_citation": 0,  # Will update after all citations generated
        }
        papers.append(paper)

    # Update final n_citation from graph in-degree
    for paper in papers:
        cites = in_degrees.get(paper["id"], 0)
        # Scaled organic citations reflecting external citations
        multiplier = random.uniform(1.2, 5.0) if cites > 5 else 1.0
        paper["n_citation"] = int(cites * multiplier)

    total_citations = sum(len(p["references"]) for p in papers)
    print(f"✅ Generated {len(papers):,} papers and {total_citations:,} citation edges.")
    return papers


def main():
    parser = argparse.ArgumentParser(description="Generate Tier 1B benchmark citation dataset")
    parser.add_argument("--num-papers", type=int, default=5000, help="Number of papers to generate")
    parser.add_argument(
        "--output",
        type=str,
        default="data/sample/tier1_papers.json",
        help="Target output JSON path",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    dataset = generate_dataset(num_papers=args.num_papers)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"💾 Successfully saved dataset to {args.output}")


if __name__ == "__main__":
    main()

"""Experiment runner: TF-IDF vs semantic search (and two hybrids) on one dataset.

Everything retrieval-related is imported from src/. This file only loads data,
validates it, calls the existing engines, and writes results.

Run from the repository root:

    python main.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_corpus
from src.evaluate import evaluate_engine, summarise, summarise_by_type
from src.hybrid import HybridSearch
from src.semantic_search import SemanticSearch
from src.tfidf_search import TfidfSearch

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Assignment minimums, checked at run time rather than assumed.
MIN_DOCUMENTS = 30
MIN_QUERIES = 10
VALID_QUERY_TYPES = {"keyword", "semantic", "multi_concept"}


# --------------------------------------------------------------------------- #
# Dataset validation
# --------------------------------------------------------------------------- #
def validate_dataset(documents: list[dict], queries: list[dict]) -> dict:
    """Check assignment requirements that src/data.py does not already cover.

    src/data.py guarantees unique document ids and that every relevance label
    points at a real document. Here we add the size minimums, required fields,
    query types and non-empty text. Raises ValueError listing every problem.
    """
    problems: list[str] = []

    if len(documents) < MIN_DOCUMENTS:
        problems.append(f"Need >= {MIN_DOCUMENTS} documents, found {len(documents)}")
    if len(queries) < MIN_QUERIES:
        problems.append(f"Need >= {MIN_QUERIES} queries, found {len(queries)}")

    known_ids: set[str] = set()
    for doc in documents:
        for field in ("id", "title", "text"):
            if not str(doc.get(field, "")).strip():
                problems.append(f"Document {doc.get('id', '?')} has empty '{field}'")
        if doc.get("id") in known_ids:
            problems.append(f"Duplicate document id: {doc.get('id')}")
        known_ids.add(doc.get("id"))

    for query in queries:
        for field in ("id", "type", "query"):
            if not str(query.get(field, "")).strip():
                problems.append(f"Query {query.get('id', '?')} has empty '{field}'")
        if query.get("type") not in VALID_QUERY_TYPES:
            problems.append(
                f"Query {query.get('id', '?')} has unknown type {query.get('type')!r}; "
                f"expected one of {sorted(VALID_QUERY_TYPES)}"
            )
        relevant = query.get("relevant") or []
        if not relevant:
            problems.append(f"Query {query.get('id', '?')} has no relevance labels")
        for doc_id in relevant:
            if doc_id not in known_ids:
                problems.append(f"Query {query.get('id', '?')} references unknown doc {doc_id}")

    if problems:
        raise ValueError("Dataset validation failed:\n  - " + "\n  - ".join(problems))

    type_counts = pd.Series([q["type"] for q in queries]).value_counts().to_dict()
    return {
        "n_documents": len(documents),
        "n_queries": len(queries),
        "query_types": {k: int(v) for k, v in sorted(type_counts.items())},
        "mean_relevant_per_query": float(np.mean([len(q["relevant"]) for q in queries])),
    }


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #
def build_engines(documents: list[dict], alpha: float, rrf_c: int) -> dict:
    """Create the four systems under comparison, reusing the src/ classes."""
    tfidf = TfidfSearch(documents)
    semantic = SemanticSearch(documents)
    return {
        "tfidf": tfidf,
        "semantic": semantic,
        "hybrid_weighted": HybridSearch(tfidf, semantic, method="weighted", alpha=alpha),
        "hybrid_rrf": HybridSearch(tfidf, semantic, method="rrf", c=rrf_c),
    }


def evaluate_all(engines: dict, queries: list[dict], k: int) -> pd.DataFrame:
    """Same queries, same labels, same k for every system."""
    frames = [evaluate_engine(engine, queries, k=k, system_name=name) for name, engine in engines.items()]
    return pd.concat(frames, ignore_index=True)


def full_ranking(engine, query: str) -> list[tuple[str, float]]:
    """Every document ordered by score, for failure analysis beyond top-k."""
    scores = np.asarray(engine.score_all(query), dtype=float)
    order = np.argsort(-scores, kind="stable")
    return [(engine.doc_ids[i], float(scores[i])) for i in order]


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def comparison_per_query(per_query: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    """One row per query, one block of columns per system."""
    meta = (
        per_query.drop_duplicates("query_id")
        .set_index("query_id")[["type", "query", "relevant"]]
        .rename_axis("query_id")
    )
    blocks = []
    for system in systems:
        group = per_query[per_query["system"] == system].set_index("query_id")
        blocks.append(
            pd.DataFrame(
                {
                    f"{system}_hit": group["hit"],
                    f"{system}_rr": group["rr"].round(4),
                    f"{system}_top3": group["top_ids"],
                    f"{system}_best_relevant_rank": group["best_relevant_full_rank"],
                }
            )
        )
    out = meta.join(blocks)
    return out.reset_index()


def improvement_table(summary: pd.DataFrame, baseline: str = "tfidf") -> pd.DataFrame:
    """Metrics per system plus signed change against the TF-IDF baseline."""
    base = summary.set_index("system").loc[baseline]
    out = summary.copy()
    out["delta_hit_rate_at_3_vs_tfidf"] = (out["hit_rate_at_3"] - base["hit_rate_at_3"]).round(4)
    out["delta_mrr_at_3_vs_tfidf"] = (out["mrr_at_3"] - base["mrr_at_3"]).round(4)
    return out


def alpha_sweep(tfidf, semantic, queries: list[dict], k: int, alphas: list[float]) -> pd.DataFrame:
    """Exploratory only: how sensitive is the weighted hybrid to alpha?

    Reuses the already-built engines so no extra embedding work happens.
    """
    rows = []
    for alpha in alphas:
        hybrid = HybridSearch(tfidf, semantic, method="weighted", alpha=alpha)
        per_query = evaluate_engine(hybrid, queries, k=k, system_name=f"alpha_{alpha:g}")
        rows.append(
            {
                "alpha": alpha,
                "hit_rate_at_3": float(per_query["hit"].mean()),
                "mrr_at_3": float(per_query["rr"].mean()),
                "note": "exploratory sensitivity check, not a tuned result",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _bar_labels(ax, bars) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}",
            (bar.get_x() + bar.get_width() / 2, height),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )


def make_figures(summary: pd.DataFrame, by_type: pd.DataFrame, sweep: pd.DataFrame) -> list[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    systems = list(summary["system"])
    written: list[Path] = []

    for metric, label, filename in (
        ("hit_rate_at_3", "Hit Rate@3", "hit_rate_comparison.png"),
        ("mrr_at_3", "MRR@3", "mrr_comparison.png"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(systems, summary[metric], color="#4C72B0")
        _bar_labels(ax, bars)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)
        ax.set_title(f"{label} by retrieval method (n={int(summary['n_queries'].iloc[0])} queries)")
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        path = FIGURES_DIR / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    # Query-type comparison: two panels so both metrics stay readable.
    types = list(dict.fromkeys(by_type["type"]))
    width = 0.8 / max(len(systems), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, label in (
        (axes[0], "hit_rate_at_3", "Hit Rate@3"),
        (axes[1], "mrr_at_3", "MRR@3"),
    ):
        x = np.arange(len(types))
        for offset, system in enumerate(systems):
            values = [
                float(
                    by_type[(by_type["system"] == system) & (by_type["type"] == t)][metric].iloc[0]
                )
                for t in types
            ]
            ax.bar(x + offset * width, values, width, label=system)
        ax.set_xticks(x + width * (len(systems) - 1) / 2)
        ax.set_xticklabels(types, rotation=10)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)
        ax.set_title(f"{label} by query type")
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path = FIGURES_DIR / "query_type_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # Exploratory alpha sensitivity.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep["alpha"], sweep["hit_rate_at_3"], marker="o", label="Hit Rate@3")
    ax.plot(sweep["alpha"], sweep["mrr_at_3"], marker="s", label="MRR@3")
    ax.set_xlabel("alpha (0 = TF-IDF only, 1 = semantic only)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Exploratory: weighted-hybrid alpha sensitivity")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = FIGURES_DIR / "alpha_sensitivity.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    return written


# --------------------------------------------------------------------------- #
# Failure evidence
# --------------------------------------------------------------------------- #
def _fmt_ranking(ranking: list[tuple[str, float]], limit: int = 3) -> str:
    if not ranking:
        return "_no documents with a positive score_"
    return "; ".join(f"{doc_id} ({score:.3f})" for doc_id, score in ranking[:limit])


def write_failure_evidence(
    documents: list[dict], queries: list[dict], engines: dict, per_query: pd.DataFrame, k: int, path: Path
) -> Path:
    """Concrete, reproducible evidence: top-3 and relevant-doc ranks per system."""
    doc_titles = {d["id"]: d["title"] for d in documents}
    tfidf_rows = per_query[per_query["system"] == "tfidf"].set_index("query_id")
    sem_rows = per_query[per_query["system"] == "semantic"].set_index("query_id")

    groups: dict[str, list[str]] = {
        "A. TF-IDF fails, semantic succeeds": [],
        "B. Semantic fails, TF-IDF succeeds": [],
        "C. Both fail at 3": [],
        "D. Hit@3 succeeds, but the first relevant document is only at rank 3": [],
    }
    for query in queries:
        qid = query["id"]
        t_hit = int(tfidf_rows.loc[qid, "hit"])
        s_hit = int(sem_rows.loc[qid, "hit"])
        t_rr = float(tfidf_rows.loc[qid, "rr"])
        s_rr = float(sem_rows.loc[qid, "rr"])
        if t_hit == 0 and s_hit == 1:
            groups["A. TF-IDF fails, semantic succeeds"].append(qid)
        elif t_hit == 1 and s_hit == 0:
            groups["B. Semantic fails, TF-IDF succeeds"].append(qid)
        elif t_hit == 0 and s_hit == 0:
            groups["C. Both fail at 3"].append(qid)
        elif (t_hit and t_rr == 1.0 / 3.0) or (s_hit and s_rr == 1.0 / 3.0):
            groups["D. Hit@3 succeeds, but the first relevant document is only at rank 3"].append(qid)

    lines = [
        "# Failure evidence",
        "",
        "Generated by `python main.py` from the results actually produced by this run.",
        "Scores are raw engine scores: cosine similarity over TF-IDF vectors, and",
        "cosine similarity between L2-normalised sentence embeddings.",
        f"`k` for the reported ranking is {k}.",
        "",
    ]
    by_qid = {q["id"]: q for q in queries}
    for heading, qids in groups.items():
        lines += [f"## {heading}", ""]
        if not qids:
            lines += ["_No query in this run fell into this category._", ""]
            continue
        for qid in qids:
            query = by_qid[qid]
            t_scores = full_ranking(engines["tfidf"], query["query"])
            s_scores = full_ranking(engines["semantic"], query["query"])
            t_rank = {doc_id: i for i, (doc_id, _) in enumerate(t_scores, start=1)}
            s_rank = {doc_id: i for i, (doc_id, _) in enumerate(s_scores, start=1)}
            t_top = engines["tfidf"].search(query["query"], k=k)
            s_top = engines["semantic"].search(query["query"], k=k)
            lines += [
                f"### {qid} ({query['type']}) — \"{query['query']}\"",
                "",
                f"- Relevant documents: {', '.join(f'`{d}` ({doc_titles[d]})' for d in query['relevant'])}",
                f"- TF-IDF top-{k} (positive scores only): {_fmt_ranking(t_top, k)}",
                f"- Semantic top-{k}: {_fmt_ranking(s_top, k)}",
                f"- Ranks of relevant documents in the full {len(documents)}-document ranking: "
                + ", ".join(
                    f"`{d}` TF-IDF #{t_rank[d]} / semantic #{s_rank[d]}" for d in query["relevant"]
                ),
                "",
            ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TF-IDF vs semantic search experiment runner")
    parser.add_argument("--k", type=int, default=3, help="cut-off for Hit Rate and MRR (default 3)")
    parser.add_argument("--alpha", type=float, default=0.5, help="semantic weight for the weighted hybrid")
    parser.add_argument("--rrf-c", type=int, default=60, help="RRF constant c")
    parser.add_argument("--no-figures", action="store_true", help="skip chart generation")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be >= 1")
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")
    if args.rrf_c < 1:
        parser.error("--rrf-c must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = RESULTS_DIR
    figures_dir = FIGURES_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Information Retrieval: TF-IDF vs Semantic Search")
    print("=" * 78)

    documents, queries = load_corpus()
    stats = validate_dataset(documents, queries)
    print(f"Documents: {stats['n_documents']}  |  Queries: {stats['n_queries']}  |  "
          f"Types: {stats['query_types']}")
    print(f"Mean relevant docs per query: {stats['mean_relevant_per_query']:.2f}")
    print(f"Cut-off k = {args.k}, hybrid alpha = {args.alpha}, RRF c = {args.rrf_c}")

    print("\nBuilding engines (encoding 32 documents once, CPU only)...")
    engines = build_engines(documents, alpha=args.alpha, rrf_c=args.rrf_c)

    per_query = evaluate_all(engines, queries, k=args.k)
    summary = summarise(per_query)
    by_type = summarise_by_type(per_query)
    systems = list(engines)

    # --- headline numbers ---------------------------------------------------
    print("\nAggregate metrics")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nMetrics by query type")
    print(by_type.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- exploratory alpha sweep -------------------------------------------
    sweep = alpha_sweep(engines["tfidf"], engines["semantic"], queries, args.k, [0.0, 0.25, 0.5, 0.75, 1.0])
    print("\nExploratory alpha sensitivity (not part of the primary comparison)")
    print(sweep[["alpha", "hit_rate_at_3", "mrr_at_3"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- write tables -------------------------------------------------------
    baseline = per_query[per_query["system"].isin(["tfidf", "semantic"])]
    hybrid = per_query[per_query["system"].isin(["hybrid_weighted", "hybrid_rrf"])]
    comparison = comparison_per_query(per_query, systems)
    improvement = improvement_table(summary, baseline="tfidf")

    written: list[Path] = []
    for frame, name in (
        (baseline, "baseline_per_query.csv"),
        (hybrid, "hybrid_per_query.csv"),
        (comparison, "comparison_per_query.csv"),
        (improvement, "improvement_summary.csv"),
        (by_type, "per_type_summary.csv"),
        (sweep, "alpha_sensitivity.csv"),
    ):
        path = results_dir / name
        frame.to_csv(path, index=False, encoding="utf-8")
        written.append(path)

    evidence = write_failure_evidence(documents, queries, engines, per_query, args.k,
                                      results_dir / "failure_evidence.md")
    written.append(evidence)

    summary_json = {
        "k": args.k,
        "alpha": args.alpha,
        "rrf_c": args.rrf_c,
        "dataset": stats,
        "metrics": summary.round(4).to_dict(orient="records"),
        "metrics_by_type": by_type.round(4).to_dict(orient="records"),
        "note": "Aggregate metrics are computed identically for all systems. "
                "The alpha sweep in alpha_sensitivity.csv is exploratory.",
    }
    path = results_dir / "summary.json"
    path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    written.append(path)

    if not args.no_figures:
        written += make_figures(summary, by_type, sweep)

    print("\nFiles written:")
    for path in written:
        print(f"  {path.relative_to(ROOT)}")

    best = summary.sort_values(["mrr_at_3", "hit_rate_at_3"], ascending=False).iloc[0]
    print(f"\nBest mean reciprocal rank@3: {best['system']} ({best['mrr_at_3']:.3f})")
    print("Done. See reports/report.md for interpretation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

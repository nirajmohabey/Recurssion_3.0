"""Compare no-context generation vs RAG on a small labeled eval set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from configs.loader import load_config
from pipeline.stack import build_stack

from .analysis import analyze_answer_paths
from .metrics import mean_reciprocal_rank, recall_at_k, retrieval_mean_score, rouge_l_f1


def run_evaluation(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    ev = cfg.get("evaluation") or {}
    eval_path = Path(ev.get("eval_data_path_resolved", ""))
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation data not found: {eval_path}")

    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("eval JSON must be a list of objects")

    stack = build_stack(cfg, show_index_progress=False)
    rag = stack["rag"]
    retriever_top_k = int(cfg.get("retrieval", {}).get("top_k", 5))
    if retriever_top_k < 1:
        raise ValueError("retrieval.top_k must be positive")
    # A search that returns every passage always has full recall, so that depth measures nothing.
    corpus_size = stack["retriever"].size
    k_candidates = sorted(k for k in {1, 3, 5, retriever_top_k} if k <= retriever_top_k and k < corpus_size)

    rows_out: list[dict[str, Any]] = []
    recall_sums: dict[int, float] = {k: 0.0 for k in k_candidates}
    mrr_sum = 0.0
    gold_queries = 0

    util_scores: list[float] = []
    comp_rag: list[float] = []
    overlap_rag: list[float] = []

    for item in raw:
        query = item.get("query", "").strip()
        ref = item.get("reference_answer", "").strip()
        if not query or not ref:
            continue

        no_ctx = rag.answer_without_context(query)
        rag_res = rag.run(query)

        rouge_no = rouge_l_f1(no_ctx, ref)
        rouge_rag = rouge_l_f1(rag_res.answer, ref)
        retr_sim = retrieval_mean_score([hit.score for hit in rag_res.retrieved_hits])

        gold_raw = item.get("relevant_chunk_ids")
        if gold_raw is not None:
            if not isinstance(gold_raw, list):
                raise ValueError("relevant_chunk_ids must be a list")
            relevant = {str(x) for x in gold_raw}
        else:
            relevant = set()

        retrieved_ids = [hit.chunk_id for hit in rag_res.retrieved_hits]
        recall_row: dict[str, float] = {}
        mrr_val = 0.0
        if relevant:
            gold_queries += 1
            mrr_val = mean_reciprocal_rank(relevant, retrieved_ids)
            mrr_sum += mrr_val
            for kk in k_candidates:
                recall_row[str(kk)] = recall_at_k(relevant, retrieved_ids, kk)
                recall_sums[kk] += recall_row[str(kk)]

        analysis = analyze_answer_paths(
            query=query,
            reference_answer=ref,
            no_context_answer=no_ctx,
            rag_answer=rag_res.answer,
            retrieved_contexts=rag_res.used_context,
        )
        cu = analysis["rag"]["context_utilization_score"]
        util_scores.append(cu)
        comp_rag.append(float(analysis["rag"]["compression_ratio"]))
        overlap_rag.append(float(analysis["rag"]["query_answer_token_overlap"]))

        rows_out.append(
            {
                "query": query,
                "reference_answer": ref,
                "no_context_answer": no_ctx,
                "rag_answer": rag_res.answer,
                "completed_from_excerpt": rag_res.completed_from_excerpt,
                "rougeL_f1_no_context": rouge_no,
                "rougeL_f1_rag": rouge_rag,
                "retrieval_mean_score": retr_sim,
                "retrieval_quality_row": recall_row,
                "mean_reciprocal_rank": mrr_val,
                "answer_analysis": analysis,
                "context_utilization_score": cu,
                "retrieved_chunk_ids": retrieved_ids,
                "citations": [
                    {"chunk_id": cid, "score": sc}
                    for cid, sc in zip(rag_res.chunk_ids, rag_res.scores)
                ],
            }
        )

    n = len(rows_out)
    summary = {
        "n_items": n,
        "mean_rougeL_f1_no_context": (
            sum(r["rougeL_f1_no_context"] for r in rows_out) / n if n else 0.0
        ),
        "mean_rougeL_f1_rag": sum(r["rougeL_f1_rag"] for r in rows_out) / n if n else 0.0,
        "mean_retrieval_score": sum(r["retrieval_mean_score"] for r in rows_out) / n if n else 0.0,
    }

    retrieval_quality: dict[str, Any] = {
        "requires_gold_relevant_chunk_ids": True,
        "n_queries_with_gold": gold_queries,
        "n_passages": corpus_size,
        "k_values_evaluated": k_candidates,
        "mean_recall_at_k": {
            str(kk): (recall_sums[kk] / gold_queries if gold_queries else None) for kk in k_candidates
        },
        "mean_reciprocal_rank": (mrr_sum / gold_queries if gold_queries else None),
        "note": (
            "recall@k and MRR require each eval item to include "
            "`relevant_chunk_ids` matching corpus `chunk_id` values; "
            "otherwise means are null. Depths that cover the whole corpus are left out."
        ),
    }

    answer_analysis_block = {
        "aggregate": {
            "mean_context_utilization_score_rag": (
                sum(util_scores) / len(util_scores) if util_scores else 0.0
            ),
            "mean_compression_ratio_rag": sum(comp_rag) / len(comp_rag) if comp_rag else 0.0,
            "mean_query_answer_token_overlap_rag": (
                sum(overlap_rag) / len(overlap_rag) if overlap_rag else 0.0
            ),
        },
        "definitions": {
            "compression_ratio_rag": "chars(retrieved_context) / max(chars(rag_answer), 1)",
            "compression_ratio_no_context": "chars(query) / max(chars(answer), 1)",
            "context_utilization_score": "|tokens(context) ∩ tokens(answer)| / |tokens(answer)|",
            "query_answer_token_overlap": "token Jaccard(query, answer)",
        },
    }

    out = {
        "summary": summary,
        "retrieval_quality": retrieval_quality,
        "answer_analysis": answer_analysis_block,
        "items": rows_out,
    }
    out_path = Path(ev.get("output_path_resolved", "outputs/evaluation.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_evaluation()
    print("Wrote outputs/evaluation.json")

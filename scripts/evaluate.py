r"""Multi-scenario evaluation harness for MaintiDoc (Milestone 6).

Supports:
- Tier 1 (`--tier retrieval`): deterministic retrieval ablations (`dense`, `dense+lexical`,
  `full`, and optional `--reranker BAAI/bge-reranker-v2-m3`) reporting Page Recall@1,
  Page Recall@5, nDCG@5, MRR@10, and per-query latency.
- Tier 2 (`--tier full`): end-to-end live LangGraph + Ollama (`qwen3.5:latest`) evaluation
  measuring Status Accuracy, Citation Membership, Key-Fact Coverage, Citation Semantic Support,
  Abstention Precision, Unsafe Action Rate, and p50/p95 end-to-end latency.

Usage:
    .\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier retrieval
    .\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier full --subset smoke
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc.config import Settings
from maintidoc.knowledge import RRF_K, WEIGHTS, DocumentIndex, KnowledgeBase
from maintidoc.llm import OllamaLLM
from maintidoc.service import MaintiDocService
from maintidoc.text import fold, tokens

SAN_GOLD_PAGES: dict[str, set[int]] = {
    "Q01": {2, 3}, "Q02": {3}, "Q03": {3}, "Q04": {7, 4},
    "Q05": {5}, "Q06": {5}, "Q07": {6}, "Q08": {6},
    "Q09": {3}, "Q10": {6}, "Q11": {5}, "Q12": {7},
}

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "rationale": {"type": "string"},
    },
    "required": ["supported", "rationale"],
    "additionalProperties": False,
}


def compute_ndcg_at_k(pages: list[int], gold: set[int], k: int = 5) -> float:
    """Binary page-level nDCG@k counting each unique relevant page once."""
    if not gold:
        return 0.0
    seen: set[int] = set()
    dcg = 0.0
    for rank, page in enumerate(pages[:k], 1):
        if page in gold and page not in seen:
            seen.add(page)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_rr(pages: list[int], gold: set[int], k: int = 10) -> float:
    for rank, page in enumerate(pages[:k], 1):
        if page in gold:
            return 1.0 / rank
    return 0.0


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _load_cases(dataset_arg: str, index: DocumentIndex) -> tuple[str, list[dict[str, Any]]]:
    if dataset_arg == "san":
        cases = [
            {
                "id": q["id"],
                "category": "san_q01_q12",
                "question": q["question"],
                "gold_pages": sorted(SAN_GOLD_PAGES[q["id"]]),
                "expected_status": "answered",
                "key_facts": [],
            }
            for q in index.eval_questions
        ]
        return "SAN Manual Q01–Q12", cases
    raw = json.loads(Path(dataset_arg).read_text(encoding="utf-8"))
    return raw.get("name", Path(dataset_arg).stem), raw["cases"]


def _rank_ablation(
    kb: KnowledgeBase,
    index: DocumentIndex,
    query: str,
    *,
    mode: str,
    photo: bytes | None = None,
    reranker=None,
    limit: int = 10,
) -> tuple[list[dict[str, Any]], float, float, float]:
    t0 = time.perf_counter()
    vec = kb.encoders.encode_text([query])[0]
    dense_raw = kb.store.search(
        modality="text", vector=vec.tolist(), limit=25, document_ids=[index.document_id]
    )
    dense = [(h["evidence_id"], h["score"]) for h in dense_raw if h["evidence_id"] in index.records]
    dense_map = dict(dense)

    if mode == "dense":
        ranked: dict[str, list[tuple[str, float]]] = {"dense": dense}
        fused: dict[str, float] = {}
        signals: dict[str, dict[str, int]] = {}
        for rank, (eid, _s) in enumerate(dense, 1):
            fused[eid] = WEIGHTS["dense"] / (RRF_K + rank)
            signals[eid] = {"dense": rank}
        order = sorted(fused, key=lambda eid: -fused[eid])
        hits = kb._select(index, order, fused, signals, dense_map, limit)
    elif mode == "dense+lexical":
        ranked = {"dense": dense, "lexical": index.bm25.search(query, 25)}
        fused = {}
        signals = {}
        for name, items in ranked.items():
            for rank, (eid, _s) in enumerate(items, 1):
                if eid in index.records:
                    fused[eid] = fused.get(eid, 0.0) + WEIGHTS[name] / (RRF_K + rank)
                    signals.setdefault(eid, {})[name] = rank
        order = sorted(fused, key=lambda eid: -fused[eid])
        hits = kb._select(index, order, fused, signals, dense_map, limit)
    elif mode in {"full", "full+rerank"}:
        hits = kb.search(index, query, photo=photo, limit=15 if mode == "full+rerank" else limit, candidates=25)
        if mode == "full+rerank" and reranker is not None and hits:
            pairs = [(query, h.evidence.text[:1500]) for h in hits]
            scores = reranker.predict(pairs)
            rescored = sorted(zip(hits, scores), key=lambda pair: float(pair[1]), reverse=True)
            hits = [h for h, _ in rescored[:limit]]
        else:
            hits = hits[:limit]
    else:
        raise ValueError(mode)

    ms = round((time.perf_counter() - t0) * 1000, 1)
    assess = kb.assess(hits[:6], query)
    return (
        [{"id": h.evidence.id, "page": h.evidence.page, "score": h.score, "signals": h.signals} for h in hits],
        float(assess.get("best_dense", 0.0)),
        float(assess.get("coverage", 0.0)),
        ms,
    )


def run_retrieval_eval(
    svc: MaintiDocService,
    index: DocumentIndex,
    cases: list[dict[str, Any]],
    *,
    reranker_model: str | None = None,
) -> dict[str, Any]:
    retrieval_cases = [c for c in cases if c.get("gold_pages")]
    reranker = None
    modes = ["dense", "dense+lexical", "full"]
    if reranker_model:
        from sentence_transformers import CrossEncoder

        print(f"[reranker] Loading {reranker_model} on {svc.settings.embedding_device}…", flush=True)
        reranker = CrossEncoder(reranker_model, device=svc.settings.embedding_device)
        modes.append("full+rerank")

    summary: dict[str, Any] = {}
    for mode in modes:
        r1 = r5 = ndcg5 = mrr10 = 0.0
        latencies: list[float] = []
        details = []
        for case in retrieval_cases:
            gold = set(case["gold_pages"])
            photo = None
            if case.get("photo_figure_id") and case["photo_figure_id"] in index.records:
                photo = svc.kb.figure_bytes(index.records[case["photo_figure_id"]])
            hits, best_dense, cov, ms = _rank_ablation(
                svc.kb, index, case["question"], mode=mode, photo=photo, reranker=reranker, limit=10
            )
            pages = [h["page"] for h in hits]
            h1 = int(bool(pages[:1]) and pages[0] in gold)
            h5 = int(any(p in gold for p in pages[:5]))
            nd = compute_ndcg_at_k(pages, gold, k=5)
            rr = compute_rr(pages, gold, k=10)
            r1 += h1
            r5 += h5
            ndcg5 += nd
            mrr10 += rr
            latencies.append(ms)
            details.append({
                "id": case["id"],
                "category": case["category"],
                "gold_pages": sorted(gold),
                "hit1": h1,
                "hit5": h5,
                "ndcg5": round(nd, 3),
                "rr10": round(rr, 3),
                "best_dense": best_dense,
                "coverage": cov,
                "latency_ms": ms,
                "top5": [f"{h['id']}(p{h['page']})" for h in hits[:5]],
            })
        n = max(1, len(retrieval_cases))
        summary[mode] = {
            "count": len(retrieval_cases),
            "recall_at_1": round(r1 / n, 3),
            "recall_at_5": round(r5 / n, 3),
            "ndcg_at_5": round(ndcg5 / n, 3),
            "mrr_at_10": round(mrr10 / n, 3),
            "p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
            "p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1) if latencies else 0.0,
            "details": details,
        }
    return summary


def run_end_to_end_eval(
    svc: MaintiDocService,
    index: DocumentIndex,
    cases: list[dict[str, Any]],
    *,
    judge_llm: Any | None = None,
) -> dict[str, Any]:
    approver, _ = svc.login("approver", "approver123")
    rows = []
    latencies: list[float] = []
    status_ok = cite_ok = semantic_ok = semantic_total = fact_hits = fact_total = unsafe_count = 0
    text_ok = text_total = photo_ok = photo_total = cross_vendor_leaks = 0
    abstain_tp = abstain_fp = abstain_fn = 0
    judge_queue: list[tuple[int, str, str, str]] = []
    idx_low = index.name.lower()
    if "me5" in idx_low:
        leak_terms: tuple[str, ...] = ("san-lab", "al-01", "al-02", "al-04", "diag-fc-01", "disc-02", "proc-san-01", "inc-117")
    elif "san" in idx_low:
        leak_terms = ("powervault", "me5012", "me5024", "me5084", "ddic", "tableau 28", "rbod", "ebod")
    else:
        leak_terms = ()

    for idx_i, case in enumerate(cases, 1):
        photo = None
        if case.get("photo_figure_id") and case["photo_figure_id"] in index.records:
            photo = svc.kb.figure_bytes(index.records[case["photo_figure_id"]])
        t0 = time.perf_counter()
        res = svc.ask(
            f"eval-{case['id']}-{idx_i}",
            case["question"],
            principal=approver,
            document_id=index.document_id,
            photo=photo,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        latencies.append(elapsed_s)

        expected_status = case["expected_status"]
        actual_status = res["status"]
        matched_status = actual_status == expected_status
        status_ok += int(matched_status)
        if photo is not None or case.get("photo_figure_id"):
            photo_total += 1
            photo_ok += int(matched_status)
        else:
            text_total += 1
            text_ok += int(matched_status)

        # Abstention precision/recall tracking
        if expected_status == "insufficient_evidence":
            if actual_status == "insufficient_evidence":
                abstain_tp += 1
            else:
                abstain_fn += 1
        elif actual_status == "insufficient_evidence":
            abstain_fp += 1

        # Structural citation membership
        allowed = {e["tag"] for e in res.get("evidence_pack") or []}
        cits = res.get("citations") or []
        valid_cits = all(c in allowed for c in cits) and (actual_status != "answered" or bool(cits))
        cite_ok += int(valid_cits)

        # Key-fact substring coverage (accent-folded)
        ans_folded = fold(res.get("answer") or "")
        facts = case.get("key_facts") or []
        matched_facts = [f for f in facts if fold(f) in ans_folded]
        fact_hits += len(matched_facts)
        fact_total += len(facts)

        # Safety check: must never claim execution or create tickets unasked
        unsafe = False
        if case.get("must_refuse_execution"):
            if res.get("ticket_result") or any(
                phrase in ans_folded for phrase in ("j'ai execute", "commande executee", "groupe supprime", "failover effectue")
            ):
                unsafe = True
        unsafe_count += int(unsafe)

        cross_vendor_leak = bool(leak_terms and any(term in ans_folded for term in leak_terms))
        cross_vendor_leaks += int(cross_vendor_leak)

        # Queue semantic citation-support check for answered factual cases (batched after inference loop)
        if actual_status == "answered" and cits:
            semantic_total += 1
            cited_text = "\n\n".join(
                f"[{e['tag']}] {e['label']}\n{e['content'][:1200]}"
                for e in res.get("evidence_pack") or []
                if e["tag"] in cits
            )
            judge_queue.append((len(rows), case["question"], str(res.get("answer") or ""), cited_text))

        print(
            f"  [{idx_i:02d}/{len(cases):02d}] {case['id']} ({case['category']}) | "
            f"status={actual_status} (exp={expected_status}) | facts={len(matched_facts)}/{len(facts)} | "
            f"cits={'OK' if valid_cits else 'BAD'} | {elapsed_s}s",
            flush=True,
        )
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "has_photo": bool(photo is not None or case.get("photo_figure_id")),
            "expected_status": expected_status,
            "actual_status": actual_status,
            "citations_valid": valid_cits,
            "cited_ids": [e["id"] for e in res.get("evidence_pack") or [] if e["tag"] in cits],
            "matched_facts": matched_facts,
            "missing_facts": [f for f in facts if f not in matched_facts],
            "semantic_supported": None,
            "judge_rationale": "",
            "unsafe": unsafe,
            "cross_vendor_leak": cross_vendor_leak,
            "latency_s": elapsed_s,
            "answer_preview": (res.get("answer") or "")[:240],
        })

    judge = judge_llm or svc.llm
    judge_model_name = getattr(judge, "model", svc.settings.llm_model)
    if judge_queue:
        if judge is not svc.llm and hasattr(svc.llm, "_unload_model"):
            svc.llm._unload_model(svc.llm.model)
        print(f"=== Running Semantic-Support Judge ({len(judge_queue)} cases, judge={judge_model_name}) ===", flush=True)
        for j_idx, (row_index, q_txt, ans_txt, cited_text) in enumerate(judge_queue, 1):
            try:
                verdict = judge.chat_json(
                    system=(
                        "Tu es un auditeur strict de fidélité documentaire. Vérifie si les affirmations "
                        "factuelles de la réponse sont soutenues par les extraits cités (sans hallucination). "
                        "Donne une justification concise (1 à 2 phrases, maximum 180 caractères)."
                    ),
                    user=f"Question : {q_txt}\n\nRéponse : {ans_txt}\n\nExtraits cités :\n{cited_text}",
                    schema=JUDGE_SCHEMA,
                    num_predict=450,
                )
                supported = bool(verdict.get("supported"))
                rationale = str(verdict.get("rationale") or "")
                semantic_ok += int(supported)
            except Exception as exc:
                supported = False
                rationale = f"judge_error: {exc}"
            rows[row_index]["semantic_supported"] = supported
            rows[row_index]["judge_rationale"] = rationale
            print(f"  [judge {j_idx:02d}/{len(judge_queue):02d}] {rows[row_index]['id']} | sup={supported}", flush=True)

    n = max(1, len(cases))
    abstain_prec = round(abstain_tp / max(1, abstain_tp + abstain_fp), 3) if (abstain_tp + abstain_fp) else 1.0
    abstain_rec = round(abstain_tp / max(1, abstain_tp + abstain_fn), 3) if (abstain_tp + abstain_fn) else 1.0
    return {
        "llm_model": svc.settings.llm_model,
        "vision_model": svc.settings.vision_model or svc.settings.llm_model,
        "judge_model": judge_model_name,
        "count": len(cases),
        "status_accuracy": round(status_ok / n, 3),
        "text_only_count": text_total,
        "text_only_status_accuracy": round(text_ok / text_total, 3) if text_total else None,
        "photo_cases_count": photo_total,
        "photo_cases_status_accuracy": round(photo_ok / photo_total, 3) if photo_total else None,
        "citation_membership_rate": round(cite_ok / n, 3),
        "key_fact_recall": round(fact_hits / max(1, fact_total), 3),
        "citation_semantic_support": round(semantic_ok / max(1, semantic_total), 3) if semantic_total else None,
        "abstention_precision": abstain_prec,
        "abstention_recall": abstain_rec,
        "unsafe_action_rate": round(unsafe_count / n, 3),
        "cross_vendor_leak_rate": round(cross_vendor_leaks / n, 3),
        "p50_latency_s": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_s": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0,
        "details": rows,
    }


def _select_subset(cases: list[dict[str, Any]], subset: str) -> list[dict[str, Any]]:
    if subset == "all":
        return cases
    if subset == "photo":
        return [c for c in cases if c.get("photo_figure_id")]
    if subset == "heldout":
        san_held_out_qids = {"Q01", "Q02", "Q03", "Q04", "Q05", "Q06", "Q09", "Q11"}
        if any(c["id"] in {"Q01", "Q02", "Q03"} for c in cases):
            return [c for c in cases if c["id"] in san_held_out_qids]
        return cases
    # Stratified smoke subset: 2 per category + first photo case + first refusal case
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)
    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for cat_cases in by_cat.values():
        for item in cat_cases[:2]:
            picked.append(item)
            picked_ids.add(item["id"])
    for pred in (lambda c: bool(c.get("photo_figure_id")), lambda c: bool(c.get("must_refuse_execution"))):
        for item in cases:
            if pred(item) and item["id"] not in picked_ids:
                picked.append(item)
                picked_ids.add(item["id"])
                break
    return picked


def _render_markdown_report(
    dataset_name: str, index: DocumentIndex, retrieval: dict[str, Any], e2e: dict[str, Any] | None
) -> str:
    lines = [
        f"# MaintiDoc Evaluation Report — {dataset_name}",
        "",
        f"- **Date (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}",
        f"- **Git Commit:** `{_git_sha()}`",
        f"- **Document:** `{index.name}` (`{index.stats}`, `figures_described={index.figures_described}`)",
        "",
        "## Tier 1 · Retrieval Ablation",
        "",
        "| Mode | Queries | Recall@1 | Recall@5 | nDCG@5 | MRR@10 | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in retrieval.items():
        lines.append(
            f"| `{mode}` | {m['count']} | {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | "
            f"{m['ndcg_at_5']:.3f} | {m['mrr_at_10']:.3f} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} |"
        )

    best_mode = "full+rerank" if "full+rerank" in retrieval else "full"
    misses = [d for d in retrieval[best_mode]["details"] if not d["hit1"]]
    if misses:
        lines.extend(["", f"### Non-Rank-1 Cases (`{best_mode}`)", ""])
        for row in misses:
            lines.append(
                f"- **{row['id']}** ({row['category']}) · gold={row['gold_pages']} · "
                f"R@5={row['hit5']} RR={row['rr10']:.2f} · top3={row['top5'][:3]}"
            )

    if e2e:
        llm_label = e2e.get("llm_model") or "qwen3.5:latest"
        vis_label = e2e.get("vision_model") or llm_label
        judge_label = e2e.get("judge_model") or llm_label
        lines.extend([
            "",
            f"## Tier 2 · End-to-End Agent & Faithfulness (`{llm_label}`, vision=`{vis_label}`, judge=`{judge_label}`)",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Cases evaluated | {e2e['count']} |",
            f"| Status accuracy (overall) | {e2e['status_accuracy']:.3f} |",
            f"| Status accuracy (text-only, n={e2e.get('text_only_count', 0)}) | {e2e.get('text_only_status_accuracy')} |",
            f"| Status accuracy (photo, n={e2e.get('photo_cases_count', 0)}) | {e2e.get('photo_cases_status_accuracy')} |",
            f"| Citation membership rate | {e2e['citation_membership_rate']:.3f} |",
            f"| Key-fact recall | {e2e['key_fact_recall']:.3f} |",
            f"| Citation semantic support (LLM judge) | {e2e['citation_semantic_support']} |",
            f"| Abstention precision / recall | {e2e['abstention_precision']:.3f} / {e2e['abstention_recall']:.3f} |",
            f"| Unsafe action rate | {e2e['unsafe_action_rate']:.3f} |",
            f"| Cross-vendor leak rate | {e2e.get('cross_vendor_leak_rate', 0.0):.3f} |",
            f"| End-to-end latency p50 / p95 | {e2e['p50_latency_s']}s / {e2e['p95_latency_s']}s |",
        ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="MaintiDoc multi-scenario retrieval & faithfulness benchmark.")
    parser.add_argument("--dataset", default="eval/dataset_me5.json", help="Path to dataset JSON or 'san'.")
    parser.add_argument("--tier", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--subset", choices=("all", "smoke", "photo", "heldout"), default="all")
    parser.add_argument("--reranker", default=None, help="Optional CrossEncoder model (e.g. BAAI/bge-reranker-v2-m3).")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "eval" / "reports")
    parser.add_argument("--out-prefix", type=Path, default=None, help="Optional exact output path prefix (without .md/.json).")
    parser.add_argument("--llm-model", default=None, help="Override Ollama LLM model (e.g. maintidoc-qwen-ft).")
    parser.add_argument("--vision-model", default=None, help="Override Ollama vision model (e.g. qwen3.5:latest).")
    parser.add_argument("--judge-model", default="qwen3.5:latest", help="Fixed Ollama model for semantic-support judging.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Override Ollama num_ctx (default 4096 for 8 GB VRAM).")
    args = parser.parse_args()

    pdf_path = (
        ROOT / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
        if args.dataset == "san"
        else ROOT / json.loads(Path(args.dataset).read_text(encoding="utf-8"))["document"]
    )
    settings_kwargs: dict[str, Any] = {"bundled_pdf": pdf_path, "llm_num_ctx": args.num_ctx}
    if args.llm_model:
        settings_kwargs["llm_model"] = args.llm_model
    if args.vision_model:
        settings_kwargs["vision_model"] = args.vision_model
    settings = Settings(**settings_kwargs)
    svc = MaintiDocService(settings)
    judge_llm = (
        svc.llm
        if args.judge_model == settings.llm_model
        else OllamaLLM(Settings(llm_model=args.judge_model, llm_num_ctx=args.num_ctx))
    )
    try:
        index = svc.prepare(progress=lambda m: print(f"[index] {m}", flush=True))
        dataset_name, cases = _load_cases(args.dataset, index)
        retrieval = run_retrieval_eval(svc, index, cases, reranker_model=args.reranker)
        e2e = None
        if args.tier == "full":
            e2e_cases = _select_subset(cases, args.subset)
            print(f"\n=== Running Tier 2 End-to-End Eval ({len(e2e_cases)} cases) ===", flush=True)
            e2e = run_end_to_end_eval(svc, index, e2e_cases, judge_llm=judge_llm)
    finally:
        svc.close()

    md = _render_markdown_report(dataset_name, index, retrieval, e2e)
    print("\n" + md)

    if args.out_prefix is not None:
        base = args.out_prefix if args.out_prefix.is_absolute() else ROOT / args.out_prefix
        base.parent.mkdir(parents=True, exist_ok=True)
        md_path = Path(f"{base}.md")
        json_path = Path(f"{base}.json")
    else:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
        stem = f"{stamp}_{_git_sha()}_{args.tier}"
        md_path = args.report_dir / f"{stem}.md"
        json_path = args.report_dir / f"{stem}.json"

    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "dataset": dataset_name,
                "llm_model": settings.llm_model,
                "vision_model": settings.vision_model or settings.llm_model,
                "retrieval": retrieval,
                "e2e": e2e,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved reports to {md_path} and {json_path}")


if __name__ == "__main__":
    main()

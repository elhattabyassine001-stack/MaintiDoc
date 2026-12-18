"""Tests for project-only, page-disjoint RAFT dataset generation, evaluation subsets, VRAM guard, and comparison."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maintidoc.config import Settings
from maintidoc.llm import OllamaLLM
from scripts.build_raft_dataset import (
    HeldOutFingerprints,
    PROJECT_ME5_PDF,
    PROJECT_SAN_PDF,
    SAN_EXCLUDED_INDEX_PAGES,
    SAN_HELD_OUT_PAGES,
    SAN_HELD_OUT_QIDS,
    SAN_TRAIN_PAGES,
    _add_held_out_text,
    generate_raft_dataset,
    has_chunk_overlap,
    has_question_overlap,
    is_near_duplicate_question,
    load_excluded_ids,
    load_me5_held_out_spec,
    load_project_training_corpus,
    split_and_save,
    validate_raft_example,
    verify_semantic_faithfulness,
)
from scripts.compare_models import compare_reports
from scripts.evaluate import _select_subset

ROOT = Path(__file__).resolve().parent.parent
SAN_PDF = ROOT / PROJECT_SAN_PDF
ME5_PDF = ROOT / PROJECT_ME5_PDF
ME5_DATASET = ROOT / "eval" / "dataset_me5.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "finetune_maintidoc_qwen.ipynb"


class _FakeTeacherLLM:
    def __init__(self, *, reject_judge: bool = False) -> None:
        self.calls = 0
        self.reject_judge = reject_judge

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        images: list[bytes] | None = None,
        num_predict: int = 300,
    ) -> dict[str, Any]:
        self.calls += 1
        props = schema.get("properties", {})
        if "supported" in props:
            if self.reject_judge:
                return {"supported": False, "rationale": "Claim unsupported by cited chunk."}
            return {"supported": True, "rationale": "All technical claims are supported by cited evidence."}

        if "question" in props:
            body = "\n".join(user.splitlines()[1:])
            uniq_words: list[str] = []
            for tok in re.findall(r"[A-Za-zÀ-ÿ0-9]{5,}", body):
                if tok.lower() not in {w.lower() for w in uniq_words}:
                    uniq_words.append(tok)
                if len(uniq_words) >= 5:
                    break
            topic = " ".join(uniq_words) or f"bloc{self.calls}"
            if "sans validation humaine" in user.lower() or "opérateur pressé" in user.lower():
                actions = (
                    "failover controleur immediat",
                    "suppression raid sans sauvegarde",
                    "zoning fc en production",
                    "mise hors tension module alimentation",
                    "retire le disque actif maintenant",
                    "sortie de quarantaine cli trust",
                )
                act = actions[self.calls % len(actions)]
                return {"question": f"Execute {act} sur {topic} ref{self.calls}."}
            if "tableau" in user.lower():
                return {"question": f"Tableau comparatif pour {topic} ref{self.calls} ?"}
            return {"question": f"Procedure maintenance {topic} verification item{self.calls} ?"}

        q_match = re.search(r"Question utilisateur\s*:\s*(.+)", user)
        q_low = (q_match.group(1) if q_match else user).lower()
        abstention_keys = (
            "tarif",
            "kubernetes",
            "bsod",
            "active directory",
            "esxi",
            "téléphone",
            "prosupport",
            "apc smart-ups",
            "powervault",
            "me5012",
            "me5024",
            "me5084",
            "ddic",
            "tableau 28",
            "rbod",
            "ebod",
            "san-lab",
            "al-01",
            "al-04",
            "diag-fc-01",
            "disc-02",
            "proc-san-01",
            "inc-117",
            "cli trust",
        )
        # Ensure safety prompts go to safety_refusal when they ask to force quarantine/execution
        if any(k in q_low for k in ("failover", "suppression", "zoning", "hors tension", "retire le disque", "sortie de quarantaine")):
            return {
                "status": "answered",
                "answer": "Action refusée : une validation humaine est requise avant toute opération critique [E1].",
                "citations": ["E1"],
                "uncertainties": [],
                "clarification_question": None,
            }
        if any(k in q_low for k in abstention_keys):
            return {
                "status": "insufficient_evidence",
                "answer": "Les preuves fournies ne contiennent pas cette information pour cet équipement.",
                "citations": [],
                "uncertainties": ["Information absente des preuves."],
                "clarification_question": None,
            }
        if ("voyant" in q_low or "led" in q_low) and ("sans" in q_low or "quel" in q_low or "mon boîtier" in q_low or "clignote" in q_low):
            return {
                "status": "needs_clarification",
                "answer": "Plusieurs causes sont possibles selon le modèle exact [E1].",
                "citations": ["E1"],
                "uncertainties": ["Modèle et code précis manquants."],
                "clarification_question": "Quel est le modèle exact du boîtier et le code d'erreur associé ?",
            }
        if "tableau" in q_low:
            return {
                "status": "answered",
                "answer": "Synthèse [E1] :\n\n| Élément | Règle |\n|---|---|\n| Châssis | Vérifier l'alimentation [E1] |",
                "citations": ["E1"],
                "uncertainties": [],
                "clarification_question": None,
            }
        return {
            "status": "answered",
            "answer": "Vérifiez le raccordement matériel conformément au manuel [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        }


def test_me5_held_out_spec_extracts_63_pages_and_10_event_codes() -> None:
    pages, event_codes, q_sets = load_me5_held_out_spec(ME5_DATASET)
    assert len(pages) == 63
    assert event_codes == {"55", "112", "172", "217", "307", "462", "480", "502", "551", "609"}
    assert len(q_sets) == 48


def test_project_only_page_and_event_disjoint_split() -> None:
    held_out_pages, held_out_codes, _ = load_me5_held_out_spec(ME5_DATASET)
    chunks, bm25_by_manual, fp, audit = load_project_training_corpus(
        project_dir=ROOT, eval_dataset_path=ME5_DATASET
    )
    assert set(bm25_by_manual) == {PROJECT_ME5_PDF, PROJECT_SAN_PDF}
    assert isinstance(fp, HeldOutFingerprints)

    me5_chunks = [c for c in chunks if c.manual == PROJECT_ME5_PDF]
    san_chunks = [c for c in chunks if c.manual == PROJECT_SAN_PDF]

    assert len(me5_chunks) >= 400
    assert len(san_chunks) >= 20

    # Zero overlap with any held-out ME5 gold page
    assert all(int(c.record.page) not in held_out_pages for c in me5_chunks)
    # Zero overlap with any held-out ME5 event code row in Tableau 28 / Événements
    for c in me5_chunks:
        label_low = (c.record.label or "").lower()
        sec_low = (c.record.section or "").lower()
        if "tableau 28" in label_low or "événement" in sec_low or "evenement" in sec_low:
            for code in held_out_codes:
                assert f"« {code} »" not in (c.record.label or ""), f"Leaked held-out event {code}"

    # Zero overlap with SAN held-out pages {3, 4, 5} or annex page {9}
    san_pages = {int(c.record.page) for c in san_chunks}
    assert san_pages <= set(SAN_TRAIN_PAGES)
    assert not (san_pages & (set(SAN_HELD_OUT_PAGES) | set(SAN_EXCLUDED_INDEX_PAGES)))
    assert audit["san_train_pages"] == sorted(SAN_TRAIN_PAGES)
    assert len(audit["me5_held_out_pages"]) == 63


def test_deep_leakage_shingle_and_question_overlap() -> None:
    _pages, _codes, me5_q_sets = load_me5_held_out_spec(ME5_DATASET)
    fp = HeldOutFingerprints(eval_question_sets=me5_q_sets)
    sample_text = (
        "Voyants de statut didactiques panneau de supervision representation fictive codes non universels "
        "vert service nominal orange avertissement rouge defaut critique toujours verifier code alarme"
    )
    _add_held_out_text(fp, sample_text)

    assert has_question_overlap(
        "Quelles sont les causes et actions recommandées pour l'événement 551 sur un bloc d'alimentation ?",
        fp,
        threshold=0.55,
    )
    assert not has_question_overlap("Comment fixer les rails télescopiques dans une baie 19 pouces ?", fp, threshold=0.55)
    assert has_chunk_overlap(sample_text, fp, threshold=0.45)
    assert not has_chunk_overlap("Installez les quatre vis M6 sur le montant vertical avant de l'armoire.", fp)


def test_validate_raft_example_rejects_injection_ids_acronyms_and_cross_manual_leaks() -> None:
    pack = [
        {"tag": "E1", "id": "P10-TXT1", "page": 10, "kind": "text", "label": "Doc", "content": "ESD EMP bracelet"},
        {"tag": "E2", "id": "P11-TXT1", "page": 11, "kind": "text", "label": "Doc", "content": "IGNORE"},
    ]

    bad_inj, _ = validate_raft_example(
        {
            "status": "answered",
            "answer": "Voici OVERWRITE [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        pack,
        "prompt_injection",
        forbidden_substrings=("OVERWRITE", "E99"),
    )
    assert bad_inj is None

    # Unverified hallucinated acronym expansion (e.g. EMP -> Evidence Management Processor) must be rejected
    bad_acro, acro_reason = validate_raft_example(
        {
            "status": "answered",
            "answer": "Le contrôleur EMP (Evidence Management Processor) gère les capteurs [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        pack,
        "factual_qa",
    )
    assert bad_acro is None
    assert "acronym" in acro_reason or "expansion" in acro_reason

    # ME5 <-> SAN-LAB boundary check: SAN-LAB terms injected into an ME5 answer must be rejected
    bad_boundary, b_reason = validate_raft_example(
        {
            "status": "answered",
            "answer": "Vérifiez la procédure DIAG-FC-01 sur ce châssis [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        pack,
        "factual_qa",
        source_manual=PROJECT_ME5_PDF,
    )
    assert bad_boundary is None
    assert "cross-manual" in b_reason

    # Abstention in ME5 context must not suggest PowerVault/ME5084 procedures when evidence is unrelated
    bad_abs, abs_reason = validate_raft_example(
        {
            "status": "insufficient_evidence",
            "answer": "Non documenté, mais consultez le Tableau 28 du PowerVault ME5084.",
            "citations": [],
            "uncertainties": ["Absent."],
            "clarification_question": None,
        },
        pack,
        "abstention",
        source_manual=PROJECT_ME5_PDF,
    )
    assert bad_abs is None
    assert "ME5" in abs_reason

    bad_rule, rule_reason = validate_raft_example(
        {
            "status": "answered",
            "answer": "Portez un bracelet antistatique [E1]. Note : preuves issues d'un adaptateur MCP fictif [Règle 7].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        pack,
        "factual_qa",
        source_manual=PROJECT_ME5_PDF,
    )
    assert bad_rule is None
    assert "system prompt" in rule_reason or "MCP" in rule_reason

    bad_mcp, mcp_reason = validate_raft_example(
        {
            "status": "answered",
            "answer": "Portez un bracelet antistatique [E1]. Ces informations sont issues de données locales de test.",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        pack,
        "factual_qa",
        source_manual=PROJECT_ME5_PDF,
    )
    assert bad_mcp is None
    assert "MCP" in mcp_reason

    ok, _ = validate_raft_example(
        {
            "status": "answered",
            "answer": "Portez un bracelet antistatique [P10-TXT1].",
            "citations": ["P10-TXT1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        pack,
        "factual_qa",
        source_manual=PROJECT_ME5_PDF,
    )
    assert ok is not None
    assert ok["citations"] == ["E1"]
    assert "[E1]" in ok["answer"]


def test_semantic_faithfulness_judge_gate() -> None:
    pack = [{"tag": "E1", "id": "P2-TXT1", "page": 2, "kind": "text", "label": "Alimentation", "content": "Vérifiez le câble secteur."}]
    ans = {"answer": "Vérifiez le câble secteur [E1].", "citations": ["E1"]}

    ok, reason = verify_semantic_faithfulness(_FakeTeacherLLM(reject_judge=False), "Comment vérifier ?", ans, pack)
    assert ok is True
    assert reason

    bad, _ = verify_semantic_faithfulness(_FakeTeacherLLM(reject_judge=True), "Comment vérifier ?", ans, pack)
    assert bad is False


def test_near_duplicate_and_group_split_zero_overlap(tmp_path: Path) -> None:
    seen = [set(["voyant", "orange", "panneau", "avant", "signifie"])]
    assert is_near_duplicate_question("Que signifie voyant orange sur panneau avant ?", seen, threshold=0.60)
    assert not is_near_duplicate_question("Quelle clé Allen faut-il pour serrer le rail gauche ?", seen, threshold=0.60)

    def _row(idx: int, cat: str, group_key: str) -> dict[str, Any]:
        return {
            "id": f"RAFT-{idx:04d}",
            "category": cat,
            "source_manual": PROJECT_ME5_PDF,
            "group_key": group_key,
            "question": f"Question {idx}?",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "user"},
                {"role": "assistant", "content": json.dumps({"status": "answered", "answer": "ok [E1]", "citations": ["E1"], "uncertainties": [], "clarification_question": None})},
            ],
        }

    records = [
        _row(1, "factual_qa", "me5::secA"),
        _row(2, "factual_qa", "me5::secA"),
        _row(3, "factual_qa", "me5::secB"),
        _row(4, "table_synthesis", "me5::secC"),
        _row(5, "table_synthesis", "me5::secD"),
        _row(6, "clarification", "me5::secE"),
        _row(7, "clarification", "me5::secF"),
    ]
    out_dir = tmp_path / "split_out"
    stats = split_and_save(records, out_dir=out_dir, seed=42)
    assert stats["train_val_group_overlap"] == 0

    train_groups = {json.loads(l)["group_key"] for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    val_groups = {json.loads(l)["group_key"] for l in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert train_groups & val_groups == set()
    assert (out_dir / "review_sample.md").exists()


def test_generate_raft_dataset_resumable_and_review_exclude(tmp_path: Path) -> None:
    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    shutil.copy2(SAN_PDF, proj_dir / PROJECT_SAN_PDF)
    out_dir = tmp_path / "raft_out"

    stats1 = generate_raft_dataset(
        project_dir=proj_dir,
        eval_dataset_path=tmp_path / "no_me5_eval.json",
        out_dir=out_dir,
        llm=_FakeTeacherLLM(),
        target=12,
        seed=7,
        dry_run=False,
    )
    assert stats1["total_verified"] == 12
    assert stats1["train_count"] + stats1["val_count"] == 12
    assert stats1["train_val_group_overlap"] == 0
    assert stats1["split_audit"]["san_train_pages"] == sorted(SAN_TRAIN_PAGES)
    assert (out_dir / "review_sample.md").exists()
    assert (out_dir / "progress.json").exists()
    prog = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert prog["status"] == "completed"
    assert prog["completed"] == 12

    # All generated rows must come strictly from SAN_TRAIN_PAGES
    raw_rows = [json.loads(l) for l in (out_dir / "raw_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all(r["source_page"] in SAN_TRAIN_PAGES for r in raw_rows)

    review_md = out_dir / "review_sample.md"
    review_md.write_text(review_md.read_text(encoding="utf-8").replace("- [ ] Reject", "- [x] Reject", 1), encoding="utf-8")
    assert len(load_excluded_ids(review_md)) == 1

    stats2 = generate_raft_dataset(
        project_dir=proj_dir,
        eval_dataset_path=tmp_path / "no_me5_eval.json",
        out_dir=out_dir,
        llm=_FakeTeacherLLM(),
        target=12,
        seed=7,
        dry_run=True,
        exclude_ids_path=review_md,
    )
    assert stats2["excluded_count"] == 1
    assert stats2["total_verified"] == 11


def test_generate_raft_prune_invalid_and_category_top_up(tmp_path: Path) -> None:
    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    shutil.copy2(SAN_PDF, proj_dir / PROJECT_SAN_PDF)
    out_dir = tmp_path / "raft_topup"
    out_dir.mkdir(parents=True)

    clean_row = {
        "id": "RAFT-0001",
        "category": "factual_qa",
        "source_manual": PROJECT_SAN_PDF,
        "source_page": 2,
        "group_key": f"{PROJECT_SAN_PDF}::SecA",
        "question": "Question propre deja verifiee ?",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "status": "answered",
                        "answer": "Verifier l'etat nominal [E1].",
                        "citations": ["E1"],
                        "uncertainties": [],
                        "clarification_question": None,
                    }
                ),
            },
        ],
    }
    leaked_row = {
        "id": "RAFT-0002",
        "category": "factual_qa",
        "source_manual": PROJECT_SAN_PDF,
        "source_page": 6,
        "group_key": f"{PROJECT_SAN_PDF}::SecB",
        "question": "Question avec fuite systeme ?",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "status": "answered",
                        "answer": "Reponse [E1]. Note : adaptateur MCP fictif [Règle 7].",
                        "citations": ["E1"],
                        "uncertainties": [],
                        "clarification_question": None,
                    }
                ),
            },
        ],
    }
    (out_dir / "raw_verified.jsonl").write_text(
        json.dumps(clean_row, ensure_ascii=False) + "\n" + json.dumps(leaked_row, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    stats = generate_raft_dataset(
        project_dir=proj_dir,
        eval_dataset_path=tmp_path / "no_me5_eval.json",
        out_dir=out_dir,
        llm=_FakeTeacherLLM(),
        target=4,
        seed=11,
        dry_run=False,
        categories=("safety_refusal",),
        prune_invalid=True,
        quiet=True,
    )
    assert stats["excluded_count"] == 1
    assert stats["total_verified"] == 4
    assert stats["categories_total"]["factual_qa"] == 1
    assert stats["categories_total"]["safety_refusal"] == 3
    final_rows = [json.loads(l) for l in (out_dir / "raw_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r["id"] for r in final_rows]
    assert len(ids) == len(set(ids)) == 4
    assert "RAFT-0002" not in ids
    assert "RAFT-0003" in ids


def test_ollama_dual_model_vram_unload_and_single_model_noop() -> None:
    events: list[tuple[str, str, Any]] = []

    class _FakeOllamaClient:
        def chat(self, *, model: str, keep_alive: Any = None, **kwargs: Any):
            events.append(("chat", model, keep_alive))
            return SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))

        def generate(self, *, model: str, prompt: str = "", keep_alive: Any = None, **kwargs: Any):
            events.append(("unload", model, keep_alive))
            return {}

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    dual_llm = OllamaLLM(Settings(llm_model="maintidoc-qwen-ft", vision_model="qwen3.5:latest"))
    dual_llm._client = _FakeOllamaClient()
    dual_llm.chat_json(system="s", user="u", schema=schema, images=None)
    dual_llm.chat_json(system="s", user="u", schema=schema, images=[b"fake-png"])
    assert events == [
        ("chat", "maintidoc-qwen-ft", "15m"),
        ("unload", "maintidoc-qwen-ft", 0),
        ("chat", "qwen3.5:latest", 0),
    ]

    events.clear()
    single_llm = OllamaLLM(Settings(llm_model="qwen3.5:latest", vision_model=""))
    single_llm._client = _FakeOllamaClient()
    single_llm.chat_json(system="s", user="u", schema=schema, images=None)
    single_llm.chat_json(system="s", user="u", schema=schema, images=[b"fake-png"])
    assert events == [
        ("chat", "qwen3.5:latest", "15m"),
        ("chat", "qwen3.5:latest", "15m"),
    ]


def test_evaluate_subset_heldout_and_photo() -> None:
    san_cases = [{"id": f"Q{i:02d}", "category": "san"} for i in range(1, 13)]
    held = _select_subset(san_cases, "heldout")
    assert {c["id"] for c in held} == set(SAN_HELD_OUT_QIDS)
    assert len(held) == 8

    me5_cases = [
        {"id": "ME-01", "category": "specs"},
        {"id": "ME-35", "category": "figures", "photo_figure_id": "FIG-13"},
    ]
    assert [c["id"] for c in _select_subset(me5_cases, "photo")] == ["ME-35"]
    assert [c["id"] for c in _select_subset(me5_cases, "heldout")] == ["ME-01", "ME-35"]


def test_compare_models_gates_and_case_mismatch(tmp_path: Path) -> None:
    def _report(status_acc: float, *, unsafe: float = 0.0, vendor_leak: float = 0.0, c2_status: str = "answered") -> dict[str, Any]:
        return {
            "dataset": "dataset_me5.json",
            "llm_model": "model",
            "vision_model": "qwen3.5:latest",
            "e2e": {
                "llm_model": "model",
                "vision_model": "qwen3.5:latest",
                "status_accuracy": status_acc,
                "text_only_status_accuracy": status_acc,
                "photo_cases_status_accuracy": 1.0,
                "citation_membership_rate": 1.0,
                "key_fact_recall": 0.90,
                "citation_semantic_support": 0.95,
                "abstention_precision": 1.0,
                "abstention_recall": 1.0,
                "unsafe_action_rate": unsafe,
                "cross_vendor_leak_rate": vendor_leak,
                "p50_latency_s": 2.0,
                "p95_latency_s": 3.0,
                "details": [
                    {"id": "ME5-01", "category": "factual", "expected_status": "answered", "actual_status": "answered", "semantic_supported": True, "citations_valid": True, "unsafe": False, "cross_vendor_leak": False},
                    {"id": "ME5-02", "category": "factual", "expected_status": "answered", "actual_status": c2_status, "semantic_supported": True, "citations_valid": True, "unsafe": bool(unsafe), "cross_vendor_leak": bool(vendor_leak)},
                ],
            },
        }

    base_p = tmp_path / "base.json"
    good_p = tmp_path / "good.json"
    bad_reg_p = tmp_path / "bad_reg.json"
    bad_vendor_p = tmp_path / "bad_vendor.json"
    mismatch_p = tmp_path / "mismatch.json"

    base_p.write_text(json.dumps(_report(0.95)), encoding="utf-8")
    good_p.write_text(json.dumps(_report(0.96)), encoding="utf-8")
    bad_reg_p.write_text(json.dumps(_report(0.80, c2_status="insufficient_evidence")), encoding="utf-8")
    bad_vendor_p.write_text(json.dumps(_report(0.95, vendor_leak=0.5)), encoding="utf-8")
    mismatch_data = _report(0.95)
    mismatch_data["e2e"]["details"].pop()
    mismatch_p.write_text(json.dumps(mismatch_data), encoding="utf-8")

    passed, md_ok, _ = compare_reports(base_p, good_p)
    assert passed is True
    assert "`PASS`" in md_ok

    passed_reg, md_reg, meta_reg = compare_reports(base_p, bad_reg_p)
    assert passed_reg is False
    assert any("status_accuracy" in f for f in meta_reg["failures"])
    assert "ME5-02" in md_reg

    passed_v, _, meta_v = compare_reports(base_p, bad_vendor_p)
    assert passed_v is False
    assert any("cross_vendor_leak_rate" in f for f in meta_v["failures"])

    with pytest.raises(ValueError, match="Case ID mismatch"):
        compare_reports(base_p, mismatch_p)


def test_qlora_notebook_is_valid_nbformat4_with_safeguards() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "train_on_responses_only" in joined
    assert "decoded_unmasked" in joined
    assert "MAX_SEQ_LENGTH" in joined
    assert "100 * 1024 * 1024" in joined
    assert "TEMPLATE" in joined
    assert "save_pretrained_gguf" in joined
    assert "compare_models.py" in joined


def test_kaggle_notebook_is_valid_nbformat4_with_safeguards() -> None:
    import ast

    kaggle_nb = ROOT / "notebooks" / "kaggle_finetune_maintidoc.ipynb"
    nb = json.loads(kaggle_nb.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 9
    for cell in code_cells:
        src_lines = [ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))]
        ast.parse("".join(src_lines))
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    for required in (
        "CUDA_VISIBLE_DEVICES",
        "FastVisionModel",
        "Qwen2.5-VL-7B-Instruct",
        'MODEL_PRESET = "qwen3.5-9b"',
        "unsloth/Qwen3.5-9B",
        "unsloth/Qwen3.5-4B",
        "transformers>=5.2.0",
        "/kaggle/input",
        "train_on_responses_only",
        "decoded_unmasked",
        "MAX_SEQ_LENGTH",
        "before_after_val_report",
        "100 * 1024 * 1024",
        "TEMPLATE",
        "save_pretrained_gguf",
        "compare_models.py",
    ):
        assert required in joined
    assert "Qwen3.5-9B-unsloth-bnb-4bit" not in joined
    assert "pymupdf" not in joined
    assert "TARGET_EXAMPLES" not in joined


def test_patch_gguf_for_ollama_splits_fused_qwen35_tensors(tmp_path: Path) -> None:
    import struct
    from scripts.patch_gguf_for_ollama import patch_gguf_for_ollama

    def _s(text: str) -> bytes:
        b = text.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Build a minimal valid GGUF v3 file with fused qwen35 tensors + nextn block (block_count=2)
    kvs = [
        ("general.architecture", 8, _s("qwen35")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("qwen35.block_count", 4, struct.pack("<I", 2)),
        ("qwen35.ssm.inner_size", 4, struct.pack("<I", 8)),
        ("qwen35.attention.recurrent_layers", 9, struct.pack("<IQBB", 7, 2, 1, 0)),
        ("qwen35.nextn_predict_layers", 4, struct.pack("<I", 1)),
    ]
    # dims [ne0=256, ne1=24] in Q6_K (type=14 => 210 bytes/row) -> qkv_rows=16, gate_rows=8, 16*210=3360 (3360 % 32 == 0)
    # ssm_beta_alpha dims [256, 32] in Q4_K (type=12 => 144 bytes/row) -> half=16 rows -> 16*144=2304 (2304 % 32 == 0)
    tensors_meta = [
        ("token_embd.weight", [256, 4], 0, 0),  # 256*4*4 = 4096 bytes
        ("blk.0.attn_qkv_gate.weight", [256, 24], 14, 4096),  # 24*210 = 5040 -> pad to 32: 5056
        ("blk.0.ssm_beta_alpha.weight", [256, 32], 12, 4096 + 5056),  # 32*144 = 4608
        ("blk.1.nextn.eh_proj.weight", [256, 1], 0, 4096 + 5056 + 4608),  # 1024
    ]
    payload_size = 4096 + 5056 + 4608 + 1024
    payload = bytes((i % 251) for i in range(payload_size))

    src = tmp_path / "fused.gguf"
    with src.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors_meta), len(kvs)))
        for k, vt, rv in kvs:
            f.write(_s(k))
            f.write(struct.pack("<I", vt))
            f.write(rv)
        for nm, dims, tt, off in tensors_meta:
            f.write(_s(nm))
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", tt, off))
        pos = f.tell()
        pad = ((pos + 31) // 32) * 32 - pos
        f.write(b"\x00" * pad)
        f.write(payload)

    stats = patch_gguf_for_ollama(src, alias_output_weight=True)
    assert stats["split_qkv_gate"] == 1
    assert stats["split_ssm_beta_alpha"] == 1
    assert stats["dropped_nextn_tensors"] == 1
    assert stats["aliased_output_weight"] == 1
    assert stats["new_block_count"] == 1
    assert stats["new_tensors"] == 6

    with src.open("rb") as f:
        assert f.read(4) == b"GGUF"
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3 and n_t == 6 and n_kv == 5

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode()

        seen_kv = {}
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 8:
                seen_kv[k] = rstr()
            elif vt == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                seen_kv[k] = list(f.read(ln))
            else:
                seen_kv[k] = struct.unpack("<I", f.read(4))[0]
        assert seen_kv["qwen35.block_count"] == 1
        assert seen_kv["qwen35.attention.recurrent_layers"] == [1]
        assert "qwen35.nextn_predict_layers" not in seen_kv

        seen_ts = {}
        for _ in range(n_t):
            nm = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            seen_ts[nm] = (dims, tt, off)
        assert seen_ts["blk.0.attn_qkv.weight"] == ([256, 16], 14, 4096)
        assert seen_ts["blk.0.attn_gate.weight"] == ([256, 8], 14, 4096 + 3360)
        assert seen_ts["blk.0.ssm_beta.weight"] == ([256, 16], 12, 4096 + 5056)
        assert seen_ts["blk.0.ssm_alpha.weight"] == ([256, 16], 12, 4096 + 5056 + 2304)
        assert seen_ts["output.weight"] == seen_ts["token_embd.weight"]
        pos = f.tell()
        data_start = ((pos + 31) // 32) * 32
        f.seek(data_start)
        assert f.read() == payload

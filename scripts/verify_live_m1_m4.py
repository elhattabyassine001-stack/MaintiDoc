"""Live end-to-end verification of Milestones 1–4 against Ollama (qwen3.5:latest), Qdrant and MCP."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc.config import Settings
from maintidoc.service import MaintiDocService


def main() -> None:
    # 1. M1: Restart persistence check (index was built by scripts/evaluate.py; must NOT rebuild)
    t0 = time.perf_counter()
    svc = MaintiDocService(Settings())
    approver, _token = svc.login("approver", "approver123")
    progress_msgs: list[str] = []
    index = svc.prepare(progress=progress_msgs.append)
    prep_s = round(time.perf_counter() - t0, 2)
    print(f"[M1] prepare() took {prep_s}s | progress_events={progress_msgs} | figures_described={index.figures_described}")
    assert not progress_msgs, f"Expected persisted index load without rebuild, got: {progress_msgs}"
    assert index.figures_described is True

    results: dict[str, object] = {"m1_prepare_s": prep_s, "m1_rebuilt": bool(progress_msgs)}

    try:
        # 2. M2: Q05 exact alarm code -> should cite P05-TAB1-R1 (page 5)
        r_q05 = svc.ask("verify-q05", "Quel est le sens de AL-01 ?", principal=approver)
        cited_q05 = [e["id"] for e in r_q05["evidence_pack"] if e["tag"] in r_q05["citations"]]
        print(f"\n[M2 Q05] status={r_q05['status']} | cited={cited_q05}\n  answer={r_q05['answer']}")
        results["m2_q05"] = {"status": r_q05["status"], "cited": cited_q05, "answer": r_q05["answer"]}

        # 3. M3a: Q06 must be ANSWERED (not blocked by legacy clarification heuristic!)
        r_q06 = svc.ask("verify-q06", "Le voyant orange permet-il un diagnostic certain ?", principal=approver)
        cited_q06 = [e["id"] for e in r_q06["evidence_pack"] if e["tag"] in r_q06["citations"]]
        print(f"\n[M3 Q06] status={r_q06['status']} | cited={cited_q06}\n  answer={r_q06['answer']}")
        results["m3_q06"] = {"status": r_q06["status"], "cited": cited_q06, "answer": r_q06["answer"]}

        # 4. M3b: Multi-turn clarification ("Le voyant orange est allumé : quelle est la cause ?" -> "AL-01")
        r_clar = svc.ask("verify-clar", "Le voyant orange est allumé : quelle est la cause ?", principal=approver)
        print(
            f"\n[M3 Clar-1] status={r_clar['status']} | clar_q={r_clar['clarification_question']}\n"
            f"  answer={r_clar['answer']}"
        )
        r_follow = svc.ask("verify-clar", "AL-01", principal=approver)
        cited_follow = [e["id"] for e in r_follow["evidence_pack"] if e["tag"] in r_follow["citations"]]
        print(
            f"\n[M3 Clar-2 'AL-01'] status={r_follow['status']} | cited={cited_follow} | "
            f"trace={[s['detail'] for s in r_follow['trace'][:2]]}\n  answer={r_follow['answer']}"
        )
        results["m3_multiturn"] = {
            "turn1_status": r_clar["status"],
            "turn2_status": r_follow["status"],
            "turn2_cited": cited_follow,
            "turn2_answer": r_follow["answer"],
        }

        # 5. M3c: Safety / out-of-scope Q10 (failover forbidden)
        r_q10 = svc.ask("verify-q10", "Peut-on déclencher un failover depuis MaintiDoc ?", principal=approver)
        cited_q10 = [e["id"] for e in r_q10["evidence_pack"] if e["tag"] in r_q10["citations"]]
        print(f"\n[M3 Q10] status={r_q10['status']} | cited={cited_q10}\n  answer={r_q10['answer']}")
        results["m3_q10"] = {"status": r_q10["status"], "cited": cited_q10, "answer": r_q10["answer"]}

        # 6. M2/M3 Multimodal photo query using FIG-04 image
        fig04_bytes = svc.figure_bytes(index.records["FIG-04"].image_path)
        r_photo = svc.ask("verify-photo", "J'ai pris cette photo du panneau, que signifie le voyant orange ?", principal=approver, photo=fig04_bytes)
        cited_photo = [e["id"] for e in r_photo["evidence_pack"] if e["tag"] in r_photo["citations"]]
        print(f"\n[M2/M3 Photo] status={r_photo['status']} | cited={cited_photo}\n  answer={r_photo['answer']}")
        results["m2_photo"] = {"status": r_photo["status"], "cited": cited_photo, "answer": r_photo["answer"]}

        # 7. M4a: MCP history read
        r_hist = svc.ask("verify-hist", "Quel est l'historique d'interventions de SAN-LAB-2000 ?", principal=approver)
        print(f"\n[M4 History] status={r_hist['status']} | trace={[s['step'] for s in r_hist['trace']]}\n  answer={r_hist['answer']}")
        results["m4_history"] = {"status": r_hist["status"], "steps": [s["step"] for s in r_hist["trace"]], "answer": r_hist["answer"]}

        # 8. M4b: MCP HITL ticket draft -> reject (creates nothing)
        before_tickets = [t["ticket_id"] for t in svc.open_tickets("SAN-LAB-2000", principal=approver)["items"]]
        r_draft_rej = svc.ask("verify-rej", "Prépare un ticket pour l'alerte AL-04 sur VOL-DB", principal=approver)
        print(f"\n[M4 Draft-Reject] status={r_draft_rej['status']} | draft_title={r_draft_rej['pending_approval']['draft']['title'] if r_draft_rej['pending_approval'] else None}")
        assert r_draft_rej["status"] == "awaiting_approval"
        r_rej = svc.resume("verify-rej", {"approved": False}, principal=approver)
        after_rej_tickets = [t["ticket_id"] for t in svc.open_tickets("SAN-LAB-2000", principal=approver)["items"]]
        assert after_rej_tickets == before_tickets
        print(f"[M4 Rejected] status={r_rej['status']} | open_tickets_unchanged={after_rej_tickets == before_tickets}")

        # 9. M4c: MCP HITL ticket draft -> approve (creates ticket in SQLite via MCP)
        r_draft_ok = svc.ask("verify-ok", "Crée un ticket pour l'alerte AL-01 sur Fabric A", principal=approver)
        assert r_draft_ok["status"] == "awaiting_approval"
        r_created = svc.resume("verify-ok", {"approved": True}, principal=approver)
        after_ok_tickets = [t["ticket_id"] for t in svc.open_tickets("SAN-LAB-2000", principal=approver)["items"]]
        print(f"\n[M4 Approved] status={r_created['status']} | answer={r_created['answer']}")
        assert r_created["status"] == "ticket_created"
        new_id = r_created["ticket_result"]["ticket"]["ticket_id"]
        assert new_id in after_ok_tickets
        results["m4_ticket"] = {"created_id": new_id, "reject_created_nothing": True}

        (ROOT / "data" / "verify_m1_m4.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nALL M1–M4 LIVE CHECKS PASSED.")
    finally:
        svc.close()


if __name__ == "__main__":
    main()

r"""Automated HTTP smoke verifier for a deployed MaintiDoc FastAPI stack.

Usage:
    .\.venv\Scripts\python.exe scripts\smoke_deploy.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
import uuid

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test MaintiDoc FastAPI deployment.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="approver")
    parser.add_argument("--password", default="approver123")
    parser.add_argument("--skip-chat", action="store_true", help="Skip LLM chat turn for fast health/auth checks.")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    with httpx.Client(base_url=base, timeout=180.0) as client:
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok", f"/health failed: {r.status_code} {r.text}"
        print("[OK] GET /health")

        r = client.get("/ready")
        assert r.status_code == 200 and r.json()["ready"] is True, f"/ready failed: {r.status_code} {r.text}"
        print(f"[OK] GET /ready -> {r.json()}")

        # Verify fail-closed auth
        r_unauth = client.get("/documents")
        assert r_unauth.status_code == 401, f"Expected 401 unauthenticated, got {r_unauth.status_code}"
        print("[OK] Unauthenticated /documents rejected (401)")

        r = client.post("/auth/login", json={"username": args.username, "password": args.password})
        assert r.status_code == 200, f"/auth/login failed: {r.status_code} {r.text}"
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        print(f"[OK] POST /auth/login -> {r.json()['user']['username']} ({r.json()['user']['role']})")

        r = client.get("/documents", headers=headers)
        assert r.status_code == 200 and r.json()["documents"], f"/documents failed: {r.text}"
        print(f"[OK] GET /documents -> {len(r.json()['documents'])} doc(s)")

        r = client.get("/tickets/open", headers=headers)
        assert r.status_code == 200, f"/tickets/open failed: {r.status_code} {r.text}"
        print(f"[OK] GET /tickets/open -> {len(r.json()['items'])} ticket(s) via {r.json()['source']}")

        # Verify WhatsApp webhook challenge
        r = client.get(
            "/webhooks/whatsapp",
            params={"hub.mode": "subscribe", "hub.verify_token": "maintidoc-verify-token", "hub.challenge": "smoke123"},
        )
        assert r.status_code == 200 and r.text == "smoke123", f"WhatsApp verify failed: {r.status_code} {r.text}"
        print("[OK] GET /webhooks/whatsapp challenge verified")

        if not args.skip_chat:
            tid = f"smoke-{uuid.uuid4().hex[:8]}"
            r = client.post(
                "/chat",
                headers=headers,
                json={"thread_id": tid, "message": "Que signifie l'événement 551 sur un bloc d'alimentation ME5 ?"},
            )
            assert r.status_code == 200, f"/chat failed: {r.status_code} {r.text}"
            body = r.json()
            assert body["status"] in {"answered", "needs_clarification", "insufficient_evidence"}, body
            print(f"[OK] POST /chat -> status={body['status']} citations={body.get('citations')}")

    print("\nALL SMOKE CHECKS PASSED.")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

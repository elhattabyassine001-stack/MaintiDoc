r"""Seed a local GLPI 10 instance with Dell PowerVault ME5 demo assets and tickets.

Prerequisites:
    1. Start GLPI: `docker compose --profile glpi up -d`
    2. In GLPI web UI (http://127.0.0.1:8080): Setup -> General -> API:
       - Enable REST API & Login with external token
       - Add an API client to get `GLPI_APP_TOKEN`
       - Under user profile -> Remote access keys -> generate `GLPI_USER_TOKEN`
    3. Run:
       GLPI_URL=http://127.0.0.1:8080/apirest.php GLPI_APP_TOKEN=... GLPI_USER_TOKEN=... \
           .\.venv\Scripts\python.exe scripts\setup_glpi_demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc.glpi_adapter import GlpiMaintenanceAdapter

DEMO_ASSETS = [
    ("ME5024-01", "Dell PowerVault ME5024 2U24 Controller Enclosure — Production SAN"),
    ("ME5084-01", "Dell PowerVault ME5084 5U84 High-Density Storage Enclosure"),
    ("ME5012-01", "Dell PowerVault ME5012 2U12 Entry SAN Enclosure"),
    ("SAN-LAB-2000", "Baie SAN pédagogique (manuel de formation)"),
]

DEMO_TICKETS = [
    (
        "ME5024-01",
        "[ME5024-01] Événement 55 SMART sur disque SFF logement 7",
        "Alerte SMART remontée par le disque logement 7 (Tableau 28, événement 55). Vérifier état FTOL avant remplacement CRU.",
    ),
    (
        "ME5084-01",
        "[ME5084-01] Événement 609 — Vérification verrouillage tiroir 0",
        "Contrôle suite à ouverture prolongée du tiroir 0 (> 2 min). Températures internes nominales.",
    ),
]


def main() -> None:
    url = os.getenv("GLPI_URL", "http://127.0.0.1:8080/apirest.php")
    app_token = os.getenv("GLPI_APP_TOKEN", "")
    user_token = os.getenv("GLPI_USER_TOKEN", "")
    if not app_token or not user_token:
        raise SystemExit("Please set GLPI_APP_TOKEN and GLPI_USER_TOKEN before running setup_glpi_demo.py.")

    adapter = GlpiMaintenanceAdapter(
        base_url=url,
        app_token=app_token,
        user_token=user_token,
        state_db=ROOT / "data" / "maintenance.sqlite3",
    )
    try:
        for name, comment in DEMO_ASSETS:
            existing = adapter._resolve_asset(name)
            if existing:
                print(f"[skip] Asset {name} already exists ({existing[0]} #{existing[1]})")
                continue
            resp = adapter._request(
                "POST",
                "/NetworkEquipment",
                json_body={"input": {"name": name, "comment": comment}},
            )
            print(f"[created] NetworkEquipment {name} -> id={resp.get('id')}")

        existing_open = {t["title"] for t in adapter.get_open_tickets().get("items") or []}
        for eq_id, title, desc in DEMO_TICKETS:
            if title in existing_open:
                print(f"[skip] Ticket already open: {title}")
                continue
            token = adapter.approve_draft(
                equipment_id=eq_id,
                title=title,
                description=desc,
                idempotency_key=f"seed-glpi-{eq_id.lower()}",
                approved_by="setup_glpi_demo (admin)",
            )
            created = adapter.create_ticket(
                equipment_id=eq_id,
                title=title,
                description=desc,
                idempotency_key=f"seed-glpi-{eq_id.lower()}",
                approval_token=token,
            )
            print(f"[created] Ticket {created['ticket']['ticket_id']} for {eq_id}")
    finally:
        adapter.close()


if __name__ == "__main__":
    main()

"""MCP server for the explicit, fictional local maintenance test adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from .maintenance import LocalMaintenanceAdapter, MaintenanceAdapter


SourceLiteral = Literal["local_test_adapter", "glpi"]


class HistoryEvent(BaseModel):
    occurred_at: str
    event: str
    source: SourceLiteral


class EquipmentHistoryOutput(BaseModel):
    source: SourceLiteral
    real_system_connected: bool
    equipment_id: str
    items: list[HistoryEvent]


class OpenTicket(BaseModel):
    ticket_id: str
    equipment_id: str
    title: str
    status: Literal["open"]
    created_at: str
    source: SourceLiteral


class OpenTicketsOutput(BaseModel):
    source: SourceLiteral
    real_system_connected: bool
    items: list[OpenTicket]


class CreatedTicket(BaseModel):
    ticket_id: str
    equipment_id: str
    title: str
    status: Literal["open"]
    created_at: str


class CreateTicketOutput(BaseModel):
    source: SourceLiteral
    real_system_connected: bool
    created: bool
    ticket: CreatedTicket


def default_database_path() -> Path:
    configured = os.getenv("MAINTIDOC_LOCAL_DB", "").strip()
    return Path(configured) if configured else Path(__file__).resolve().parent.parent / "data" / "maintenance.sqlite3"


def create_mcp_server(adapter: MaintenanceAdapter) -> MCPServer:
    is_real = bool(getattr(adapter, "real_system_connected", False))
    server_name = "MaintiDoc GLPI Maintenance Adapter" if is_real else "MaintiDoc Local Maintenance Test Adapter"
    instructions = (
        "Connected to GLPI 10 REST API. Ticket creation requires an approval token issued by a "
        "human-controlled UI; there is intentionally no approval-issuing MCP tool."
        if is_real
        else (
            "Fictional SQLite-backed test data only. No real maintenance API is connected. "
            "Ticket creation requires an approval token issued by a human-controlled UI; "
            "there is intentionally no approval-issuing MCP tool."
        )
    )
    server = MCPServer(server_name, instructions=instructions)

    @server.tool()
    def get_equipment_history(
        equipment_id: Annotated[str, Field(min_length=1, max_length=64)],
    ) -> EquipmentHistoryOutput:
        """Read synthetic equipment history from the local test adapter."""
        return EquipmentHistoryOutput.model_validate(adapter.get_equipment_history(equipment_id))

    @server.tool()
    def get_open_tickets(
        equipment_id: Annotated[str, Field(max_length=64)] = "",
    ) -> OpenTicketsOutput:
        """Read synthetic open tickets; empty equipment_id lists all local open tickets."""
        return OpenTicketsOutput.model_validate(adapter.get_open_tickets(equipment_id))

    @server.tool()
    def create_ticket(
        equipment_id: Annotated[str, Field(min_length=1, max_length=64)],
        title: Annotated[str, Field(min_length=1, max_length=120)],
        description: Annotated[str, Field(min_length=1, max_length=4000)],
        idempotency_key: Annotated[str, Field(min_length=1, max_length=128)],
        approval_token: Annotated[str, Field(min_length=1, max_length=256)],
    ) -> CreateTicketOutput:
        """Create a local test ticket only after matching human approval."""
        return CreateTicketOutput.model_validate(adapter.create_ticket(
            equipment_id=equipment_id,
            title=title,
            description=description,
            idempotency_key=idempotency_key,
            approval_token=approval_token,
        ))

    return server


def create_default_adapter() -> MaintenanceAdapter:
    from .config import Settings
    from .glpi_adapter import build_maintenance_adapter

    return build_maintenance_adapter(Settings())


def main() -> None:
    """Run the MCP server over stdio for external MCP clients."""
    create_mcp_server(create_default_adapter()).run()


if __name__ == "__main__":
    main()

"""CLI for managing local MaintiDoc user accounts (Argon2id + RBAC)."""

from __future__ import annotations

import argparse

from .config import Settings
from .security import ROLES, AuthStore, load_or_create_jwt_secret


def _store() -> AuthStore:
    settings = Settings()
    secret = load_or_create_jwt_secret(settings.jwt_secret, settings.jwt_secret_file)
    return AuthStore(settings.auth_db, jwt_secret=secret, jwt_ttl_seconds=settings.jwt_ttl_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage local MaintiDoc users and RBAC groups.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("seed-demo", help="Create the 4 local demo accounts if absent.")
    sub.add_parser("list-users", help="List registered local users.")

    create = sub.add_parser("create-user", help="Create a new local user.")
    create.add_argument("--username", required=True)
    create.add_argument("--password", required=True)
    create.add_argument("--role", choices=ROLES, required=True)
    create.add_argument("--groups", default="public", help="Comma-separated access groups (e.g. public,san-ops).")

    toggle = sub.add_parser("set-active", help="Enable or disable a user account.")
    toggle.add_argument("--username", required=True)
    toggle.add_argument("--active", choices=("true", "false"), required=True)

    args = parser.parse_args()
    store = _store()

    if args.command == "seed-demo":
        created = store.seed_demo_users()
        print("Created demo users:", ", ".join(created) if created else "(all already exist)")
    elif args.command == "list-users":
        for u in store.list_users():
            print(f"{u['username']:15s} | role={u['role']:10s} | active={u['active']} | groups={','.join(u['groups'])}")
    elif args.command == "create-user":
        groups = [g.strip() for g in args.groups.split(",") if g.strip()]
        p = store.create_user(username=args.username, password=args.password, role=args.role, groups=groups)
        print(f"Created user '{p.username}' ({p.user_id}) role={p.role} groups={list(p.groups)}")
    elif args.command == "set-active":
        store.set_active(args.username, args.active == "true")
        print(f"Updated '{args.username}' active={args.active}")


if __name__ == "__main__":
    main()

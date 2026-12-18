"""Local document catalog for uploaded and bundled source PDFs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from .security import normalize_groups
from .storage import QdrantEvidenceStore, file_sha256


class DocumentLibrary:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "documents.json"

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read document catalog {self.manifest_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Document catalog must contain a JSON object.")
        return data

    def _write(self, records: dict[str, dict[str, Any]]) -> None:
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.manifest_path)

    def list_documents(self, *, allowed_groups: Iterable[str] | None = None) -> list[dict[str, Any]]:
        records = self._read()
        items = []
        allowed = (
            {str(g).strip().casefold() for g in allowed_groups if str(g).strip()}
            if allowed_groups is not None
            else None
        )
        for item in records.values():
            groups = item.get("access_groups") or ["public"]
            enriched = {**item, "access_groups": list(groups)}
            if allowed is not None and not (allowed & {g.casefold() for g in groups}):
                continue
            items.append(enriched)
        return sorted(items, key=lambda item: item["source_name"].casefold())

    def save_pdf(
        self,
        content: bytes,
        source_name: str,
        *,
        access_groups: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        clean_name = Path(source_name).name.strip()
        if not clean_name:
            raise ValueError("A source filename is required.")
        if not content.startswith(b"%PDF-"):
            raise ValueError("The uploaded file does not have a PDF header.")
        document_id = QdrantEvidenceStore.stable_document_id(clean_name)
        digest = file_sha256(content)
        directory = self.root / document_id
        directory.mkdir(parents=True, exist_ok=True)
        pdf_path = directory / "source.pdf"
        if not pdf_path.exists() or file_sha256(pdf_path.read_bytes()) != digest:
            temporary_pdf = directory / "source.pdf.tmp"
            temporary_pdf.write_bytes(content)
            os.replace(temporary_pdf, pdf_path)
        records = self._read()
        existing = records.get(document_id) or {}
        if access_groups is not None:
            clean_groups = normalize_groups(access_groups)
        else:
            clean_groups = list(existing.get("access_groups") or ["public"])
        record = {
            "document_id": document_id,
            "source_name": clean_name,
            "document_sha256": digest,
            "source_path": str(pdf_path.relative_to(self.root)),
            "access_groups": clean_groups,
        }
        records[document_id] = record
        self._write(records)
        return record

    def update_access_groups(self, document_id: str, access_groups: Iterable[str]) -> dict[str, Any]:
        records = self._read()
        record = records.get(document_id)
        if record is None:
            raise KeyError(f"Unknown document ID: {document_id}")
        updated = {**record, "access_groups": normalize_groups(access_groups)}
        records[document_id] = updated
        self._write(records)
        return updated

    def read_pdf(self, document_id: str) -> tuple[dict[str, Any], bytes]:
        record = self._read().get(document_id)
        if record is None:
            raise KeyError(f"Unknown document ID: {document_id}")
        record = {**record, "access_groups": list(record.get("access_groups") or ["public"])}
        path = (self.root / record["source_path"]).resolve()
        if self.root.resolve() not in path.parents:
            raise RuntimeError("Document catalog contains an unsafe source path.")
        content = path.read_bytes()
        if file_sha256(content) != record["document_sha256"]:
            raise RuntimeError(f"Stored PDF checksum mismatch: {record['source_name']}")
        return record, content

    def version_dir(self, document_id: str, document_sha256: str) -> Path:
        return self.root / document_id / document_sha256

    def save_figures(self, document_id: str, document_sha256: str, figures: dict[str, bytes]) -> dict[str, str]:
        return self.save_images(
            document_id, document_sha256, [{"id": key, "bytes": value} for key, value in figures.items()]
        )

    def resolve(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        if self.root.resolve() not in path.parents:
            raise RuntimeError("Refusing to read a path outside the document library.")
        return path

    def write_index_manifest(self, document_id: str, document_sha256: str, payload: dict[str, Any]) -> None:
        target = self.version_dir(document_id, document_sha256) / "index.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, target)

    def read_index_manifest(self, document_id: str, document_sha256: str) -> dict[str, Any] | None:
        target = self.version_dir(document_id, document_sha256) / "index.json"
        if not target.exists():
            return None
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def save_images(
        self,
        document_id: str,
        document_sha256: str,
        images: list[dict[str, Any]],
    ) -> dict[str, str]:
        image_dir = self.root / document_id / document_sha256 / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        references: dict[str, str] = {}
        for image in images:
            evidence_id = str(image["id"])
            if not evidence_id.replace("-", "").isalnum():
                raise ValueError(f"Unsafe image evidence ID: {evidence_id}")
            image_path = image_dir / f"{evidence_id}.png"
            if not image_path.exists():
                temporary = image_path.with_suffix(".png.tmp")
                temporary.write_bytes(image["bytes"])
                os.replace(temporary, image_path)
            references[evidence_id] = str(image_path.relative_to(self.root))
        return references

    def delete_document(
        self, document_id: str, store: QdrantEvidenceStore
    ) -> None:
        records = self._read()
        record = records.get(document_id)
        if record is None:
            raise KeyError(f"Unknown document ID: {document_id}")
        store.delete_document(document_id)
        directory = (self.root / document_id).resolve()
        if self.root.resolve() not in directory.parents:
            raise RuntimeError("Refusing to delete a path outside the document library.")
        for path in sorted(directory.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        directory.rmdir()
        records.pop(document_id)
        self._write(records)

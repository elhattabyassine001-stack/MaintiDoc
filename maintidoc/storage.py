"""Persistent vector storage for MaintiDoc evidence."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any, Iterable
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models


TEXT_COLLECTION = "maintidoc_text"
VISUAL_COLLECTION = "maintidoc_visual"


@dataclass(frozen=True)
class VectorEvidence:
    evidence_id: str
    page: int
    kind: str
    vector: list[float]
    content: str = ""
    extra: dict[str, Any] | None = None


class QdrantEvidenceStore:
    """Two persistent Qdrant collections, keyed by document and evidence ID.

    The local Qdrant client is suitable for this single-process desktop app. A
    server URL can be supplied later without changing the evidence payload or
    CRUD methods.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        text_dimension: int = 1024,
        visual_dimension: int = 512,
        url: str | None = None,
    ) -> None:
        if text_dimension < 1 or visual_dimension < 1:
            raise ValueError("Vector dimensions must be positive.")
        self.local_mode = url is None
        if url:
            self.client = QdrantClient(url=url)
        else:
            self.client = QdrantClient(path=str(path))
        self._ensure_collection(TEXT_COLLECTION, text_dimension)
        self._ensure_collection(VISUAL_COLLECTION, visual_dimension)
        self.text_dimension = text_dimension
        self.visual_dimension = visual_dimension

    def _ensure_collection(self, name: str, dimension: int) -> None:
        existing = {item.name for item in self.client.get_collections().collections}
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE
                ),
            )
            if not self.local_mode:
                self.client.create_payload_index(
                    collection_name=name,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                for field_name in ("document_sha256", "index_version", "access_groups"):
                    self.client.create_payload_index(
                        collection_name=name,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )

    @staticmethod
    def stable_document_id(source_name: str) -> str:
        """Return a stable ID so re-uploading a source replaces that document."""
        normalized = Path(source_name).name.strip().casefold()
        if not normalized:
            raise ValueError("A source filename is required.")
        return str(uuid5(NAMESPACE_URL, f"maintidoc:source:{normalized}"))

    @staticmethod
    def _point_id(document_id: str, document_sha256: str, evidence_id: str, index_version: str = "") -> str:
        suffix = f":{index_version}" if index_version else ""
        return str(uuid5(NAMESPACE_URL, f"maintidoc:{document_id}:{document_sha256}:{evidence_id}{suffix}"))

    @staticmethod
    def _validate_evidence(evidence: Iterable[VectorEvidence], dimension: int) -> list[VectorEvidence]:
        records = list(evidence)
        seen: set[str] = set()
        for item in records:
            if not item.evidence_id.strip():
                raise ValueError("Evidence IDs must not be empty.")
            if item.evidence_id in seen:
                raise ValueError(f"Duplicate evidence ID: {item.evidence_id}")
            seen.add(item.evidence_id)
            if item.page < 1:
                raise ValueError(f"Page numbers must be positive: {item.evidence_id}")
            if len(item.vector) != dimension:
                raise ValueError(
                    f"{item.evidence_id} has vector dimension {len(item.vector)}; expected {dimension}."
                )
            if any(not isfinite(float(value)) for value in item.vector):
                raise ValueError(f"{item.evidence_id} contains a non-finite vector value.")
        return records

    def replace_document(
        self,
        *,
        source_name: str,
        document_sha256: str,
        text_evidence: Iterable[VectorEvidence],
        visual_evidence: Iterable[VectorEvidence],
        index_version: str = "",
        access_groups: Iterable[str] = ("public",),
    ) -> str:
        """Upsert one complete document version, then remove superseded points.

        Point IDs include the content hash, so a changed PDF is written before
        the previous version is removed. Repeating the same operation is
        idempotent.
        """
        if len(document_sha256) != 64 or any(c not in "0123456789abcdef" for c in document_sha256.lower()):
            raise ValueError("document_sha256 must be a 64-character SHA-256 hex digest.")
        document_id = self.stable_document_id(source_name)
        text_records = self._validate_evidence(text_evidence, self.text_dimension)
        visual_records = self._validate_evidence(visual_evidence, self.visual_dimension)
        if not text_records and not visual_records:
            raise ValueError("A document must contain at least one indexed evidence item.")

        clean_groups = sorted({str(g).strip().casefold() for g in access_groups if str(g).strip()}) or ["public"]
        shared = {
            "document_id": document_id,
            "document_name": Path(source_name).name,
            "document_sha256": document_sha256.lower(),
            "index_version": index_version,
            "access_groups": clean_groups,
        }
        for collection, records in (
            (TEXT_COLLECTION, text_records),
            (VISUAL_COLLECTION, visual_records),
        ):
            if records:
                self.client.upsert(
                    collection_name=collection,
                    wait=True,
                    points=[
                        models.PointStruct(
                            id=self._point_id(document_id, document_sha256.lower(), item.evidence_id, index_version),
                            vector=item.vector,
                            payload={
                                **(item.extra or {}),
                                **shared,
                                "evidence_id": item.evidence_id,
                                "page": item.page,
                                "kind": item.kind,
                                "content": item.content,
                                "source_reference": (
                                    f"{Path(source_name).name}#page={item.page}"
                                    f"&evidence={item.evidence_id}"
                                ),
                            },
                        )
                        for item in records
                    ],
                )

        # Remove every point of this document that is not the version just written
        # (different content hash or different indexing pipeline version).
        old_version_filter = models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
            must_not=[models.Filter(must=[
                models.FieldCondition(key="document_sha256", match=models.MatchValue(value=document_sha256.lower())),
                models.FieldCondition(key="index_version", match=models.MatchValue(value=index_version)),
            ])],
        )
        for collection in (TEXT_COLLECTION, VISUAL_COLLECTION):
            self.client.delete(collection_name=collection, points_selector=old_version_filter, wait=True)
        return document_id

    def update_document_access_groups(
        self, document_id: str, access_groups: Iterable[str]
    ) -> None:
        clean_groups = sorted({str(g).strip().casefold() for g in access_groups if str(g).strip()})
        if not clean_groups:
            raise ValueError("access_groups must contain at least one group.")
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
            )
        )
        for collection in (TEXT_COLLECTION, VISUAL_COLLECTION):
            self.client.set_payload(
                collection_name=collection,
                payload={"access_groups": clean_groups},
                points=selector,
                wait=True,
            )

    def search(
        self,
        *,
        modality: str,
        vector: list[float],
        limit: int,
        document_ids: list[str] | None = None,
        allowed_groups: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        collection = {"text": TEXT_COLLECTION, "visual": VISUAL_COLLECTION}.get(modality)
        if collection is None:
            raise ValueError("modality must be 'text' or 'visual'.")
        if limit < 1:
            return []
        expected_dimension = self.text_dimension if modality == "text" else self.visual_dimension
        if len(vector) != expected_dimension:
            raise ValueError(
                f"Query vector dimension {len(vector)} does not match {modality} dimension {expected_dimension}."
            )
        if any(not isfinite(float(value)) for value in vector):
            raise ValueError("Query vector values must be finite numbers.")
        must_conditions: list[models.FieldCondition] = []
        if document_ids is not None:
            if not document_ids:
                return []
            must_conditions.append(
                models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))
            )
        if allowed_groups is not None:
            clean_allowed = sorted({str(g).strip().casefold() for g in allowed_groups if str(g).strip()})
            if not clean_allowed:
                return []
            must_conditions.append(
                models.FieldCondition(key="access_groups", match=models.MatchAny(any=clean_allowed))
            )
        query_filter = models.Filter(must=must_conditions) if must_conditions else None
        response = self.client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            {"id": str(point.id), "score": float(point.score), **(point.payload or {})}
            for point in response.points
        ]

    def has_document_version(
        self, document_id: str, document_sha256: str, *, has_visual: bool, index_version: str = ""
    ) -> bool:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=document_id)
                ),
                models.FieldCondition(
                    key="document_sha256",
                    match=models.MatchValue(value=document_sha256.lower()),
                ),
                models.FieldCondition(
                    key="index_version", match=models.MatchValue(value=index_version)
                ),
            ]
        )
        text_count = self.client.count(
            collection_name=TEXT_COLLECTION, count_filter=query_filter, exact=True
        ).count
        if not text_count:
            return False
        if has_visual:
            return bool(
                self.client.count(
                    collection_name=VISUAL_COLLECTION,
                    count_filter=query_filter,
                    exact=True,
                ).count
            )
        return True

    def delete_document(self, document_id: str) -> None:
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
            )
        )
        for collection in (TEXT_COLLECTION, VISUAL_COLLECTION):
            self.client.delete(collection_name=collection, points_selector=selector, wait=True)

    def counts(self) -> dict[str, int]:
        return {
            name: int(self.client.count(collection_name=name, exact=True).count)
            for name in (TEXT_COLLECTION, VISUAL_COLLECTION)
        }

    def close(self) -> None:
        self.client.close()


def file_sha256(content: bytes) -> str:
    return sha256(content).hexdigest()

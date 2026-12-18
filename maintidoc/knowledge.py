"""Knowledge base: indexing lifecycle and hybrid multimodal retrieval.

Retrieval combines four ranked lists with weighted Reciprocal Rank Fusion at the
*evidence* level (not the page level):

* dense   - BGE-M3 cosine search in Qdrant over prose, tables, table rows and
            figure descriptions (VLM transcriptions make figures searchable in French);
* lexical - accent-folded BM25 (exact terms such as "MPIO", "zoning");
* refs    - exact manual identifiers (AL-01, DIAG-FC-01, INC-117, FIG-04 ...);
* visual  - CLIP similarity between a user photo and the indexed figures
            (plus a low-weight CLIP text->image signal).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .config import Settings
from .documents import DocumentLibrary
from .embeddings import Encoders
from .ingestion import Evidence, parse_pdf
from .lexical import BM25
from .llm import OllamaLLM
from .storage import QdrantEvidenceStore, VectorEvidence
from .text import references, tokens

INDEX_VERSION = "v4-acl-multipage-refs"
RRF_K = 60
WEIGHTS = {"dense": 1.0, "lexical": 0.9, "refs": 1.1, "photo": 1.0, "clip_text": 0.12}

Progress = Callable[[str], None]


@dataclass
class DocumentIndex:
    document_id: str
    name: str
    sha256: str
    records: dict[str, Evidence]
    eval_questions: list[dict[str, str]]
    figures_described: bool
    access_groups: tuple[str, ...] = ("public",)
    bm25: BM25 = field(repr=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.bm25 is None:
            self.bm25 = BM25({r.id: r.text for r in self.records.values() if r.searchable})

    @property
    def stats(self) -> dict[str, int]:
        kinds: dict[str, int] = {}
        for record in self.records.values():
            kinds[record.kind] = kinds.get(record.kind, 0) + 1
        return kinds


@dataclass
class Hit:
    evidence: Evidence
    score: float
    signals: dict[str, int]  # signal name -> rank
    dense_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**self.evidence.to_dict(), "score": self.score, "signals": self.signals,
                "dense_score": self.dense_score}


class KnowledgeBase:
    def __init__(self, settings: Settings, store: QdrantEvidenceStore, library: DocumentLibrary,
                 encoders: Encoders, llm: OllamaLLM | None) -> None:
        self.settings = settings
        self.store = store
        self.library = library
        self.encoders = encoders
        self.llm = llm
        self.documents: dict[str, DocumentIndex] = {}

    # ------------------------------------------------------------------ indexing
    def ensure_document(self, document_id: str, *, progress: Progress = lambda _m: None,
                        force: bool = False) -> DocumentIndex:
        record, pdf = self.library.read_pdf(document_id)
        sha = record["document_sha256"]
        groups = tuple(record.get("access_groups") or ["public"])
        cached = self.documents.get(document_id)
        if cached and cached.sha256 == sha and not force:
            if cached.access_groups != groups:
                self.store.update_document_access_groups(document_id, groups)
                cached.access_groups = groups
            return cached
        manifest = self.library.read_index_manifest(document_id, sha)
        llm_ready = self._llm_ready()
        up_to_date = (
            not force and manifest is not None and manifest.get("index_version") == INDEX_VERSION
            and (manifest.get("figures_described") or not llm_ready or not self.settings.describe_figures)
            and self.store.has_document_version(document_id, sha, has_visual=bool(manifest.get("figure_count")),
                                                index_version=INDEX_VERSION)
        )
        if up_to_date:
            if tuple(manifest.get("access_groups") or ["public"]) != groups:
                self.store.update_document_access_groups(document_id, groups)
                manifest["access_groups"] = list(groups)
                self.library.write_index_manifest(document_id, sha, manifest)
            index = DocumentIndex(
                document_id=document_id, name=record["source_name"], sha256=sha,
                records={r["id"]: Evidence.from_dict(r) for r in manifest["records"]},
                eval_questions=manifest.get("eval_questions", []),
                figures_described=bool(manifest.get("figures_described")),
                access_groups=groups,
            )
        else:
            index = self._build(document_id, record["source_name"], sha, pdf, progress, llm_ready, groups)
        self.documents[document_id] = index
        return index

    def _llm_ready(self) -> bool:
        if self.llm is None:
            return False
        health = self.llm.health()
        return bool(health.get("reachable") and health.get("model_present"))

    def _build(self, document_id: str, name: str, sha: str, pdf: bytes, progress: Progress,
               llm_ready: bool, access_groups: tuple[str, ...] = ("public",)) -> DocumentIndex:
        progress("Extraction du PDF (texte, tableaux, figures)…")
        parsed = parse_pdf(pdf, document_name=name)
        paths = self.library.save_figures(document_id, sha, parsed.figure_images)
        described = False
        figures = [r for r in parsed.records if r.kind == "figure"]
        for record in figures:
            record.image_path = paths.get(record.id)
        if self.settings.describe_figures and llm_ready and self.llm is not None:
            described = True
            for i, record in enumerate(figures, 1):
                progress(f"Description des figures par le VLM ({i}/{len(figures)})…")
                try:
                    description = self.llm.describe_figure(
                        parsed.figure_images[record.id], record.display, self.settings.figure_cache_dir)
                except Exception:
                    described = False
                    continue
                record.text = f"{record.text}\n{description}"
                record.display = f"{record.display}\n\n*Description générée par le VLM :* {description}"
                record.refs = sorted(set(record.refs) | references(description))
        searchable = [r for r in parsed.records if r.searchable]
        progress(f"Embeddings BGE-M3 de {len(searchable)} éléments…")
        text_vectors = self.encoders.encode_text([r.text for r in searchable])
        progress(f"Embeddings CLIP de {len(figures)} figures…")
        figure_vectors = self.encoders.encode_images([parsed.figure_images[r.id] for r in figures])
        progress("Écriture de l'index Qdrant…")
        self.store.replace_document(
            source_name=name, document_sha256=sha, index_version=INDEX_VERSION,
            access_groups=access_groups,
            text_evidence=[
                VectorEvidence(evidence_id=r.id, page=r.page, kind=r.kind, vector=text_vectors[i].tolist(),
                               content=r.display, extra={"section": r.section, "label": r.label})
                for i, r in enumerate(searchable)
            ],
            visual_evidence=[
                VectorEvidence(evidence_id=r.id, page=r.page, kind="figure", vector=figure_vectors[i].tolist(),
                               content=r.display, extra={"image_path": r.image_path, "label": r.label})
                for i, r in enumerate(figures)
            ],
        )
        self.library.write_index_manifest(document_id, sha, {
            "index_version": INDEX_VERSION, "figures_described": described, "figure_count": len(figures),
            "access_groups": list(access_groups),
            "records": [r.to_dict() for r in parsed.records], "eval_questions": parsed.eval_questions,
        })
        return DocumentIndex(document_id=document_id, name=name, sha256=sha,
                             records={r.id: r for r in parsed.records},
                             eval_questions=parsed.eval_questions, figures_described=described,
                             access_groups=access_groups)

    def update_access_groups(self, document_id: str, access_groups: Iterable[str]) -> dict[str, Any]:
        updated = self.library.update_access_groups(document_id, access_groups)
        groups = tuple(updated["access_groups"])
        self.store.update_document_access_groups(document_id, groups)
        cached = self.documents.get(document_id)
        if cached is not None:
            cached.access_groups = groups
        manifest = self.library.read_index_manifest(document_id, updated["document_sha256"])
        if manifest is not None:
            manifest["access_groups"] = list(groups)
            self.library.write_index_manifest(document_id, updated["document_sha256"], manifest)
        return updated

    def delete_document(self, document_id: str) -> None:
        self.library.delete_document(document_id, self.store)
        self.documents.pop(document_id, None)

    def figure_bytes(self, evidence: Evidence) -> bytes | None:
        if not evidence.image_path:
            return None
        try:
            return self.library.resolve(evidence.image_path).read_bytes()
        except (OSError, RuntimeError):
            return None

    # ----------------------------------------------------------------- retrieval
    def search(self, index: DocumentIndex, query: str, *, photo: bytes | None = None,
               allowed_groups: Iterable[str] | None = None,
               limit: int = 6, candidates: int = 20) -> list[Hit]:
        clean_allowed: list[str] | None = None
        if allowed_groups is not None:
            clean_allowed = sorted({str(g).strip().casefold() for g in allowed_groups if str(g).strip()})
            if not clean_allowed or not (set(clean_allowed) & {g.casefold() for g in index.access_groups}):
                return []
        ranked: dict[str, list[tuple[str, float]]] = {}
        query_refs: set[str] = set()
        if query.strip():
            vector = self.encoders.encode_text([query])[0]
            dense = self.store.search(modality="text", vector=vector.tolist(), limit=candidates,
                                      document_ids=[index.document_id], allowed_groups=clean_allowed)
            ranked["dense"] = [(h["evidence_id"], h["score"]) for h in dense if h["evidence_id"] in index.records]
            ranked["lexical"] = index.bm25.search(query, candidates)
            query_refs = references(query)
            if query_refs:
                primary_hits = []
                mention_hits = []
                for record in index.records.values():
                    overlap = query_refs & set(record.refs)
                    if overlap and record.searchable:
                        specificity = {"table_row": 3, "text": 2, "figure": 2, "table": 1}.get(record.kind, 1)
                        primary = sum(
                            1 for ref in overlap
                            if (ref.startswith("EVT-") and f"« {ref[4:]} »" in record.label)
                            or record.id == ref
                            or f"« {ref} »" in record.label
                        )
                        score = len(overlap) * 10 + specificity + primary * 15
                        if primary:
                            primary_hits.append((record.id, score))
                        else:
                            mention_hits.append((record.id, score))
                # If exact primary definitions exist (e.g. Event 55 row or FIG-13), don't dilute them with mentions.
                chosen_refs = primary_hits if primary_hits else mention_hits
                ranked["refs"] = sorted(chosen_refs, key=lambda x: -x[1])[:candidates]
            clip_q = self.encoders.encode_clip_text([query])[0]
            clip_hits = self.store.search(modality="visual", vector=clip_q.tolist(), limit=3,
                                          document_ids=[index.document_id], allowed_groups=clean_allowed)
            ranked["clip_text"] = [(h["evidence_id"], h["score"]) for h in clip_hits]
        if photo:
            photo_vec = self.encoders.encode_images([photo])[0]
            photo_hits = self.store.search(modality="visual", vector=photo_vec.tolist(), limit=3,
                                           document_ids=[index.document_id], allowed_groups=clean_allowed)
            ranked["photo"] = [(h["evidence_id"], h["score"]) for h in photo_hits]

        fused: dict[str, float] = {}
        signals: dict[str, dict[str, int]] = {}
        for name, hits in ranked.items():
            for rank, (evidence_id, _score) in enumerate(hits, 1):
                if evidence_id not in index.records:
                    continue
                fused[evidence_id] = fused.get(evidence_id, 0.0) + WEIGHTS[name] / (RRF_K + rank)
                signals.setdefault(evidence_id, {})[name] = rank
        dense_scores = dict(ranked.get("dense", []))
        order = sorted(fused, key=lambda eid: -fused[eid])
        return self._select(index, order, fused, signals, dense_scores, limit, query_refs=query_refs)

    def search_many(
        self,
        indexes: list[DocumentIndex],
        query: str,
        *,
        photo: bytes | None = None,
        allowed_groups: Iterable[str],
        limit: int = 6,
    ) -> list[Hit]:
        """ACL-filtered retrieval across multiple authorized documents."""
        clean_allowed = sorted({str(g).strip().casefold() for g in allowed_groups if str(g).strip()})
        if not clean_allowed:
            return []
        authorized = [
            idx for idx in indexes
            if set(clean_allowed) & {g.casefold() for g in idx.access_groups}
        ]
        if not authorized:
            return []
        if len(authorized) == 1:
            return self.search(authorized[0], query, photo=photo, allowed_groups=clean_allowed, limit=limit)
        combined: list[Hit] = []
        for idx in authorized:
            combined.extend(
                self.search(idx, query, photo=photo, allowed_groups=clean_allowed, limit=limit)
            )
        combined.sort(key=lambda h: -h.score)
        return combined[:limit]

    @staticmethod
    def _select(
        index: DocumentIndex,
        order: list[str],
        fused: dict[str, float],
        signals: dict[str, dict[str, int]],
        dense_scores: dict[str, float],
        limit: int,
        query_refs: set[str] | None = None,
    ) -> list[Hit]:
        """Pick a compact, non-redundant evidence pack with multi-reference coverage."""
        chosen: list[Hit] = []
        chosen_ids: set[str] = set()
        parent_counts: dict[str, int] = {}

        def _try_add(evidence_id: str, *, enforce_parent_cap: bool) -> bool:
            if evidence_id in chosen_ids:
                return False
            record = index.records[evidence_id]
            # A whole table already covers its rows; a row already chosen makes the table redundant
            # unless at least two of its rows compete (then the whole table is the better proof).
            if record.parent_id and record.parent_id in chosen_ids:
                return False
            if enforce_parent_cap and record.parent_id and parent_counts.get(record.parent_id, 0) >= 2:
                return False
            if record.kind == "table":
                rows = [h for h in chosen if h.evidence.parent_id == record.id]
                if len(rows) == 1:
                    return False
                for row in rows:
                    chosen.remove(row)
                    chosen_ids.discard(row.evidence.id)
                    if row.evidence.parent_id:
                        parent_counts[row.evidence.parent_id] = max(0, parent_counts.get(row.evidence.parent_id, 1) - 1)
            chosen.append(Hit(record, fused[evidence_id], signals.get(evidence_id, {}),
                              dense_scores.get(evidence_id, 0.0)))
            chosen_ids.add(evidence_id)
            if record.parent_id:
                parent_counts[record.parent_id] = parent_counts.get(record.parent_id, 0) + 1
            return True

        # When a query compares multiple explicit references (e.g. ME5012, ME5024, ME5084),
        # ensure the top candidate for each requested reference gets represented in the pack.
        if query_refs and len(query_refs) >= 2:
            covered_refs: set[str] = set()
            for evidence_id in order:
                if len(chosen) >= limit or len(covered_refs) >= len(query_refs):
                    break
                rec_refs = set(index.records[evidence_id].refs)
                new_refs = (query_refs & rec_refs) - covered_refs
                if new_refs and _try_add(evidence_id, enforce_parent_cap=True):
                    covered_refs |= new_refs

        for evidence_id in order:
            if len(chosen) >= limit:
                break
            _try_add(evidence_id, enforce_parent_cap=True)

        if len(chosen) < limit:
            for evidence_id in order:
                if len(chosen) >= limit:
                    break
                _try_add(evidence_id, enforce_parent_cap=False)

        chosen.sort(key=lambda h: -h.score)
        return chosen[:limit]

    @staticmethod
    def assess(hits: list[Hit], query: str) -> dict[str, Any]:
        """Deterministic evidence-sufficiency signal used by the agent to decide on a retry."""
        if not hits:
            return {"sufficient": False, "reason": "aucune preuve récupérée", "best_dense": 0.0}
        best_dense = max(h.dense_score for h in hits)
        query_terms = set(tokens(query))
        covered = set()
        for hit in hits:
            covered |= query_terms & set(tokens(hit.evidence.text))
        coverage = len(covered) / max(1, len(query_terms))
        sufficient = (
            best_dense >= 0.52
            or (best_dense >= 0.45 and coverage >= 0.50)
            or any("refs" in h.signals for h in hits)
        )
        return {"sufficient": sufficient, "best_dense": round(best_dense, 3), "coverage": round(coverage, 2),
                "reason": "preuves pertinentes" if sufficient else "similarité et couverture lexicale faibles"}

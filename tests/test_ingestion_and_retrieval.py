"""Unit tests for PDF ingestion, text normalisation, BM25, hybrid retrieval and versioning."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from maintidoc.config import Settings
from maintidoc.documents import DocumentLibrary
from maintidoc.ingestion import Evidence, parse_pdf
from maintidoc.knowledge import DocumentIndex, KnowledgeBase
from maintidoc.lexical import BM25
from maintidoc.storage import QdrantEvidenceStore, VectorEvidence
from maintidoc.text import fold, references, tokens

BUNDLED_PDF = Path(__file__).resolve().parent.parent / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"


class _FakeEncoders:
    """Deterministic lightweight encoders (no HF download or GPU needed)."""

    def __init__(self, text_dim: int = 16, vis_dim: int = 8) -> None:
        self.text_dim = text_dim
        self.vis_dim = vis_dim

    def _hash_vec(self, text: str, dim: int) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        for tok in tokens(text) or ["empty"]:
            vec[hash(tok) % dim] += 1.0
        norm = float(np.linalg.norm(vec)) or 1.0
        return vec / norm

    def encode_text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.text_dim), dtype=np.float32)
        return np.stack([self._hash_vec(t, self.text_dim) for t in texts])

    def encode_clip_text(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._hash_vec(t, self.vis_dim) for t in texts])

    def encode_images(self, images: list[bytes]) -> np.ndarray:
        if not images:
            return np.empty((0, self.vis_dim), dtype=np.float32)
        return np.stack([self._hash_vec(str(len(b)), self.vis_dim) for b in images])


def test_text_normalisation_and_references():
    assert fold("Contrôleur d’accès · éàù") == "controleur d'acces ' eau"
    assert "controleur" in tokens("Le contrôleur est dégradé")
    refs = references("Voir AL-01, DIAG-FC-01, DISC-02, INC-117, FIG-04, disque B03 (SAN-MAN-001). Peut-on ? Permet-il ?")
    assert refs == {"AL-01", "DIAG-FC-01", "DISC-02", "INC-117", "FIG-04", "B03"}


def test_parse_bundled_manual_extracts_rows_figures_and_excludes_eval_table():
    parsed = parse_pdf(BUNDLED_PDF.read_bytes(), document_name=BUNDLED_PDF.name)

    assert parsed.page_count == 9
    assert len(parsed.records) == 81
    assert set(parsed.figure_images) == {"P01-IMG1", "FIG-01", "FIG-02", "FIG-03", "FIG-04", "FIG-05"}
    assert len(parsed.eval_questions) == 12
    assert parsed.eval_questions[0]["id"] == "Q01"

    # Evaluation question table & rows must not leak into retrieval
    eval_records = [r for r in parsed.records if "jeu de questions" in fold(r.section)]
    assert len(eval_records) == 13  # 1 table + 12 rows
    assert all(not r.searchable for r in eval_records)

    # Row-level alarm table exists on page 5 with exact ref AL-01, while Q05 row is excluded from search
    al01_alarm_rows = [r for r in parsed.records if r.kind == "table_row" and r.page == 5 and "AL-01" in r.refs]
    assert len(al01_alarm_rows) == 1
    assert al01_alarm_rows[0].searchable is True


def test_bm25_matches_accent_folded_terms():
    bm25 = BM25({
        "a": "Controleur A et B en haute disponibilite",
        "b": "Voyant orange sur le panneau de supervision",
    })
    hits = bm25.search("État du contrôleur")
    assert hits and hits[0][0] == "a"


def test_select_deduplicates_table_and_rows():
    table = Evidence(id="T1", page=5, kind="table", section="S4", label="Tab 1", text="t", display="t")
    r1 = Evidence(id="T1-R1", page=5, kind="table_row", section="S4", label="R1", text="r1", display="r1", parent_id="T1")
    r2 = Evidence(id="T1-R2", page=5, kind="table_row", section="S4", label="R2", text="r2", display="r2", parent_id="T1")
    idx = DocumentIndex("d", "doc.pdf", "0" * 64, {"T1": table, "T1-R1": r1, "T1-R2": r2}, [], False)

    # Single row followed by its parent table -> keep the specific row, skip whole table
    one_row = KnowledgeBase._select(idx, ["T1-R1", "T1"], {"T1-R1": 0.9, "T1": 0.5}, {}, {}, limit=5)
    assert [h.evidence.id for h in one_row] == ["T1-R1"]

    # Two rows followed by parent table -> collapse rows into the whole table
    two_rows = KnowledgeBase._select(idx, ["T1-R1", "T1-R2", "T1"], {"T1-R1": 0.9, "T1-R2": 0.8, "T1": 0.7}, {}, {}, limit=5)
    assert [h.evidence.id for h in two_rows] == ["T1"]


def test_knowledge_base_persists_and_retrieves_exact_refs(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        describe_figures=False,
        text_dimension=16,
        visual_dimension=8,
    )
    library = DocumentLibrary(settings.documents_dir)
    store = QdrantEvidenceStore(settings.qdrant_dir, text_dimension=16, visual_dimension=8)
    encoders = _FakeEncoders(16, 8)
    kb = KnowledgeBase(settings, store, library, encoders, llm=None)

    doc_rec = library.save_pdf(BUNDLED_PDF.read_bytes(), BUNDLED_PDF.name)
    index1 = kb.ensure_document(doc_rec["document_id"])
    assert store.counts()["maintidoc_visual"] == 6
    assert store.counts()["maintidoc_text"] == sum(1 for r in index1.records.values() if r.searchable)

    # Re-opening with a fresh KB must load from persisted index without rebuilding
    kb2 = KnowledgeBase(settings, store, library, encoders, llm=None)
    index2 = kb2.ensure_document(doc_rec["document_id"])
    assert len(index2.records) == len(index1.records)

    hits = kb2.search(index2, "Quel est le sens de AL-01 ?", limit=5)
    assert any(h.evidence.id == "P05-TAB1-R1" for h in hits[:2])
    store.close()


def test_storage_index_version_upgrade_replaces_legacy_points(tmp_path):
    store = QdrantEvidenceStore(tmp_path / "qdrant", text_dimension=4, visual_dimension=2)
    sha = "a" * 64
    # Legacy write (empty index_version)
    doc_id = store.replace_document(
        source_name="san.pdf",
        document_sha256=sha,
        text_evidence=[VectorEvidence("OLD-1", 1, "texte", [1.0, 0.0, 0.0, 0.0], "old")],
        visual_evidence=[VectorEvidence("OLD-IMG", 1, "image", [1.0, 0.0])],
    )
    assert store.has_document_version(doc_id, sha, has_visual=True, index_version="")
    assert not store.has_document_version(doc_id, sha, has_visual=True, index_version="v2")

    # Upgrade same PDF hash to index_version="v2" -> old points must be deleted
    store.replace_document(
        source_name="san.pdf",
        document_sha256=sha,
        index_version="v2",
        text_evidence=[VectorEvidence("NEW-1", 1, "text", [0.0, 1.0, 0.0, 0.0], "new")],
        visual_evidence=[VectorEvidence("FIG-01", 2, "figure", [0.0, 1.0])],
    )
    assert store.has_document_version(doc_id, sha, has_visual=True, index_version="v2")
    assert store.counts() == {"maintidoc_text": 1, "maintidoc_visual": 1}
    hits = store.search(modality="text", vector=[0.0, 1.0, 0.0, 0.0], limit=5, document_ids=[doc_id])
    assert [h["evidence_id"] for h in hits] == ["NEW-1"]
    store.close()

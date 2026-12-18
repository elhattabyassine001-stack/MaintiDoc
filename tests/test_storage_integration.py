"""Integration checks against Qdrant's on-disk local database."""

from maintidoc.documents import DocumentLibrary
from maintidoc.storage import QdrantEvidenceStore, VectorEvidence


def test_persistent_multimodal_upsert_replace_and_delete(tmp_path):
    database = tmp_path / "qdrant"
    text = [
        VectorEvidence(
            evidence_id="P02-TEXT",
            page=2,
            kind="text",
            vector=[1.0, 0.0, 0.0],
            content="Two independent Fibre Channel fabrics.",
        ),
        VectorEvidence(
            evidence_id="P02-TAB01",
            page=2,
            kind="table",
            vector=[0.9, 0.1, 0.0],
            content="Controller A | Controller B",
        ),
    ]
    visual = [
        VectorEvidence(
            evidence_id="P02-IMG01",
            page=2,
            kind="image",
            vector=[1.0, 0.0],
            extra={"figure_id": "FIG-01"},
        )
    ]
    original_hash = "a" * 64

    store = QdrantEvidenceStore(database, text_dimension=3, visual_dimension=2)
    document_id = store.replace_document(
        source_name="manual.pdf",
        document_sha256=original_hash,
        text_evidence=text,
        visual_evidence=visual,
    )
    assert store.counts() == {"maintidoc_text": 2, "maintidoc_visual": 1}

    # Re-indexing identical content uses the same deterministic point IDs.
    store.replace_document(
        source_name="manual.pdf",
        document_sha256=original_hash,
        text_evidence=text,
        visual_evidence=visual,
    )
    assert store.counts() == {"maintidoc_text": 2, "maintidoc_visual": 1}
    assert store.has_document_version(
        document_id, original_hash, has_visual=True
    )

    other_id = store.replace_document(
        source_name="other.pdf",
        document_sha256="c" * 64,
        text_evidence=[
            VectorEvidence(
                evidence_id="P01-TEXT", page=1, kind="text", vector=[1.0, 0.0, 0.0],
                content="A different source document.",
            )
        ],
        visual_evidence=[],
    )
    assert other_id != document_id
    store.close()

    # A fresh client reads the persisted vectors and source metadata.
    store = QdrantEvidenceStore(database, text_dimension=3, visual_dimension=2)
    text_hits = store.search(
        modality="text", vector=[1.0, 0.0, 0.0], limit=2,
        document_ids=[document_id],
    )
    image_hits = store.search(
        modality="visual", vector=[1.0, 0.0], limit=1,
        document_ids=[document_id],
    )
    assert {hit["evidence_id"] for hit in text_hits} == {"P02-TEXT", "P02-TAB01"}
    assert all(hit["document_id"] == document_id for hit in text_hits)
    assert all(hit["document_sha256"] == original_hash for hit in text_hits)
    assert image_hits[0]["figure_id"] == "FIG-01"
    assert image_hits[0]["page"] == 2
    assert text_hits[0]["source_reference"].startswith("manual.pdf#page=")
    assert store.search(
        modality="text", vector=[1.0, 0.0, 0.0], limit=4,
        document_ids=[other_id],
    )[0]["document_id"] == other_id

    # Replacing the same source removes old-version evidence after upsert.
    replacement_hash = "b" * 64
    store.replace_document(
        source_name="manual.pdf",
        document_sha256=replacement_hash,
        text_evidence=[
            VectorEvidence(
                evidence_id="P03-TEXT",
                page=3,
                kind="text",
                vector=[0.0, 1.0, 0.0],
                content="Updated document content.",
            )
        ],
        visual_evidence=[],
    )
    assert store.counts() == {"maintidoc_text": 2, "maintidoc_visual": 0}
    current = store.search(
        modality="text", vector=[0.0, 1.0, 0.0], limit=2,
        document_ids=[document_id],
    )
    assert len(current) == 1
    assert current[0]["evidence_id"] == "P03-TEXT"
    assert current[0]["document_sha256"] == replacement_hash
    assert not store.has_document_version(document_id, original_hash, has_visual=True)

    store.delete_document(document_id)
    assert store.counts() == {"maintidoc_text": 1, "maintidoc_visual": 0}
    store.delete_document(other_id)
    assert store.counts() == {"maintidoc_text": 0, "maintidoc_visual": 0}
    store.close()


def test_document_library_persists_pdf_and_deletes_vectors_and_assets(tmp_path):
    library = DocumentLibrary(tmp_path / "documents")
    database = tmp_path / "qdrant"
    store = QdrantEvidenceStore(database, text_dimension=2, visual_dimension=2)
    pdf_bytes = b"%PDF-1.7\nminimal test fixture"
    record = library.save_pdf(pdf_bytes, "manual.pdf")
    saved_image = b"not a decoded image; library preserves source bytes"
    image_ref = library.save_images(
        record["document_id"], record["document_sha256"],
        [{"id": "P01-IMG01", "bytes": saved_image}],
    )
    store.replace_document(
        source_name="manual.pdf",
        document_sha256=record["document_sha256"],
        text_evidence=[
            VectorEvidence(
                evidence_id="P01-TEXT", page=1, kind="text", vector=[1.0, 0.0],
                content="A persisted page.",
            )
        ],
        visual_evidence=[],
    )

    restarted = DocumentLibrary(tmp_path / "documents")
    restored_record, restored_pdf = restarted.read_pdf(record["document_id"])
    assert restored_pdf == pdf_bytes
    assert restored_record["document_sha256"] == record["document_sha256"]
    assert (tmp_path / "documents" / image_ref["P01-IMG01"]).read_bytes() == saved_image

    replacement_pdf = b"%PDF-1.7\nupdated test fixture"
    replacement = restarted.save_pdf(replacement_pdf, "manual.pdf")
    assert replacement["document_id"] == record["document_id"]
    assert replacement["document_sha256"] != record["document_sha256"]
    assert restarted.read_pdf(record["document_id"])[1] == replacement_pdf

    restarted.delete_document(record["document_id"], store)
    assert restarted.list_documents() == []
    assert store.counts() == {"maintidoc_text": 0, "maintidoc_visual": 0}
    store.close()

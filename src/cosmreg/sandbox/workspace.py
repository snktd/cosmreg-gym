"""Episode-isolated mock QMS filesystem, lot-indexed distractor packs, and recursive supplier catalog."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml

from cosmreg.rules.loader import RuleStore, data_root, load_rule_store
from cosmreg.schemas import DocumentArtifact, Scenario, SupplierCatalogEntry

_DEFAULT_FOLDER_BY_TYPE: dict[str, str] = {
    "formula_sheet": "formulas",
    "supplier_coa": "coas",
    "supplier_tds": "tds",
    "fragrance_allergen_cert": "allergens",
    "marketing_copy": "marketing",
    "revision_email": "emails",
    "label_draft": "labels",
    "qc_lab_report": "qc_labs",
    "qa_dossier": "qa_dossier",
    "change_control": "change_control",
    "receiving_log": "receiving",
    "shipping_doc": "shipping",
}

WorkspaceDifficulty = Literal["auto", "medium", "hard"]


def default_gate2_scenarios_dir() -> Path:
    return data_root() / "scenarios_gate2"


def default_gate2_5_scenarios_dir() -> Path:
    return data_root() / "scenarios_gate2_5"


@lru_cache(maxsize=8)
def _load_pool_file(
    path: Path,
) -> tuple[tuple[DocumentArtifact, ...], tuple[SupplierCatalogEntry, ...]]:
    if not path.is_file():
        return (), ()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    docs = tuple(DocumentArtifact.model_validate(d) for d in raw.get("documents", []))
    catalog = tuple(
        SupplierCatalogEntry.model_validate(c) for c in raw.get("supplier_catalog", [])
    )
    return docs, catalog


def load_distractor_pool(
    pool_path: Path | None = None,
) -> tuple[tuple[DocumentArtifact, ...], tuple[SupplierCatalogEntry, ...]]:
    """Load the deterministic Gate 2 QMS distractor documents and supplier catalog entries."""
    path = pool_path or (default_gate2_scenarios_dir() / "distractor_pool.yaml")
    return _load_pool_file(path)


def load_lot_indexed_distractor_pool(
    pool_path: Path | None = None,
) -> tuple[tuple[DocumentArtifact, ...], tuple[SupplierCatalogEntry, ...]]:
    """Load the 56-file Gate 2.5 lot-indexed QMS distractor pack (sku=None on raw-material docs)."""
    path = pool_path or (default_gate2_5_scenarios_dir() / "lot_indexed_distractor_pool.yaml")
    return _load_pool_file(path)


def _extract_snippet(text: str, query_low: str, tokens: list[str], max_chars: int = 180) -> str:
    """Return a clean single-line snippet centered around the best query hit."""
    collapsed = " ".join(text.split())
    low = collapsed.lower()
    idx = low.find(query_low)
    if idx < 0:
        for tok in tokens:
            idx = low.find(tok)
            if idx >= 0:
                break
    idx = max(idx, 0)
    start = max(0, idx - 50)
    end = min(len(collapsed), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(collapsed) else ""
    return f"{prefix}{collapsed[start:end].strip()}{suffix}"


class QMSWorkspace:
    """Isolated per-episode virtual QMS filesystem and supplier catalog (Gate 2, Gate 2.5 & Gate 3)."""

    def __init__(
        self,
        *,
        scenario_id: str,
        documents: list[DocumentArtifact],
        supplier_catalog: list[SupplierCatalogEntry],
        rule_store: RuleStore | None = None,
    ) -> None:
        self.scenario_id = scenario_id
        self.rule_store = rule_store or load_rule_store()

        normalized_docs: list[DocumentArtifact] = []
        seen_ids: set[str] = set()
        for doc in documents:
            if doc.doc_id in seen_ids:
                continue
            seen_ids.add(doc.doc_id)
            folder = doc.folder or _DEFAULT_FOLDER_BY_TYPE.get(doc.doc_type, "misc")
            filename = doc.filename or f"{doc.doc_id.lower()}.txt"
            normalized_docs.append(doc.model_copy(update={"folder": folder, "filename": filename}))

        # Sort deterministically by (folder, filename, doc_id) so distractors interleave naturally
        normalized_docs.sort(key=lambda d: (d.folder or "", d.filename or "", d.doc_id))
        self._documents: tuple[DocumentArtifact, ...] = tuple(normalized_docs)
        self._docs_by_id: dict[str, DocumentArtifact] = {d.doc_id: d for d in self._documents}

        # Deduplicate supplier catalog by uppercase trade_name (scenario entries take precedence)
        catalog_by_name: dict[str, SupplierCatalogEntry] = {}
        for entry in supplier_catalog:
            key = entry.trade_name.strip().upper()
            if key not in catalog_by_name:
                catalog_by_name[key] = entry
        self._catalog: tuple[SupplierCatalogEntry, ...] = tuple(
            sorted(catalog_by_name.values(), key=lambda e: e.trade_name.upper())
        )

    @classmethod
    def from_scenario(
        cls,
        scenario: Scenario,
        rule_store: RuleStore | None = None,
        pool_path: Path | None = None,
        difficulty: WorkspaceDifficulty = "auto",
    ) -> QMSWorkspace:
        """Mount scenario docs plus the appropriate distractor pack (Gate 2 medium / Gate 2.5 hard)."""
        docs = list(scenario.documents)
        catalog = list(scenario.supplier_catalog)

        use_hard_pack = (
            difficulty == "hard"
            or (difficulty == "auto" and scenario.distractor_pack == "gate2_5_lot_indexed")
        )
        use_medium_pack = (
            difficulty == "medium"
            or (
                difficulty == "auto"
                and (
                    scenario.distractor_pack == "gate2"
                    or (scenario.distractor_pack == "auto" and scenario.include_distractor_pack)
                )
            )
        )

        if use_hard_pack:
            dist_docs, dist_cat = load_lot_indexed_distractor_pool(pool_path)
            docs.extend(dist_docs)
            catalog.extend(dist_cat)
        elif use_medium_pack:
            dist_docs, dist_cat = load_distractor_pool(pool_path)
            docs.extend(dist_docs)
            catalog.extend(dist_cat)

        return cls(
            scenario_id=scenario.scenario_id,
            documents=docs,
            supplier_catalog=catalog,
            rule_store=rule_store,
        )

    @property
    def documents(self) -> tuple[DocumentArtifact, ...]:
        return self._documents

    @property
    def supplier_catalog(self) -> tuple[SupplierCatalogEntry, ...]:
        return self._catalog

    @property
    def folders(self) -> list[str]:
        return sorted({d.folder or "misc" for d in self._documents})

    def get_document(self, doc_id: str) -> DocumentArtifact | None:
        return self._docs_by_id.get(doc_id)

    def list_documents(
        self,
        *,
        folder: str | None = None,
        sku: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, str | None]]:
        """List metadata only (NEVER exposing internal ACTIVE/SUPERSEDED status or file body)."""
        f_norm = folder.strip().strip("/").lower() if folder else None
        s_norm = sku.strip().lower() if sku else None
        q_norm = query.strip().lower() if query else None

        results: list[dict[str, str | None]] = []
        for doc in self._documents:
            doc_folder = (doc.folder or "misc").lower()
            if f_norm and doc_folder != f_norm:
                continue
            if s_norm and (doc.sku or "").lower() != s_norm:
                continue
            if q_norm:
                haystack = " ".join(
                    filter(
                        None,
                        [
                            doc.doc_id,
                            doc.filename,
                            doc.title,
                            doc.doc_type,
                            doc.sku,
                            doc.lot_number,
                            doc.material_code,
                            doc.folder,
                        ],
                    )
                ).lower()
                if q_norm not in haystack:
                    continue
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "filename": doc.filename,
                    "folder": doc.folder,
                    "sku": doc.sku,
                    "doc_type": doc.doc_type,
                    "title": doc.title,
                    "date": doc.date,
                    "lot_number": doc.lot_number,
                    "material_code": doc.material_code,
                }
            )
        return results

    def search_text(
        self,
        query: str,
        *,
        folder: str | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Search across document titles, lot/material metadata, and body text; return 1-line snippets."""
        f_norm = folder.strip().strip("/").lower() if folder else None
        q_low = query.strip().lower()
        tokens = [t for t in q_low.replace("_", " ").split() if len(t) >= 2]

        scored: list[tuple[int, DocumentArtifact, str]] = []
        for doc in self._documents:
            doc_folder = (doc.folder or "misc").lower()
            if f_norm and doc_folder != f_norm:
                continue

            meta_blob = " ".join(
                filter(
                    None,
                    [doc.doc_id, doc.filename, doc.title, doc.lot_number, doc.material_code, doc.sku],
                )
            ).lower()
            body_low = doc.content.lower()

            score = 0
            if doc.lot_number and q_low == doc.lot_number.lower():
                score += 150
            if doc.material_code and q_low == doc.material_code.lower():
                score += 120
            if q_low in meta_blob:
                score += 80
            if q_low in body_low:
                score += 60
            elif tokens:
                all_text = f"{meta_blob} {body_low}"
                hits = sum(1 for tok in tokens if tok in all_text)
                if hits == len(tokens):
                    score += 45
                elif hits > 0:
                    score += 12 * hits

            if score > 0:
                snippet = _extract_snippet(f"{doc.title} — {doc.content}", q_low, tokens)
                scored.append((score, doc, snippet))

        scored.sort(key=lambda item: (-item[0], item[1].doc_id))
        return [
            {
                "doc_id": doc.doc_id,
                "filename": doc.filename,
                "folder": doc.folder,
                "doc_type": doc.doc_type,
                "title": doc.title,
                "date": doc.date,
                "lot_number": doc.lot_number,
                "material_code": doc.material_code,
                "snippet": snippet,
            }
            for _, doc, snippet in scored[:limit]
        ]

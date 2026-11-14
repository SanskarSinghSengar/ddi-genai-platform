"""SQLite persistence for API-sourced medicine knowledge records."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MedicineRecord:
    generic_name: str
    brand_name: str | None = None
    strength: str | None = None
    dosage_form: str | None = None
    pubchem_cid: int | None = None
    molecular_formula: str | None = None
    canonical_smiles: str | None = None
    isomeric_smiles: str | None = None
    inchi: str | None = None
    inchikey: str | None = None
    rxnorm_rxcui: str | None = None
    rxnorm_tty: str | None = None
    dailymed_spl_id: str | None = None
    verification_status: str = "unverified"
    verification_details: str | None = None
    model_supported: bool = False
    model_profile_id: str | None = None
    model_match_reason: str | None = None
    aliases: list[dict[str, str]] = field(default_factory=list)
    ingredients: list[dict[str, str | None]] = field(default_factory=list)
    source_urls: list[dict[str, str]] = field(default_factory=list)
    labels: list[dict[str, Any]] = field(default_factory=list)


class MedicineStore:
    """Normalized SQLite store; every imported value retains source provenance."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def initialize(self) -> None:
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS medicines (
                    medicine_id INTEGER PRIMARY KEY,
                    identity_key TEXT NOT NULL UNIQUE,
                    generic_name TEXT NOT NULL,
                    brand_name TEXT,
                    strength TEXT,
                    dosage_form TEXT,
                    pubchem_cid INTEGER,
                    molecular_formula TEXT,
                    canonical_smiles TEXT,
                    isomeric_smiles TEXT,
                    inchi TEXT,
                    inchikey TEXT,
                    rxnorm_rxcui TEXT UNIQUE,
                    rxnorm_tty TEXT,
                    dailymed_spl_id TEXT,
                    retrieved_at TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    verification_details TEXT,
                    model_supported INTEGER NOT NULL DEFAULT 0,
                    model_profile_id TEXT,
                    model_match_reason TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_medicines_name ON medicines(generic_name COLLATE NOCASE);
                CREATE INDEX IF NOT EXISTS idx_medicines_cid ON medicines(pubchem_cid);
                CREATE INDEX IF NOT EXISTS idx_medicines_inchikey ON medicines(inchikey);
                CREATE TABLE IF NOT EXISTS medicine_aliases (
                    alias_id INTEGER PRIMARY KEY, medicine_id INTEGER NOT NULL REFERENCES medicines ON DELETE CASCADE,
                    alias TEXT NOT NULL, alias_type TEXT NOT NULL, source TEXT NOT NULL,
                    UNIQUE(medicine_id, alias COLLATE NOCASE, alias_type, source)
                );
                CREATE INDEX IF NOT EXISTS idx_alias_text ON medicine_aliases(alias COLLATE NOCASE);
                CREATE TABLE IF NOT EXISTS medicine_ingredients (
                    medicine_id INTEGER NOT NULL REFERENCES medicines ON DELETE CASCADE,
                    ingredient_name TEXT NOT NULL, ingredient_rxcui TEXT,
                    PRIMARY KEY(medicine_id, ingredient_name, ingredient_rxcui)
                );
                CREATE TABLE IF NOT EXISTS medicine_identifiers (
                    medicine_id INTEGER NOT NULL REFERENCES medicines ON DELETE CASCADE,
                    namespace TEXT NOT NULL, identifier TEXT NOT NULL,
                    PRIMARY KEY(medicine_id, namespace, identifier)
                );
                CREATE INDEX IF NOT EXISTS idx_identifier_value ON medicine_identifiers(namespace, identifier);
                CREATE TABLE IF NOT EXISTS medicine_sources (
                    source_id INTEGER PRIMARY KEY, medicine_id INTEGER NOT NULL REFERENCES medicines ON DELETE CASCADE,
                    source TEXT NOT NULL, source_url TEXT NOT NULL, retrieved_at TEXT NOT NULL,
                    UNIQUE(medicine_id, source, source_url)
                );
                CREATE TABLE IF NOT EXISTS medicine_labels (
                    label_id INTEGER PRIMARY KEY, medicine_id INTEGER NOT NULL REFERENCES medicines ON DELETE CASCADE,
                    spl_id TEXT NOT NULL, title TEXT, source_url TEXT NOT NULL,
                    boxed_warning TEXT, contraindications TEXT, warnings_precautions TEXT,
                    adverse_reactions TEXT, retrieved_at TEXT NOT NULL,
                    UNIQUE(medicine_id, spl_id)
                );
                CREATE TABLE IF NOT EXISTS import_attempts (
                    attempt_id INTEGER PRIMARY KEY, query TEXT NOT NULL, status TEXT NOT NULL,
                    error TEXT, attempted_at TEXT NOT NULL
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(medicines)")}
            if "rxnorm_tty" not in columns:
                db.execute("ALTER TABLE medicines ADD COLUMN rxnorm_tty TEXT")

    @staticmethod
    def identity_key(record: MedicineRecord) -> str:
        if record.rxnorm_rxcui:
            return f"rxcui:{record.rxnorm_rxcui}"
        if record.inchikey:
            return f"inchikey:{record.inchikey}|{record.strength or ''}|{record.dosage_form or ''}"
        parts = (record.generic_name, record.brand_name or "", record.strength or "", record.dosage_form or "")
        return "name:" + "|".join(" ".join(part.casefold().split()) for part in parts)

    def upsert(self, record: MedicineRecord, retrieved_at: str | None = None) -> tuple[int, bool]:
        now = retrieved_at or utc_now()
        identity = self.identity_key(record)
        columns = tuple(asdict(record).keys())
        scalar = [getattr(record, column) for column in columns if column not in {"aliases", "ingredients", "source_urls", "labels"}]
        scalar_columns = [column for column in columns if column not in {"aliases", "ingredients", "source_urls", "labels"}]
        insert_cols = ["identity_key", *scalar_columns, "retrieved_at"]
        insert_values = [identity, *scalar, now]
        placeholders = ",".join("?" for _ in insert_cols)
        insert_assignments = ",".join(f"{name}=COALESCE(excluded.{name}, medicines.{name})" for name in scalar_columns)
        insert_assignments += ",retrieved_at=excluded.retrieved_at"
        update_assignments = ",".join(f"{name}=COALESCE(?, {name})" for name in scalar_columns)
        with closing(self._connect()) as db, db:
            before = db.execute("SELECT medicine_id FROM medicines WHERE identity_key=?", (identity,)).fetchone()
            if before is None and record.rxnorm_rxcui:
                before = db.execute("SELECT medicine_id FROM medicines WHERE rxnorm_rxcui=?", (record.rxnorm_rxcui,)).fetchone()
            if before is None:
                db.execute(f"INSERT INTO medicines ({','.join(insert_cols)}) VALUES ({placeholders}) ON CONFLICT(identity_key) DO UPDATE SET {insert_assignments}", insert_values)
            else:
                db.execute(f"UPDATE medicines SET {update_assignments}, retrieved_at=? WHERE medicine_id=?", [*scalar, now, before["medicine_id"]])
            row = db.execute("SELECT medicine_id FROM medicines WHERE identity_key=? OR (? IS NOT NULL AND rxnorm_rxcui=?) ORDER BY CASE WHEN rxnorm_rxcui=? THEN 0 ELSE 1 END LIMIT 1",
                             (identity, record.rxnorm_rxcui, record.rxnorm_rxcui, record.rxnorm_rxcui)).fetchone()
            medicine_id = int(row["medicine_id"])
            if record.verification_status != "verified":
                # A failed refresh must never leave an older chemical identity
                # looking current for this RxCUI.
                db.execute("""UPDATE medicines SET pubchem_cid=NULL,molecular_formula=NULL,canonical_smiles=NULL,
                    isomeric_smiles=NULL,inchi=NULL,inchikey=NULL,model_supported=0,model_profile_id=NULL
                    WHERE medicine_id=?""", (medicine_id,))
                db.execute("DELETE FROM medicine_identifiers WHERE medicine_id=? AND namespace='PubChem CID'", (medicine_id,))
                db.execute("DELETE FROM medicine_aliases WHERE medicine_id=? AND source='PubChem'", (medicine_id,))
            elif not record.model_supported:
                db.execute("UPDATE medicines SET model_supported=0,model_profile_id=NULL WHERE medicine_id=?", (medicine_id,))
            if record.rxnorm_tty and record.rxnorm_tty not in {"SBD", "BN"}:
                # RxNorm ingredient concepts may relate to many brands, including
                # combination products. Those are not aliases of the ingredient.
                db.execute("UPDATE medicines SET brand_name=NULL WHERE medicine_id=?", (medicine_id,))
                db.execute("DELETE FROM medicine_aliases WHERE medicine_id=? AND alias_type='brand'", (medicine_id,))
            if record.pubchem_cid is not None:
                self._identifier(db, medicine_id, "PubChem CID", str(record.pubchem_cid))
            if record.rxnorm_rxcui:
                self._identifier(db, medicine_id, "RxCUI", record.rxnorm_rxcui)
            if record.dailymed_spl_id:
                self._identifier(db, medicine_id, "DailyMed SPL", record.dailymed_spl_id)
            for alias in record.aliases:
                db.execute("INSERT OR IGNORE INTO medicine_aliases(medicine_id,alias,alias_type,source) VALUES(?,?,?,?)",
                           (medicine_id, alias["alias"], alias["type"], alias["source"]))
            for ingredient in record.ingredients:
                db.execute("INSERT OR IGNORE INTO medicine_ingredients(medicine_id,ingredient_name,ingredient_rxcui) VALUES(?,?,?)",
                           (medicine_id, ingredient["name"], ingredient.get("rxcui") or ""))
            for source in record.source_urls:
                db.execute("INSERT OR IGNORE INTO medicine_sources(medicine_id,source,source_url,retrieved_at) VALUES(?,?,?,?)",
                           (medicine_id, source["source"], source["url"], now))
            for label in record.labels:
                db.execute("""INSERT INTO medicine_labels(medicine_id,spl_id,title,source_url,boxed_warning,
                    contraindications,warnings_precautions,adverse_reactions,retrieved_at) VALUES(?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(medicine_id,spl_id) DO UPDATE SET title=excluded.title, source_url=excluded.source_url,
                    boxed_warning=excluded.boxed_warning, contraindications=excluded.contraindications,
                    warnings_precautions=excluded.warnings_precautions, adverse_reactions=excluded.adverse_reactions,
                    retrieved_at=excluded.retrieved_at""",
                    (medicine_id, label["spl_id"], label.get("title"), label["source_url"], label.get("boxed_warning"),
                     label.get("contraindications"), label.get("warnings_precautions"), label.get("adverse_reactions"), now))
            return medicine_id, before is None

    @staticmethod
    def _identifier(db: sqlite3.Connection, medicine_id: int, namespace: str, identifier: str) -> None:
        db.execute("INSERT OR IGNORE INTO medicine_identifiers(medicine_id,namespace,identifier) VALUES(?,?,?)",
                   (medicine_id, namespace, identifier))

    def record_attempt(self, query: str, status: str, error: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO import_attempts(query,status,error,attempted_at) VALUES(?,?,?,?)",
                       (query, status, error, utc_now()))

    def search(self, query: str = "", limit: int = 25, offset: int = 0, *, model_supported: bool | None = None) -> dict[str, Any]:
        clauses: list[str] = []
        args: list[Any] = []
        if query.strip():
            clauses.append("(m.generic_name LIKE ? OR m.brand_name LIKE ? OR EXISTS (SELECT 1 FROM medicine_aliases a WHERE a.medicine_id=m.medicine_id AND a.alias LIKE ?))")
            like = f"%{query.strip()}%"
            args.extend([like, like, like])
        if model_supported is not None:
            clauses.append("m.model_supported=?")
            args.append(int(model_supported))
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with closing(self._connect()) as db, db:
            total = int(db.execute("SELECT COUNT(*) FROM medicines m" + where, args).fetchone()[0])
            rows = db.execute("SELECT m.* FROM medicines m" + where + " ORDER BY m.generic_name COLLATE NOCASE,m.strength,m.dosage_form LIMIT ? OFFSET ?",
                              [*args, limit, offset]).fetchall()
            items = []
            for row in rows:
                item = dict(row)
                mid = item["medicine_id"]
                item["aliases"] = [dict(a) for a in db.execute("SELECT alias,alias_type AS type,source FROM medicine_aliases WHERE medicine_id=?", (mid,))]
                item["ingredients"] = [dict(i) for i in db.execute("SELECT ingredient_name AS name,NULLIF(ingredient_rxcui,'') AS rxcui FROM medicine_ingredients WHERE medicine_id=?", (mid,))]
                item["source_urls"] = [dict(s) for s in db.execute("SELECT source,source_url AS url,retrieved_at FROM medicine_sources WHERE medicine_id=?", (mid,))]
                item["labels"] = [dict(label) for label in db.execute("SELECT spl_id,title,source_url,boxed_warning,contraindications,warnings_precautions,adverse_reactions,retrieved_at FROM medicine_labels WHERE medicine_id=?", (mid,))]
                item["model_supported"] = bool(item["model_supported"])
                items.append(item)
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    def counts(self) -> dict[str, int]:
        with closing(self._connect()) as db, db:
            total = int(db.execute("SELECT COUNT(*) FROM medicines").fetchone()[0])
            verified = int(db.execute("SELECT COUNT(*) FROM medicines WHERE verification_status='verified'").fetchone()[0])
            supported = int(db.execute("SELECT COUNT(*) FROM medicines WHERE model_supported=1").fetchone()[0])
            attempts = int(db.execute("SELECT COUNT(*) FROM import_attempts").fetchone()[0])
        return {"records": total, "verified": verified, "model_supported": supported, "import_attempts": attempts}

    def export_record(self, medicine_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT * FROM medicines WHERE medicine_id=?", (medicine_id,)).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["aliases"] = [dict(a) for a in db.execute("SELECT alias,alias_type AS type,source FROM medicine_aliases WHERE medicine_id=?", (medicine_id,))]
            item["ingredients"] = [dict(i) for i in db.execute("SELECT ingredient_name AS name,NULLIF(ingredient_rxcui,'') AS rxcui FROM medicine_ingredients WHERE medicine_id=?", (medicine_id,))]
            item["source_urls"] = [dict(s) for s in db.execute("SELECT source,source_url AS url,retrieved_at FROM medicine_sources WHERE medicine_id=?", (medicine_id,))]
            item["labels"] = [dict(label) for label in db.execute("SELECT spl_id,title,source_url,boxed_warning,contraindications,warnings_precautions,adverse_reactions,retrieved_at FROM medicine_labels WHERE medicine_id=?", (medicine_id,))]
            item["model_supported"] = bool(item["model_supported"])
            return item


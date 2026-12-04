"""Persistent cache for deterministic molecular preprocessing."""

import gzip
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from guardrail_mol.data import Record, clean
from guardrail_mol.oracle import Oracle

CACHE_SCHEMA = 1


def cached_clean(raw: list[str], data_hash: str, directory: Path) -> tuple[list[Record], int, bool]:
    """Load an exact corpus match or publish a complete, atomically written cache."""
    identity = {
        "schema": CACHE_SCHEMA,
        "data_sha256": data_hash,
        "packages": {name: version(name) for name in ("rdkit", "selfies", "numpy")},
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = directory / f"{key}.jsonl.gz"
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            header = json.loads(handle.readline())
            if header["identity"] == identity:
                rows = [Record(**json.loads(line)) for line in handle]
                if rows and len(rows) == header["count"]:
                    return rows, header["length_cap"], True
    except FileNotFoundError:
        pass
    except (gzip.BadGzipFile, EOFError, ValueError, TypeError, KeyError) as exc:
        print(f"Ignoring unreadable preprocessing cache {path.name}: {exc}", flush=True)

    print(f"Preprocessing {len(raw):,} SMILES on CPU (cache miss)", flush=True)
    rows, limit = clean(raw, Oracle())
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with gzip.open(pending, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(identity=identity, count=len(rows), length_cap=limit)))
            handle.write("\n")
            for row in rows:
                handle.write(json.dumps(asdict(row), separators=(",", ":")) + "\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return rows, limit, False

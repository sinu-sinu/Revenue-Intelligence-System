"""Immutable local copies of imported exports, and the manager's verdicts on them.

Each file is named by its as-of time and content hash, so importing the same export
twice stores it once. There is no login or retention policy: keep real customer data
out until those exist.
"""

import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from core.changes.report import Export, parse_export

_ID = re.compile(r"\d{8}T\d{6}-[0-9a-f]{12}")


@dataclass(frozen=True)
class SnapshotInfo:
    id: str
    as_of: datetime
    imported_at: datetime
    rows: int
    sample: bool


class SnapshotStore:
    def __init__(self, folder: Path, sample_folder: Path | None = None):
        self.folder = Path(folder)
        self.sample_folder = Path(sample_folder) if sample_folder else None
        self._lock = threading.Lock()

    def add(self, text: str) -> tuple[SnapshotInfo, bool]:
        """Validate and store an export. Returns (info, whether it was new)."""
        export = parse_export(text)
        # Line endings and a byte-order mark do not make a different export.
        text = "\n".join(text.lstrip("\ufeff").splitlines()) + "\n"
        digest = hashlib.sha256(text.encode()).hexdigest()[:12]
        snapshot_id = f"{export.as_of:%Y%m%dT%H%M%S}-{digest}"
        with self._lock:
            path = self.folder / f"{snapshot_id}.csv"
            created = not path.exists()
            if created:
                self._write(path, text)
        return self._info(path, export, sample=False), created

    def snapshots(self) -> list[SnapshotInfo]:
        """Imported exports, oldest first. Samples appear only until the first import."""
        paths, sample = self._files(self.folder), False
        if not paths and self.sample_folder:
            paths, sample = self._files(self.sample_folder), True
        return sorted(
            (self._info(p, self._read(p), sample) for p in paths),
            key=lambda s: (s.as_of, s.imported_at),
        )

    def load(self, snapshot_id: str) -> Export:
        if _ID.fullmatch(snapshot_id):
            for folder in (self.folder, self.sample_folder):
                path = folder / f"{snapshot_id}.csv" if folder else None
                if path and path.exists():
                    return self._read(path)
        raise KeyError(snapshot_id)

    def verdicts(self, earlier: str, later: str) -> dict[str, bool]:
        return self._all_verdicts().get(f"{earlier}..{later}", {})

    def set_verdict(
        self, earlier: str, later: str, opportunity_id: str, worth_discussing: bool | None
    ) -> dict[str, bool]:
        """Record or clear (None) whether a deal merited discussion."""
        with self._lock:
            everything = self._all_verdicts()
            pair = everything.setdefault(f"{earlier}..{later}", {})
            if worth_discussing is None:
                pair.pop(opportunity_id, None)
            else:
                pair[opportunity_id] = worth_discussing
            self._write(self.folder / "verdicts.json", json.dumps(everything, indent=2))
        return pair

    def _all_verdicts(self) -> dict:
        path = self.folder / "verdicts.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    @staticmethod
    def _files(folder: Path) -> list[Path]:
        return [p for p in folder.glob("*.csv") if _ID.fullmatch(p.stem)]

    @staticmethod
    def _read(path: Path) -> Export:
        return parse_export(path.read_text(encoding="utf-8"))

    @staticmethod
    def _info(path: Path, export: Export, sample: bool) -> SnapshotInfo:
        modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        return SnapshotInfo(path.stem, export.as_of, modified, len(export.deals), sample)

    def _write(self, path: Path, text: str) -> None:
        """Write to a temporary file first so a crash never leaves half a file."""
        self.folder.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.folder, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

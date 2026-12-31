"""The datasets the app can learn from: IBM's sample, and any uploaded ones.

Uploaded datasets stay in data/datasets/ on this computer. One dataset is active for the
whole app. There is no login, so everyone who can open the app shares them.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from app.services.data_loader import DataLoader
from models.training import deal_file
from models.training.dataset_trainer import giveaways, prepare, save, split, train

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = "ibm"
_ID = re.compile(r"\d{14}-[0-9a-f]{6}")
_DRAFT = re.compile(r"[0-9a-f]{16}")


def _move(source: Path | str, target: Path) -> None:
    """Rename, waiting a little if Windows still holds a new file open to scan it."""
    for wait in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        try:
            return os.replace(source, target)
        except PermissionError:
            time.sleep(wait)
    os.replace(source, target)


class DatasetStore:
    def __init__(self, folder: Path, sample_folder: Path):
        self.folder = Path(folder)
        self.sample_folder = Path(sample_folder)
        self._loaders: dict[str, DataLoader] = {}
        self._lock = threading.Lock()
        self.training = threading.Lock()

    def _path(self, dataset_id: str) -> Path:
        """Raises KeyError for anything that is not a stored dataset."""
        if dataset_id == SAMPLE:
            return self.sample_folder
        path = self.folder / dataset_id
        if not _ID.fullmatch(dataset_id) or not path.is_dir():
            raise KeyError(dataset_id)
        return path

    def active(self) -> str:
        try:
            chosen = (self.folder / "active.txt").read_text(encoding="utf-8").strip()
            self._path(chosen)
            return chosen
        except (OSError, KeyError):
            return SAMPLE

    def current(self) -> DataLoader:
        return self.get(self.active())

    def get(self, dataset_id: str) -> DataLoader:
        path = self._path(dataset_id)
        with self._lock:
            if dataset_id not in self._loaders:
                advice = (
                    "Run: python -m models.training.train_win_model" if dataset_id == SAMPLE
                    else "Choose another dataset on the Data page."
                )
                self._loaders[dataset_id] = DataLoader(path, advice)
            return self._loaders[dataset_id]

    def ids(self) -> list[str]:
        mine = [p.name for p in self.folder.glob("*") if p.is_dir() and _ID.fullmatch(p.name)]
        return [SAMPLE, *sorted(mine)]

    def activate(self, dataset_id: str) -> None:
        self._path(dataset_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._replace(self.folder / "active.txt", dataset_id)

    def rename(self, dataset_id: str, name: str) -> None:
        if dataset_id == SAMPLE:
            raise ValueError("The IBM sample cannot be renamed.")
        path = self._path(dataset_id) / "model.json"
        details = json.loads(path.read_text(encoding="utf-8")) | {"name": name}
        self._replace(path, json.dumps(details, indent=2, ensure_ascii=False))
        with self._lock:
            self._loaders.pop(dataset_id, None)

    def delete(self, dataset_id: str) -> None:
        if dataset_id == SAMPLE:
            raise ValueError("The IBM sample cannot be deleted.")
        path = self._path(dataset_id)
        if self.active() == dataset_id:
            self.activate(SAMPLE)
        shutil.rmtree(path)
        with self._lock:
            self._loaders.pop(dataset_id, None)

    # Uploads wait here between choosing a file and confirming its columns.

    def _draft(self, draft: str) -> Path:
        path = self.folder / "drafts" / f"{draft}.csv"
        if not _DRAFT.fullmatch(draft) or not path.exists():
            raise KeyError(draft)
        return path

    def add_draft(self, text: str) -> dict:
        described = deal_file.inspect(deal_file.read_table(text))
        draft = hashlib.sha256(text.encode()).hexdigest()[:16]
        self.clear_drafts()
        (self.folder / "drafts").mkdir(parents=True, exist_ok=True)
        (self.folder / "drafts" / f"{draft}.csv").write_text(text, encoding="utf-8", newline="")
        return {"draft": draft, **described}

    def clear_drafts(self) -> None:
        shutil.rmtree(self.folder / "drafts", ignore_errors=True)

    def learn(self, draft: str, choices: deal_file.Choices) -> dict:
        """Train on an upload and switch to it if it beats the simple methods."""
        path = self._draft(draft)
        table = deal_file.read_table(path.read_text(encoding="utf-8"))
        dataset, skipped = deal_file.build(table, choices)
        prepared = prepare(dataset)
        deals, fields = prepared
        first, calibrate, _ = split(deals)
        suspects = [
            g for g in giveaways(fields, deals[: len(first) + len(calibrate)])
            if g["label"] not in choices.keep and g["key"] not in choices.keep
        ]
        if suspects:
            return {"status": "review", "suspects": suspects, "skipped": skipped}

        result = train(dataset, prepared)
        answer = {"metrics": result.model.details["metrics"], "skipped": skipped}
        if not result.useful:
            return {"status": "no_signal", **answer}

        dataset_id = f"{datetime.now():%Y%m%d%H%M%S}-{os.urandom(3).hex()}"
        # Fill a temporary folder first, so a crash never leaves half a dataset.
        temporary = Path(tempfile.mkdtemp(prefix=".new-", dir=self.folder))
        try:
            save(result, temporary)
            _move(temporary, self.folder / dataset_id)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        self.clear_drafts()
        self.activate(dataset_id)
        return {"status": "ready", "id": dataset_id, **answer}

    def _replace(self, path: Path, text: str) -> None:
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            _move(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


# Shared by every route, so each dataset is read and checked once.
datasets = DatasetStore(
    Path(os.environ.get("DATASET_DIR", ROOT / "data" / "datasets")),
    ROOT / "models" / "datasets" / SAMPLE,
)

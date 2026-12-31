"""Load and check the trained win model and the test deals the app shows."""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from models.win_model import ARTIFACTS, CATEGORICAL, FEATURES, NUMERIC, WinModel

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("opportunity_id", *FEATURES, "won", "win_chance")
NUMERIC_COLUMNS = (*NUMERIC, "win_chance")
TRAIN_COMMAND = "Run: python -m models.training.train_win_model"


@dataclass(frozen=True)
class DataStatus:
    """Whether the model and its deals can be used, and why not."""

    state: str  # ok, empty, missing or malformed
    message: str
    source: str
    rows: int = 0
    generated_at: Optional[datetime] = None


class DataLoader:
    """Reads the files once. Restart the API after training again."""

    def __init__(
        self,
        predictions_path: str = "data/predictions/latest_predictions.csv",
        artifacts: str = str(ARTIFACTS),
    ):
        self.predictions_path = Path(predictions_path)
        self.artifacts = Path(artifacts)
        self.deals = pd.DataFrame(columns=REQUIRED_COLUMNS)
        self.model: Optional[WinModel] = None
        self._status: Optional[DataStatus] = None

    def status(self) -> DataStatus:
        if self._status is None:
            self._status = self._load()
        return self._status

    def _load(self) -> DataStatus:
        source = self.predictions_path.as_posix()
        for path in (
            self.predictions_path,
            self.artifacts / "win_model.txt",
            self.artifacts / "win_model.json",
        ):
            if not path.exists():
                return DataStatus(
                    "missing", f"{path.as_posix()} was not found. {TRAIN_COMMAND}", source
                )

        def malformed(reason: str) -> DataStatus:
            return DataStatus("malformed", f"{source} cannot be used: {reason}", source)

        try:
            # "None" is a competitor type here, not a blank.
            deals = pd.read_csv(
                self.predictions_path, dtype={"opportunity_id": str}, keep_default_na=False
            )
        except (ValueError, OSError) as error:  # pandas parser errors are ValueErrors
            return malformed(f"{error}")
        absent = [c for c in REQUIRED_COLUMNS if c not in deals.columns]
        if absent:
            return malformed(f"missing columns {', '.join(absent)}.")
        if deals.empty:
            return DataStatus("empty", f"{source} has a header but no deals.", source)
        if deals.opportunity_id.eq("").any() or deals.opportunity_id.duplicated().any():
            return malformed("opportunity_id has blank or repeated values.")
        for column in NUMERIC_COLUMNS:
            deals[column] = pd.to_numeric(deals[column], errors="coerce")
            if deals[column].isna().any():
                return malformed(f"{column} has blank or non-numeric values.")
        if not deals.win_chance.between(0, 1).all():
            return malformed("win_chance is outside 0 to 1.")
        if deals.won.dtype != bool:
            return malformed("won has values other than True and False.")

        try:
            metadata = json.loads(
                (self.predictions_path.parent / "predictions_metadata.json").read_text()
            )
            generated_at = datetime.fromisoformat(metadata["generated_at"])
            model = WinModel.load(self.artifacts)
            trained_at = datetime.fromisoformat(model.details["trained_at"])
        except Exception as error:  # LightGBM and JSON raise many types for a damaged file
            return malformed(f"the model or metadata cannot be read ({error}).")
        if metadata.get("n_predictions") != len(deals):
            return malformed(
                f"it has {len(deals)} rows but its metadata says {metadata.get('n_predictions')}."
            )
        if trained_at != generated_at:
            return malformed(f"the deals were scored by a different model. {TRAIN_COMMAND}")

        self.deals, self.model = deals, model
        return DataStatus(
            "ok",
            f"{len(deals)} test deals, model trained {generated_at:%Y-%m-%d}.",
            source,
            len(deals),
            generated_at,
        )

    def options(self) -> dict[str, list[str]]:
        """Choices the model was trained on."""
        self.status()
        return dict(self.model.details["categories"]) if self.model else {c: [] for c in CATEGORICAL}

    def filter(
        self,
        products: Optional[list[str]] = None,
        regions: Optional[list[str]] = None,
        channels: Optional[list[str]] = None,
        min_chance: float = 0,
        max_chance: float = 1,
    ) -> pd.DataFrame:
        self.status()
        deals = self.deals
        keep = deals.win_chance.between(min_chance, max_chance)
        for column, wanted in (("product", products), ("region", regions), ("channel", channels)):
            if wanted:
                keep &= deals[column].isin(wanted)
        return deals[keep]

    def get_deal(self, opportunity_id: str) -> Optional[dict]:
        self.status()
        match = self.deals[self.deals.opportunity_id == opportunity_id]
        return None if match.empty else match.iloc[0].to_dict()


# Shared by every route, so the files are read and checked once.
data_loader = DataLoader()

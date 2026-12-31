"""Load and check one dataset: a trained win model and the test deals the app shows."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from models.win_model import WinModel

FILES = ("model.json", "model.txt", "deals.csv")


@dataclass(frozen=True)
class DataStatus:
    """Whether the dataset can be used, and why not."""

    state: str  # ok, empty, missing or malformed
    message: str
    source: str
    rows: int = 0
    generated_at: Optional[datetime] = None


class DataLoader:
    """Reads the files once."""

    def __init__(self, folder: Path | str, advice: str = "Choose another dataset on the Data page."):
        self.folder = Path(folder)
        self.advice = advice
        self.deals = pd.DataFrame()
        self.model: Optional[WinModel] = None
        self._status: Optional[DataStatus] = None

    def status(self) -> DataStatus:
        if self._status is None:
            self._status = self._load()
        return self._status

    def _load(self) -> DataStatus:
        source = self.folder.name
        for name in FILES:
            if not (self.folder / name).exists():
                return DataStatus(
                    "missing", f"{name} was not found in dataset {source}. {self.advice}", source
                )

        def malformed(reason: str) -> DataStatus:
            return DataStatus("malformed", f"Dataset {source} cannot be used: {reason} {self.advice}", source)

        try:
            model = WinModel.load(self.folder)
            trained_at = datetime.fromisoformat(model.details["trained_at"])
            needed = ["opportunity_id", *(f["key"] for f in model.fields), "won", "win_chance"]
        except Exception as error:  # LightGBM and JSON raise many types for a damaged file
            return malformed(f"the model cannot be read ({error}).")
        texts = {f["key"]: str for f in model.fields if f["type"] == "choice"}
        try:
            # Only an empty number is a blank. "None" can be a real choice.
            deals = pd.read_csv(
                self.folder / "deals.csv", dtype={"opportunity_id": str, **texts},
                keep_default_na=False,
                na_values={f["key"]: [""] for f in model.fields if f["type"] == "number"},
            )
        except (ValueError, OSError) as error:  # pandas parser errors are ValueErrors
            return malformed(f"{error}.")
        absent = [c for c in needed if c not in deals.columns]
        if absent:
            return malformed(f"missing columns {', '.join(absent)}.")
        if deals.empty:
            return DataStatus("empty", f"Dataset {source} has no test deals.", source)
        if deals.opportunity_id.eq("").any() or deals.opportunity_id.duplicated().any():
            return malformed("opportunity_id has blank or repeated values.")
        for item in model.fields:
            if item["type"] == "number" and not pd.api.types.is_numeric_dtype(deals[item["key"]]):
                return malformed(f"{item['key']} has non-numeric values.")
        chances = pd.to_numeric(deals.win_chance, errors="coerce")
        if not chances.between(0, 1).all():
            return malformed("win_chance has values outside 0 to 1.")
        if deals.won.dtype != bool:
            return malformed("won has values other than True and False.")
        if not np.allclose(model.predict(deals), chances, atol=1e-3):
            return malformed("the deals were scored by a different model.")

        self.deals, self.model = deals, model
        return DataStatus(
            "ok", f"{len(deals)} test deals, model trained {trained_at:%Y-%m-%d}.",
            source, len(deals), trained_at,
        )

    def filter(
        self, min_chance: float = 0, max_chance: float = 1, won: Optional[bool] = None
    ) -> pd.DataFrame:
        self.status()
        deals = self.deals
        keep = deals.win_chance.between(min_chance, max_chance)
        if won is not None:
            keep &= deals.won == won
        return deals[keep]

    def get_deal(self, opportunity_id: str) -> Optional[dict]:
        self.status()
        match = self.deals[self.deals.opportunity_id == opportunity_id]
        return None if match.empty else match.iloc[0].to_dict()

"""
Load and check the demo predictions.
"""

import ast
import json
from dataclasses import dataclass

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = (
    "opportunity_id",
    "account",
    "sales_agent",
    "product",
    "deal_stage",
    "win_probability",
    "risk_score",
    "risk_category",
    "predicted_close_days",
    "predicted_close_range",
    "days_in_stage",
    "product_sales_price",
    "risk_drivers",
)
NUMERIC_COLUMNS = (
    "win_probability",
    "risk_score",
    "predicted_close_days",
    "days_in_stage",
    "product_sales_price",
)
STALE_AFTER_DAYS = 30


@dataclass(frozen=True)
class DataStatus:
    """Whether the predictions file can be used, and why not."""

    state: str  # ok, stale, empty, missing or malformed
    message: str
    source: str
    rows: int = 0
    generated_at: Optional[datetime] = None


class DataLoader:
    """
    Load and cache the demo predictions.
    """
    
    def __init__(
        self,
        predictions_path: str = "data/predictions/latest_predictions.csv",
        dataset_dir: str = "dataset"
    ):
        """
        Initialize the data loader.
        
        Args:
            predictions_path: Path to precomputed predictions
            dataset_dir: Path to raw dataset files
        """
        self.predictions_path = Path(predictions_path)
        self.dataset_dir = Path(dataset_dir)
        
        self._predictions_cache = None
        self._metadata_cache = None
        self._status: Optional[DataStatus] = None

    def status(self) -> DataStatus:
        """Check the file once and remember the answer, like the cached data."""
        if self._status is None:
            self._status = self._check()
        return self._status

    def _check(self) -> DataStatus:
        source = self.predictions_path.as_posix()
        if not self.predictions_path.exists():
            return DataStatus("missing", f"{source} was not found.", source)

        def malformed(reason: str) -> DataStatus:
            return DataStatus("malformed", f"{source} cannot be used: {reason}", source)

        try:
            df = pd.read_csv(self.predictions_path)
        except (ValueError, OSError) as error:  # pandas parser errors are ValueErrors
            return malformed(f"{error}")
        absent = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if absent:
            return malformed(f"missing columns {', '.join(absent)}.")
        if df["opportunity_id"].isna().any() or df["opportunity_id"].duplicated().any():
            return malformed("opportunity_id has blank or repeated values.")
        for column in NUMERIC_COLUMNS:
            if pd.to_numeric(df[column], errors="coerce").isna().any():
                return malformed(f"{column} has blank or non-numeric values.")
        if not df["win_probability"].between(0, 1).all():
            return malformed("win_probability is outside 0 to 1.")
        if not df["risk_score"].between(0, 100).all():
            return malformed("risk_score is outside 0 to 100.")
        try:
            self.load_predictions()
        except (ValueError, SyntaxError):
            return malformed("risk_drivers or predicted_close_range cannot be read.")

        rows = len(df)
        if rows == 0:
            return DataStatus("empty", f"{source} has a header but no deals.", source)

        metadata = self.load_metadata()
        try:
            generated_at = datetime.fromisoformat(metadata["generated_at"])
        except (KeyError, TypeError, ValueError):
            return DataStatus(
                "stale", "The metadata does not say when scores were generated.", source, rows
            )
        if metadata.get("n_predictions") != rows:
            return malformed(
                f"it has {rows} rows but its metadata says {metadata.get('n_predictions')}."
            )
        age = (datetime.now() - generated_at).days
        text = f"{rows} deals, scores generated {generated_at:%Y-%m-%d}."
        if age > STALE_AFTER_DAYS:
            return DataStatus("stale", f"{text} That is {age} days ago.", source, rows, generated_at)
        return DataStatus("ok", text, source, rows, generated_at)

    def load_predictions(self, force_reload: bool = False) -> pd.DataFrame:
        """
        Load precomputed predictions.
        
        Args:
            force_reload: Force reload even if cached
            
        Returns:
            Predictions DataFrame
        """
        if self._predictions_cache is not None and not force_reload:
            return self._predictions_cache
        
        if not self.predictions_path.exists():
            logger.warning(f"Predictions not found at {self.predictions_path}")
            return pd.DataFrame()
        
        df = pd.read_csv(self.predictions_path)
        
        # Parse JSON columns
        if "risk_drivers" in df.columns:
            df["risk_drivers"] = df["risk_drivers"].apply(
                lambda x: ast.literal_eval(str(x)) if pd.notna(x) else []
            )
        
        if "predicted_close_range" in df.columns:
            df["predicted_close_range"] = df["predicted_close_range"].apply(
                lambda x: tuple(json.loads(str(x))) if pd.notna(x) else (0, 0)
            )
        
        self._predictions_cache = df
        logger.info(f"Loaded {len(df)} predictions")
        
        return df
    
    def load_metadata(self) -> Dict[str, Any]:
        """
        Load predictions metadata.
        
        Returns:
            Metadata dictionary
        """
        if self._metadata_cache is not None:
            return self._metadata_cache
        
        meta_path = self.predictions_path.parent / "predictions_metadata.json"
        
        if not meta_path.exists():
            return {
                "generated_at": "Unknown",
                "n_predictions": 0,
                "risk_distribution": {},
                "avg_win_probability": 0.0,
            }
        
        with open(meta_path, "r") as f:
            self._metadata_cache = json.load(f)
        
        return self._metadata_cache
    
    def get_filters(self) -> Dict[str, List[str]]:
        """
        Get available filter options from predictions data.
        
        Returns:
            Dictionary of filter options
        """
        df = self.load_predictions()
        
        if df.empty:
            return {
                "accounts": [],
                "sales_agents": [],
                "products": [],
                "risk_categories": [],
            }
        
        return {
            "accounts": sorted(df["account"].dropna().unique().tolist()),
            "sales_agents": sorted(df["sales_agent"].dropna().unique().tolist()),
            "products": sorted(df["product"].dropna().unique().tolist()),
            "risk_categories": ["Critical", "High", "Medium", "Low"],
        }
    
    def filter_predictions(
        self,
        accounts: Optional[List[str]] = None,
        sales_agents: Optional[List[str]] = None,
        products: Optional[List[str]] = None,
        risk_categories: Optional[List[str]] = None,
        min_risk_score: int = 0,
        max_risk_score: int = 100,
    ) -> pd.DataFrame:
        """
        Filter predictions based on criteria.
        
        Args:
            accounts: Filter by account names
            sales_agents: Filter by sales agent names
            products: Filter by product names
            risk_categories: Filter by risk category
            min_risk_score: Minimum risk score
            max_risk_score: Maximum risk score
            
        Returns:
            Filtered DataFrame
        """
        df = self.load_predictions()
        
        if df.empty:
            return df
        
        mask = pd.Series(True, index=df.index)
        
        if accounts:
            mask &= df["account"].isin(accounts)
        
        if sales_agents:
            mask &= df["sales_agent"].isin(sales_agents)
        
        if products:
            mask &= df["product"].isin(products)
        
        if risk_categories:
            mask &= df["risk_category"].isin(risk_categories)
        
        mask &= (df["risk_score"] >= min_risk_score) & (df["risk_score"] <= max_risk_score)
        
        return df[mask]
    
    def get_deal(self, opportunity_id: str) -> Optional[pd.Series]:
        """
        Get a single deal by ID.
        
        Args:
            opportunity_id: Deal ID
            
        Returns:
            Deal data as Series, or None if not found
        """
        df = self.load_predictions()
        
        matches = df[df["opportunity_id"] == opportunity_id]
        
        if matches.empty:
            return None
        
        return matches.iloc[0]
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """
        Get summary statistics for the dashboard.
        
        Returns:
            Summary statistics dictionary
        """
        df = self.load_predictions()
        
        if df.empty:
            return {
                "total_deals": 0,
                "total_list_value": 0,
                "at_risk_revenue": 0,
                "high_risk_count": 0,
                "avg_win_probability": 0,
            }
        
        # At-risk = deals with risk_score > 50
        at_risk = df[df["risk_score"] > 50]
        
        # Calculate revenue (using product_sales_price as proxy)
        if "product_sales_price" in at_risk.columns:
            at_risk_revenue = at_risk["product_sales_price"].sum()
        else:
            at_risk_revenue = len(at_risk) * 1000  # Default estimate
        
        return {
            "total_deals": len(df),
            "total_list_value": df["product_sales_price"].sum(),
            "at_risk_revenue": at_risk_revenue,
            "high_risk_count": len(df[df["risk_category"].isin(["High", "Critical"])]),
            "avg_win_probability": df["win_probability"].mean(),
            "risk_distribution": df["risk_category"].value_counts().to_dict(),
        }
    
    def load_sales_teams(self) -> pd.DataFrame:
        """
        Load sales teams reference data.
        
        Returns:
            Sales teams DataFrame
        """
        path = self.dataset_dir / "sales_teams.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)
    
    def load_products(self) -> pd.DataFrame:
        """
        Load products reference data.
        
        Returns:
            Products DataFrame
        """
        path = self.dataset_dir / "products.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)


# Shared by every route, so the file is read and checked once.
data_loader = DataLoader()

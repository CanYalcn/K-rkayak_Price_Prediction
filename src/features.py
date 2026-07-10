"""
Reusable feature-engineering helpers for the freight price prediction
and delivery performance analysis notebooks.

These functions mirror the logic used in the original production project
(distance calculation, seasonal encoding, price normalisation, delivery
status classification), rewritten here as clean, dependency-light,
documented utilities that work on the synthetic sample dataset shipped
in this repository.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def haversine_distance(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance (km) between two lat/long points.

    Vectorised so it can be applied directly to pandas Series.
    """
    R = 6371.0  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def add_price_ratios(df: pd.DataFrame, price_col: str = "price_try") -> pd.DataFrame:
    """Add price-per-km and price-per-kg columns."""
    df = df.copy()
    df["price_per_km"] = df[price_col] / df["distance_km"]
    df["price_per_kg"] = df[price_col] / df["weight_kg"]
    return df


def add_season(df: pd.DataFrame, date_col: str = "order_date") -> pd.DataFrame:
    """Map month to a meteorological season (Turkish calendar)."""
    df = df.copy()

    def _season(month: int) -> str:
        if month in (12, 1, 2):
            return "Kış"
        if month in (3, 4, 5):
            return "İlkbahar"
        if month in (6, 7, 8):
            return "Yaz"
        return "Sonbahar"

    df["season"] = pd.to_datetime(df[date_col]).dt.month.apply(_season)
    return df


def add_delivery_status(
    df: pd.DataFrame, delay_col: str = "delivery_delay_days", tolerance_days: float = 0.4
) -> pd.DataFrame:
    """Classify each order as Erken / Zamanında / Gecikmeli (Early / On-time / Late)."""
    df = df.copy()

    def _status(days: float) -> str:
        if days < -tolerance_days:
            return "Erken"
        if days > tolerance_days:
            return "Gecikmeli"
        return "Zamanında"

    df["delivery_status"] = df[delay_col].apply(_status)
    return df


def customer_performance_score(df: pd.DataFrame) -> pd.DataFrame:
    """Per-customer on-time delivery performance score (0-100).

    performance_score = (on-time orders / total orders) * 100
    """
    status_counts = (
        df.groupby(["customer_id", "delivery_status"]).size().unstack(fill_value=0)
    )
    status_counts["total_orders"] = status_counts.sum(axis=1)
    status_counts["on_time_rate"] = (
        status_counts.get("Zamanında", 0) / status_counts["total_orders"]
    ).round(3)
    status_counts["performance_score"] = (status_counts["on_time_rate"] * 100).round(1)
    return status_counts

"""
CustomerIQ - RFM Feature Engineering Module
Computes Recency, Frequency, Monetary (RFM) metrics,
applies log1p skewness correction, and performs standard scaling.
"""

from pathlib import Path
from typing import Union, Optional, Tuple
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from ..data.loader import get_data_dir

logger = logging.getLogger(__name__)

def calculate_rfm(
    df: pd.DataFrame,
    reference_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Aggregrates tarnsactions by CustomerID into RFM features.

    Parameters:
        df: Cleaned tarnsactions DataFrame containing:
            ['CustomerID', 'InvoiceNo', 'InvoiceDate', 'TotalPrice', 'Country']
        reference_date: Cutoff date to measure Recency from.
            If None, uses max(InvoiceDate) + 1 day.
    
    Returns:
        pd.DataFrame indexed by CustomerID with RFM features and scores.
    """
    logger.info("Computing RFM features from cleaned transactions...")

    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    if reference_date is None:
        reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    logger.info(f"Reference date for Recency: {reference_date}")

    country_series = (
        df.groupby("CustomerID")["Country"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0])
        .rename("Country")
    )

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: int((reference_date - x.max()).days)),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max"),
        TotalItemBought=("Quantity", "sum"),
    )

    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm = rfm.join(country_series)

    try:
        rfm["R_Score"] = pd.qcut(rfm["Recency"], q=4, labels=[4, 3, 2, 1],
        duplicates="drop").astype(int)
    except Exception:
        rfm["R_Score"] = pd.Series(
            pd.factorize(pd.qcut(rfm["Recency"].rank(method="first"), q=4))[0] + 1,
            index=rfm.index
        ).map({1: 4, 2: 3, 3: 2, 4: 1})

    try:
        rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"),q=4, labels=[1, 2, 3, 4]).astype(int)
    except Exception:
        rfm["F_Score"] = 2

    try:
        rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)
    except Exception:
        rfm["M_Score"] = 2

    rfm["RFM_Segment_Code"] = (
        rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
    )
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

    logger.info(f"RPM features generated for {len(rfm):,} unique customers.")
    return rfm

def transform_rfm(
    rfm_df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> Tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """
    Applies log1p tarnsformation to fix skewness and StandardScaler to normalize.

    Parameters:
        rfm_df: DataFrame conatining ['Recency', 'Frequency', 'Monetary'].
        scaler: Pre-fitted StandardScaler (optional, for inteference).
        fit: Whether to fit the scaler on the transformed data.
    Returns:
        Tuple of (scaled_array, fitted_scaled, log_transformed_dataframe)
    """
    feature_cols = ["Recency", "Frequency", "Monetary"]
    for col in feature_cols:
        if col not in rfm_df.columns:
            raise ValueError(f"Missing required feature column: '{col}'")

    rfm_log = np.log1p(rfm_df[feature_cols].clip(lower=0))
    rfm_log.columns = [f"{col}_log" for col in feature_cols]

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        x_scaled = scaler.fit_transform(rfm_log)
    else:
        if hasattr(scaler, "feature_names_in_"):
            x_scaled = scaler.transform(rfm_log[scaler.feature_names_in_])
        else:
            x_scaled = scaler.transform(rfm_log)
    return x_scaled, scaler, rfm_log

def save_rfm_data(
    rfm_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    filename: str = "rfm_features.csv",
) -> Path:
    """Saves RFM features to data/processed/rfm_features.csv."""
    if output_path is None:
        target_dir = get_data_dir() / "processed"
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / filename
    else:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving RFM features to: {out_path}...")
    rfm_df.to_csv(out_path)
    logger.info(f"Successfully saved {len(rfm_df):,} customer RFM rows to {out_path}.")
    return out_path

if __name__ == "__main__":
    mock_data = pd.DataFrame({
        "CustomerID": [101, 101, 102, 103, 103, 103],
        "InvoiceNo": ["1001", "1002", "1003", "1004", "1005", "1006"],
        "InvoiceDate": pd.to_datetime([
            "2021-01-01", "2021-01-10", "2021-01-02", "2021-01-08", "2021-01-12"
        ]),
        "TotalPrice": [10.0, 20.0, 50.0, 15.0, 25.0, 30.0],
        "Quantity": [1, 2, 5, 2, 3, 3],
        "Country": ["United Kingdom", "United Kingdom", "Germany", "France", "France", "France"],
    })

    rfm_out = calculate_rfm(mock_data)
    x_scaled, sc, r_log = transform_rfm(rfm_out)

    print("\nCalculated RFM Table:")
    print(rfm_out[["Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "RFM_Segment_Code"]])
    print("\nNormalized Features Matrix Shape:", x_scaled.shape)
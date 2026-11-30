"""
CustomerIQ - Data Cleaner Module
Cleans raw retail transactions according to business rules:
1. Remove recoreds with missing CustomerID.
2. Remove cancellation transactions (InvoiceNo starting with 'C').
3. Filter out non-positive quantities (Quantity > 0).
4. Filter out non-positive unit prices (UnitPrice > 0).
5. Compute TotalPrice (Quantity * UnitPrice).
6. Convert CustomerID to clean integer format.
7. Save cleaned dataset to CSV for ultra-fast subsequent loading.
"""

from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any
import logging
import pandas as pd
from .loader import get_data_dir, load_raw_data

logger = logging.getLogger(__name__)


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cleans raw retail transaction dataframe.
    
    Parameters:
        df: Raw transaction DataFrame with columns:
            ['InvoiceNo', 'StaockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country']
            
    Returns:
        Tuple of (cleaned_df, cleaning_stats_dict)
    """
    initial_rows = len(df)
    stats: Dict[str, Any] = {"initial_rows": initial_rows}

    missing_customer_ids = int(df["CustomerID"].isna().sum())
    df_clean = df.dropna(subset=["CustomerID"]).copy()
    stats["missing_customer_id_dropped"] = missing_customer_ids

    df_clean["CustomerID"] = df_clean["CustomerID"].astype(int)

    df_clean["InvoiceNo"] = df_clean["InvoiceNo"].astype(str)
    cancellations_mask = df_clean["InvoiceNo"].str.upper().str.startswith("C")
    cancellations_count = int(cancellations_mask.sum())
    df_clean = df_clean[~cancellations_mask].copy()
    stats["cancellations_removed"] = cancellations_count

    non_positive_qty_count = int((df_clean["Quantity"] <= 0).sum())
    non_positive_price_count = int((df_clean["UnitPrice"] <= 0).sum())

    df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)].copy()
    stats["non_positive_quantity_dropped"] = non_positive_qty_count
    stats["non_positive_price_dropped"] = non_positive_price_count

    df_clean["TotalPrice"] = (df_clean["Quantity"] * df_clean["UnitPrice"]).round(2)

    if not pd.api.types.is_datetime64_any_dtype(df_clean["InvoiceDate"]):
        df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"])

    if "Description"  in df_clean.columns:
        df_clean["Description"] = df_clean["Description"].astype(str).str.strip()
    if "Country" in df_clean.columns:
        df_clean["Country"] = df_clean["Country"].astype(str).str.strip()

    final_rows = len(df_clean)
    stats["final_cleaned_rows"] = final_rows
    stats["rows_removed_total"] = initial_rows - final_rows
    stats["retention_rate_pct"] = round((final_rows / initial_rows) * 100, 2) if initial_rows > 0 else 0.0

    stats["unique_customers"] = int(df_clean["CustomerID"].nunique())
    stats["unique_invoices"] = int(df_clean["InvoiceNo"].nunique())

    logger.info(
        f"Cleaning completed: {initial_rows:,} -> {final_rows:,} rows "
        f"({stats['retention_rate_pct']}% retained). Unique customers: {stats['unique_customers']:,}"
    )

    return df_clean, stats


def save_cleaned_data(
    df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    filename: str = "cleaned_retail.csv",
) -> Path:
    """
    Saves cleaned dataframe to a CSV file in data/processed/.
    This avoids slow Excel parsing on subsequent runs.

    Parameters:
        df: Cleaned dataframe.
        output_path: Optional full output path. Defaults to data/praocessed/{filename}.
        filename: Default file name if output_path is None.

    Returns:
        Path to the saved CSV file.
    """
    if output_path is None:
        target_dir = get_data_dir() / "processed"
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / filename
    else:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving cleaned data to: {out_path}...")
    df.to_csv(out_path, index=False)
    logger.info(f"Successfully saved {len(df):,} rows to {out_path}.")
    return out_path

if __name__ == "__main__":
    print("Testing cleaner with 10,000 rows...")
    raw_sample = load_raw_data(nrows=10000)
    cleaned_sample, report = clean_data(raw_sample)

    print("\nCleaning Report:")
    for k, v in report.items():
        print(f"{k}: {v}")

    print("\nCleaned Sample Head:")
    print(cleaned_sample[["InvoiceNo", "CustomerID", "Quantity", "UnitPrice", "TotalPrice", "Country"]].head(5))
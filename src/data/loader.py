"""
CustomerIQ - Data Loader Module
Responsible for resolving project paths and loading rawe and processed data.
"""

from pathlib import Path
from typing import List, Optional, Union
import logging
import openpyxl
import pandas as pd

COLUMN_MAPPING = {
    "Invoice": "InvoiceNo",
    "Customer ID": "CustomerID",
    "Price": "UnitPrice",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """
    Returns the absolute Path to the CustomerIQ project root directory.
    Calculated relative to this file: src/data/loader.py -. CustomerIQ/
    """
    return Path(__file__).resolve().parent.parent.parent

def get_data_dir() -> Path:
    """
    Returns the absolute Path to the data directory (CustomerIQ/data)."""
    return get_project_root() / "data"

def load_raw_data(
    file_path: Optional[Union[str, Path]] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    raw_dir = get_data_dir() / "raw"

    if file_path is None:
        if (raw_dir / "online_retail_II.xlsx").exists():
            file_path = raw_dir / "online_retail_II.xlsx"
        else:
            file_path = raw_dir / "Online Reatil.xlsx"
    else:
        file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {file_path}")

    logger.info(f"Loading raw Excel file: {file_path.name}...")

    wb = openpyxl.load_workbook(file_path, read_only=True)
    sheet_names = wb.sheetnames
    wb.close()
    logger.info(f"Detected sheets: {sheet_names}")

    frames: List[pd.DataFrame] = []
    for sheet in sheet_names:
        logger.info(f"Reading sheet '{sheet}' (nrows={nrows or 'all'})...")
        sheet_df = pd.read_excel(file_path, sheet_name=sheet, nrows=nrows, engine="openpyxl")

        sheet_df = sheet_df.rename(columns=COLUMN_MAPPING)
        frames.append(sheet_df)

    combined_df = pd.concat(frames, ignore_index=True)
    logger.info(f"Combined {len(frames)} sheet(s). Total raw rows: {len(combined_df):,}")

    return combined_df


def load_processed_data(
    filename: str = "cleaner_retailed.csv",
    subfolder: str = "processed",
) -> pd.DataFrame:
    """
    Loads a processed CSV file from CustomerIQ/data/processed/.

    Parameters:
        filemname: Name of the CSV file to load.
        subfolder: Subfolder inside data/, defaults to 'processed'.

    Returns:
        pd.DataFrame containing the processed data.
    """
    file_path = get_data_dir() / subfolder /filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed data file '{filename}' not found at: {file_path}\n"
            f"Run the data processing pipeline first to generate this file."
        )

    logging.info(f"Loading processed data from: {file_path}...")
    df = pd.read_csv(file_path)

    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    logger.info(f"Loaded '{filename}' with shape: {df.shape}")
    return df


if __name__ == "__main__":
    sample_df = load_raw_data(nrows=10)
    print("\nSample Data Head:")
    print(sample_df[["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "CustomerID", "Country"]].head(5))
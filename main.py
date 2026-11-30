"""
CustomerIQ - Master Orchestration Pipeline Script
Executes the complete machine learning lifecycle:
1. Ingests raw multi-year UCI Online Retail dataset.
2. Cleans records (drops null CustomerIDs, filters 'C' cancellations, keeps Qty > 0 & Price > 0).
3. Engineers RFM metrics, performs log1p skewness correction & StandardScaler normalisation.
4. Evaluates optimal k (Elbow & Silhouette) and fits K-Means clustering.
5. Profiles customer segments and attaches actional marketing personas.
6. Persists trained model, scaler and pipeline metadata for the Streamlit dashboard.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import sys
import time
from pathlib import Path
from typing import Optional
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_raw_data, get_data_dir
from src.data.cleaner import clean_data, save_cleaned_data
from src.features.rfm import calculate_rfm, transform_rfm, save_rfm_data
from src.models.kmeans import (
    find_optimal_k,
    train_kmeans,
    profile_clusters,
    assign_cluster_personas,
    save_model_and_artifacts,
    get_models_dir,
)

def print_banner():
    banner = r"""
================================================================================
       ____           _                                ___ ___  
      / ___|   _  ___| |_ ___  _ __ ___   ___ _ __    |_ _/ _ \ 
     | |  | | | |/ __| __/ _ \| '_ ` _ \ / _ \ '__|    | | | | |
     | |__| |_| |\__ \ || (_) | | | | | |  __/ |       | | |_| |
      \____\__,_||___/\__\___/|_| |_| |_|\___|_|      |___\__\_\
    
       Automated Retail Customer Segmentation & RFM Clustering Platform
================================================================================
"""
    print(banner)

def parse_args():
    parser = argparse.ArgumentParser(description="CustomerIQ Machine Learning Pipeline")
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of clusters for K-Means (default: 4)",
    )
    parser.add_argument(
        "--raw-path",
        type=str,
        default=None,
        help="Custom path to raw Excel file",
    )
    parser.add_argument(
        "--eval-k",
        action="store_true",
        help="Evaluate Elbow and Silhouette scores for k=2..8 before training",
    )
    parser.add_argument(
        "--skip-raw-if-cleaned",
        action="store_true",
        default=True,
        help="Reuse existing data/processed/cleaned_retail.csv if available to speed up execution",
    )
    parser.add_argument(
        "--force-raw",
        action="store_true",
        help="Force reloading raw Excel even if cleaned CSV exists",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit on raw Excel loading for rapid testing",
    )
    return parser.parse_args()

def run_pipeline(
    k: int = 4,
    raw_path: Optional[str] = None,
    eval_k: bool = False,
    reuse_cleaned: bool = True,
    nrows: Optional[int] = None,
):
    print_banner()
    total_start = time.time()
    data_dir = get_data_dir()
    cleaned_csv_path = data_dir / "processed" / "cleaned_retail.csv"

    #1. Data Ingestion & Cleaning
    step_start = time.time()
    if reuse_cleaned and cleaned_csv_path.exists():
        print(f"\n[Step 1/5] Found existing cleaned dataset at: {cleaned_csv_path}")
        print("  -> Loading pre-cleaned data directly (skipping Excel parsing)...")
        cleaned_df = pd.read_csv(cleaned_csv_path)
        cleaned_df["InvoiceDate"] = pd.to_datetime(cleaned_df["InvoiceDate"])
        cleaning_stats = {
            "initial_rows": len(cleaned_df),
            "final_cleaned_rows": len(cleaned_df),
            "unique_customers": int(cleaned_df["CustomerID"].nunique()),
            "source": "pre-cleaned_csv",
        }
        print(f"  -> Cleaned dataset loaded: {len(cleaned_df):,} rows, {cleaning_stats['unique_customers']:,} unique customers ({time.time() - step_start:.2f}s)")
    else:
        print("\n[Step 1/5] Ingesting & Cleaning Raw Online Retail Dataset...")
        raw_df = load_raw_data(file_path=raw_path, nrows=nrows)
        raw_rows = len(raw_df)
        print(f"  -> Raw dataset loaded: {raw_rows:,} rows")

        print("  -> Applying cleaning filters:")
        print("     - Removing missing CustomerID")
        print("     - Removing 'C' cancellations transactions")
        print("     - Filtering positive Quantity (>0) and UnitPrice (>0)")
        print("     - Computing TotalPrice = Quantity * UnitPrice")

        cleaned_df, cleaning_stats = clean_data(raw_df)
        saved_cleaned_path = save_cleaned_data(cleaned_df)
        print(f"  -> Cleaned data saved: {saved_cleaned_path}")
        print(f"  -> Cleaned rows: {len(cleaned_df):,} ({cleaning_stats['retention_rate_pct']}% retianed, {time.time() - step_start:.2f}s)")

        #2. RFM Feature Engineering
        step_start = time.time()
        print("\n[Step 2/5] Engineering RFM (Recency, Frequency, Moneatry) Features...")
        rfm_df = calculate_rfm(cleaned_df)
        saved_rfm_path = save_rfm_data(rfm_df)
        print(f"  -> RFM table generated for {len(rfm_df):,} customers ({time.time() - step_start:.2f}s)")

        #3. Skewness Correction (log1p) & StandardScaler
        step_start = time.time()
        print("\n[Step 3/5] Transformation Features (log1p skewness correction & StandardScaler)...")
        X_scaled, scaler, rfm_log = transform_rfm(rfm_df)
        print(f"  -> Normalised feature matrix shape: {X_scaled.shape} ({time.time() - step_start:.2f}s)")

        #4. K-Means Clustering & Evaluation
        step_start = time.time()
        eval_results = None
        if eval_k:
            print("\n[Step 4a/5] Evaluating Cluster Numbers (Elbow & Silhouette)...")
            eval_results = find_optimal_k(X_scaled, k_range=range(2, 9))
            print("   k  | Inertia      | Silhouette Score")
            print("  ----+--------------+---------------- ")
            for k_val, inr, sil in zip(eval_results["k_values"], eval_results["inertias"], eval_results["silhouette_scores"]):
                marker = " <-- Recommended" if k_val == eval_results["recommended_k_silhouette"] else ""
                print(f"   {k_val:<2} | {inr:>12.2f} | {sil:>15.4f}{marker}")

        print(f"\n[Step 4b/5] Training K-Means Model (k={k})...")
        kmeans_model, cluster_labels = train_kmeans(X_scaled, n_clusters=k)

        # Profiling & Business Personas
        rfm_with_clusters, profile_summary = profile_clusters(rfm_df, cluster_labels)
        segmented_customers, enhanced_profiles, persona_map = assign_cluster_personas(
            profile_summary, rfm_with_clusters
        )

        # Save segmented customers
        segmented_csv_path = data_dir / "processed" / "customer_segments.csv"
        segmented_customers.to_csv(segmented_csv_path)
        print(f"  -> Customer segments saved: {segmented_csv_path} ({time.time() - step_start:.2f}s)")

        #5. Model & Metadata Persistence
        step_start = time.time()
        print("\n[Step 5/5] Persisting Model Artifacts & Metadata...")
        models_dir = get_models_dir()

        pipeline_metadata = {
            "training_timestamp": pd.Timestamp.now().isoformat(),
            "n_clusters": k,
            "n_customers": len(segmented_customers),
            "total_revenue": round(float(segmented_customers["Monetary"].sum()), 2),
            "dataset_stats": cleaning_stats,
            "features": ["Recency", "Frequency", "Moneatary"],
            "eval_results": eval_results,
            "persona_map": persona_map,
            "cluster_profiles": enhanced_profiles.to_dict(orient="records"),
        }

        saved_artifacts = save_model_and_artifacts(
            model=kmeans_model,
            scaler=scaler,
            metadata=pipeline_metadata,
            models_dir=models_dir,
        )

        total_duration = time.time() - total_start

        #PIPELINE SUMMARY REPORT
        print("\n" + "=" * 80)
        print(f"   CUSTOMER SEGMENTATION SUMMARY (k={k} Clusters)")
        print("=" * 80)
        summary_display = enhanced_profiles[[
            "Cluster", "Persona", "Customer_Count", "Pct_Customers", "Total_Revenue", "Pct_Revenue", "Recency_Mean", "Frequency_Mean", "Monetary_Mean"
        ]].rename(columns={
            "Customers_Count": "Customers",
            "Pct_Customers": "% Cust",
            "Total_Revenue": "Revenue ($)",
            "Pct_Revenue": "% Rev",
            "Recency_Mean": "R (Mean)",
            "Frequency_Mean": "F (Mean)",
            "Monetary_Mean": "M (Mean)",
        })
        print(summary_display.to_string(index=False))
        print("=" * 80)

        print("\n[Artifacts Successfully Created]")
        print(f"  * Cleaned Data:      {cleaned_csv_path}")
        print(f"  * RFM Features:      {saved_rfm_path}")
        print(f"  * Segmented Output:  {segmented_csv_path}")
        print(f"  * Trained Model:     {saved_artifacts['model_path']}")
        print(f"  * StandardScaler:    {saved_artifacts['scaler_path']}")
        print(f"  * Metadata JSON:     {saved_artifacts['metadata_path']}")
        print(f"\nPipeline finished successfully in {total_duration:.2f} seconds!")
        print("\n" + "-" * 80)
        print("To launch the CustomerIQ interactive Streamlit dashboard, run:")
        print("  streamlit run app/streamlit_app.py")
        print("-" * 80 + "\n")

        return pipeline_metadata

if __name__ == "__main__":
    args = parse_args()
    reuse_clean = not args.force_raw and args.skip_raw_if_cleaned
    run_pipeline(
        k=args.k,
        raw_path=args.raw_path,
        eval_k=args.eval_k,
        reuse_cleaned=reuse_clean,
        nrows=args.nrows,
    )
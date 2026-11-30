"""
CustomerIQ - K-Means Clustering & Model Persistence Module Handles:
- Finding optimal k (Elbow method & Silhoutte analysis)
- Training K-Means models
- Profiling customer clusters
- Mapping clusters to actionable business personas
- Joblib model and scaler persistence
- Inference for new customer data
"""

import json
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any, List
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from ..data.loader import get_project_root

logger = logging.getLogger(__name__)

def get_models_dir() -> Path:
    """Returns the models directory path (CustomerIQ/models)."""
    return get_project_root() / "models"

def find_optimal_k(
    X_scaled: np.ndarray,
    k_range: Union[range, List[int]] = range(2, 9),
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates K-Means clustering across a range of k values using
    Inertia (Elbow method) and Silhouette Score.

    Parameters:
        X_scaled: Scaled feature array.
        k_range: Range of k values to evaluate.
        random_state: Random state for reproductibility.
    
    Returns:
        Dict containing k values, inetrias, silhouette scores, and recommended k. 
    """
    k_list = list(k_range)
    inertias: List[float] = []
    silhouette_scores: List[float] = []

    logger.info(f"Evaluating optimal k across range: {k_list}...")
    for k in k_list:
        kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = kmeans.fit_predict(X_scaled)
        inertia = float(kmeans.inertia_)
        sil_score = float(silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled))))

        inertias.append(inertia)
        silhouette_scores.append(sil_score)
        logger.info(f"k=={k} -> Inertia: {inertia:.2f}, Silhouette Score: {sil_score:.4f}")

    best_k_idx = int(np.argmax(silhouette_scores))
    recommended_k = k_list[best_k_idx]

    return {
        "k_values": k_list,
        "inertias": inertias,
        "silhouette_scores": silhouette_scores,
        "recommended_k_silhouette": recommended_k,
    }

def train_kmeans(
    X_scaled: np.ndarray,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[KMeans, np.ndarray]:
    """
    Profiles clusters by computing summary statistics (mean, median, min, max, count)
    for Recency, Frequency and Monetary metrics.

    Parameters:
        rfm_df: RFM dataframe (with Recency, Frequency, Monetary columns).
        labels: Array of cluster assignments.
    
    Returns:
        Tuple of (rfm_with_clusters_df, cluster_profile_summary_df)
    """
    logger.info(f"Training K-Means with k={n_clusters} (random_state={random_state})...")
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = float(silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled))))
    logger.info(f"Model fitted successfully. Silhouette Score: {sil_score:.4f}")
    return  kmeans, labels

def profile_clusters(
    rfm_df: pd.DataFrame,
    labels: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Profiles clusters by computing summary statistics (mean, median, min, max, count)
    for Recency, Frequency, and Monetary metrics.

    Parmeters:
        rfm_df: RFM dataframe (with Recency, Frequency, Monetary columns).
        labels: Array of cluster assignments.
    
    Returns:
        Tuple of (rfm_with_clusters_df, cluster_profile_summary_df)
    """
    df = rfm_df.copy()
    df["Cluster"] = labels

    total_customers = len(df)
    total_revenue = df["Monetary"].sum()

    profile_records = []
    for cluster_id in sorted(df["Cluster"].unique()):
        cluster_data = df[df["Cluster"] == cluster_id]
        count = len(cluster_data)
        pct_customers = round((count / total_customers) * 100, 2)
        cluster_revenue = cluster_data["Monetary"].sum()
        pct_revenue = round((cluster_revenue / total_revenue) * 100, 2) if total_revenue > 0 else 0.0

        profile_records.append({
            "Cluster": int(cluster_id),
            "Customer_Count": count,
            "Pct_Customers": pct_customers,
            "Total_Revenue": round(cluster_revenue, 2),
            "Pct_Revenue": pct_revenue,
            "Recency_Mean": round(float(cluster_data["Recency"].mean()), 1),
            "Recency_Median": float(cluster_data["Recency"].median()),
            "Frequency_Mean": round(cluster_data["Frequency"].mean(), 1),
            "Frequency_Median": float(cluster_data["Frequency"].median()),
            "Monetary_Mean": round(cluster_data["Monetary"].mean(), 2),
            "Monetary_Median": float(cluster_data["Monetary"].median()), 
        })

    profile_df = pd.DataFrame(profile_records)
    return df, profile_df

def assign_cluster_personas(
    cluster_profile_df: pd.DataFrame,
    rfm_with_clusters_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """
    Assigns intuitive marketing personas and actionable business strategies to each cluster based on its RFM characteristics.

    Returns:
        Tuple of (segmented_customers_df, enhanced_profile_df, persona_metadata_dict)
    """
    profiles = cluster_profile_df.copy()

    profiles["R_Rank"] = profiles["Recency_Mean"].rank(ascending=False)
    profiles["F_Rank"] = profiles["Frequency_Mean"].rank(ascending=True)
    profiles["M_Rank"] = profiles["Monetary_Mean"].rank(ascending=True)
    profiles["Composite_Rank"] = profiles["R_Rank"] + profiles["F_Rank"] * 1.5 * profiles["M_Rank"]

    profiles = profiles.sort_values(by="Composite_Rank", ascending=False).reset_index(drop=True)
    num_clusters = len(profiles)

    persona_pool = [
        {
            "name": "Champions / VIPs",
            "desc": "High spenders who buy frequently and visited very recently. Your most valuable assets.",
            "action": "Reward loyalty with VIP perks, early access to new lines, exclusive offers, and dedicated services.",
            "color": "#10B981",
        },
        {
            "name": "Loyal Customers",
            "desc": "Regular shoppers with consistent repeat purchase and solid monetary.",
            "action": "Upsell premium offering, cross-sell related categories, and enroll into tiered loyalty rewards.",
            "color": "#3B82F6",
        },
        {
            "name": "Potential / Promising",
            "desc": "Recent shoppers with moderate spend and low/medium frequency. High upside potential.",
            "action": "Nurture with personalised onboarding, product recommendations, and time-sensitive welcome back incentives.",
            "color": "#F59E0B",
        },
        {
            "name": "At Risk / Inactive",
            "desc": "Purchased long ago with low frequency and low spend. At danger of total churn.",
            "action": "Win-back email campaigns with steep clearance discounts or reactivation surveys to learn why they left.",
            "color": "#EF4444",
        },
        {
            "name": "Hibernating Shoppers",
            "desc": "Infrequent past buyers who haven't shopped in a long duration.",
            "action": "Automated remarking sequences with popular low-barrier entry items or seasonal gift reminders.",
            "color": "#8B5CF6",
        },
    ]

    persona_map: Dict[int, Dict[str, Any]] = {}
    for idx, row in profiles.iterrows():
        cluster_id = int(row["Cluster"])
        if idx < len(persona_pool) - 1 and idx < num_clusters - 1:
            persona_info = persona_pool[idx]
        else:
            persona_info = persona_pool[3] if num_clusters <= 4 else persona_pool[min(idx, len(persona_pool) - 1)]

        persona_map[cluster_id] = persona_info

    rfm_segmented = rfm_with_clusters_df.copy()
    rfm_segmented["Persona"] = rfm_segmented["Cluster"].map(lambda c: persona_map[c]["name"])
    rfm_segmented["Marketing_Action"] = rfm_segmented["Cluster"].map(lambda c: persona_map[c]["action"])

    cluster_profile_enhanced = cluster_profile_df.copy()
    cluster_profile_enhanced["Persona"] = cluster_profile_enhanced["Cluster"].map(lambda c: persona_map[c]["name"])
    cluster_profile_enhanced["Description"] = cluster_profile_enhanced["Cluster"].map(lambda c: persona_map[c]["desc"])
    cluster_profile_enhanced["Strategy"] = cluster_profile_enhanced["Cluster"].map(lambda c: persona_map[c]["action"])
    cluster_profile_enhanced["Color"] = cluster_profile_enhanced["Cluster"].map(lambda c: persona_map[c]["color"])

    return rfm_segmented, cluster_profile_enhanced, persona_map

def save_model_and_artifacts(
    model: KMeans,
    scaler: StandardScaler,
    metadata: Optional[Dict[str, Any]] = None,
    models_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    target_dir = Path(models_dir) if models_dir else get_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / "kmeans_model.joblib"
    scaler_path = target_dir / "scaler.joblib"
    meta_path = target_dir / "pipeline_metadata.json"

    logger.info(f"Saving KMeans model to: {model_path}...")
    joblib.dump(model, model_path)

    logger.info(f"Saving StandardScaler to: {scaler_path}...")
    joblib.dump(scaler, scaler_path)

    if metadata is not None:
        logger.info(f"Saving metadata to: {meta_path}...")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4, default=str)

    return {
        "model_path": model_path,
        "scaler_path": scaler_path,
        "metadata_path": meta_path,
    }

def load_model_and_artifacts(
    models_dir: Optional[Union[str, Path]] = None,
) -> Tuple[KMeans, StandardScaler, Dict[str, Any]]:
    """Loads saved model, scaler, and metadata."""
    target_dir = Path(models_dir) if models_dir else get_models_dir()

    model_path = target_dir / "kmeans_model.joblib"
    scaler_path = target_dir / "scaler.joblib"
    meta_path = target_dir / "pipeline_metadata.json"

    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Model or Scaler not found in {target_dir}.\n"
            f"Please run `python main.py` first to train and persist models."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    metadata: Dict[str, Any] = {}
    if meta_path.exists():
        with open(meta_path, "r") as f:
            metadata = json.load(f)

    return model, scaler, metadata

def predict_customer(
    recency: float,
    frequency: float,
    monetary: float,
    model: KMeans,
    scaler: StandardScaler,
    persona_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Predict customer segment and persona for an individual customer."""
    raw_vals = np.array([[max(0.0, float(recency)), max(0.0, float(frequency)), max(0.0, float(monetary))]])
    log_vals = np.log1p(raw_vals)

    if hasattr(scaler, "feature_names_in_"):
        log_input = pd.DataFrame(log_vals, columns=scaler.feature_names_in_)
    else:
        log_input = log_vals

    scaled_vals = scaler.transform(log_input)
    cluster_id = int(model.predict(scaled_vals)[0])

    result: Dict[str, Any] = {
        "cluster_id": cluster_id,
        "raw_rfm": {"Recency": recency, "Frequency": frequency, "Monetary": monetary},
        "log_rfm": {
            "Recency_log": float(log_vals[0][0]),
            "Frequency_log": float(log_vals[0][1]),
            "Monetary_log": float(log_vals[0][2]),
        },
        "scaled_rfm": {
            "Recency_scaled": float(scaled_vals[0][0]),
            "Frequency_scaled": float(scaled_vals[0][1]),
            "Monetary_scaled": float(scaled_vals[0][2]),
        },
    }

    if persona_map:
        p_info = persona_map.get(cluster_id) or persona_map.get(str(cluster_id))
        if p_info:
            result["persona"] = p_info.get("name", f"Cluster {cluster_id}")
            result["description"] = p_info.get("desc", "")
            result["recommended_strategy"] = p_info.get("action", "")
            result["color"] = p_info.get("color", "#4F46E5")
        else:
            result["persona"] = f"Cluster {cluster_id}"
            result["description"] = "Custom customer segment"
            result["recommended_strategy"] = "Analyze customer engagement history."
            result["color"] = "#4F46E5"
    else:
        result["persona"] = f"Cluster {cluster_id}"
        result["description"] = "Custom customer segment"
        result["recommended_strategy"] = "Analyze customer engagement history."
        result["color"] = "#4F46E5"

    return result

if __name__ == "__main__":
    np.random.seed(42)
    synthetic_scaled = np.random.randn(100, 3)
    mock_rfm = pd.DataFrame({
        "Recency": np.random.randint(1, 365, 100),
        "Frequency": np.random.randint(1, 30, 100),
        "Monetary":  np.random.uniform(50, 5000, 100),
    })

    model, labels = train_kmeans(synthetic_scaled, n_clusters=4)
    rfm_clustered, profile_df = profile_clusters(mock_rfm, labels)
    segmented, enhanced, p_map = assign_cluster_personas(profile_df, rfm_clustered)

    print("\nCluster Profiles Summary:")
    print(enhanced[["Cluster", "Persona", "Customer_Count", "Pct_Customers", "Total_Revenue", "Pct_Revenue"]])
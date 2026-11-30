"""
CustomerIQ - Interactive Streamlit Dashboard
Matches the Figma UI design combining Sales Overview, RFM & Clusters,
Customer Explorer & CRM Export, and Live Customer Persona Predictor.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

# Ensure project root is in Python path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import get_data_dir
from src.models.kmeans import load_model_and_artifacts, predict_customer

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & DESIGN SYSTEM STYLING (Matches Figma Tokens)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CustomerIQ | Retail Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PERSONA_STYLES: Dict[str, Dict[str, str]] = {
    "Champions / VIPs": {"color": "#10B981", "bg": "#ECFDF5", "text": "#065F46"},
    "Loyal Customers": {"color": "#3B82F6", "bg": "#EFF6FF", "text": "#1E40AF"},
    "Potential / Promising": {"color": "#F59E0B", "bg": "#FFFBEB", "text": "#92400E"},
    "At Risk / Inactive": {"color": "#EF4444", "bg": "#FEF2F2", "text": "#991B1B"},
}

st.markdown(
    """
    <style>
    html, body, .stApp {
        background-color: #F8FAFC;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        overscroll-behavior-x: contain;
    }
    header[data-testid="stHeader"] {
        background-color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #0F172A !important;
    }
    .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3 {
        color: #0F172A;
    }
    .stApp div[data-testid="stCaptionContainer"] p {
        color: #64748B !important;
    }
    .dash-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        line-height: 1.2;
    }
    .dash-subtitle {
        font-size: 0.85rem;
        color: #64748B;
        margin-top: 2px;
        margin-bottom: 16px;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.7rem;
        font-weight: 700;
        color: #64748B;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 4px;
    }
    .kpi-sub {
        font-size: 0.75rem;
        font-weight: 600;
    }
    .persona-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 14px;
    }
    .persona-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.95rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 6px;
    }
    .persona-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }
    .persona-count {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 4px;
    }
    .persona-rfm {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748B;
        margin-bottom: 10px;
    }
    .persona-tip {
        border-radius: 8px;
        padding: 8px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        margin-bottom: 12px;
        border-bottom: none !important;
    }
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    .stTabs button[data-baseweb="tab"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        color: #475569 !important;
        overflow: hidden !important;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stTabs button[data-baseweb="tab"] p {
        color: #475569 !important;
        background-color: transparent !important;
    }
    .stTabs button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
        border-radius: 10px !important;
    }
    .stTabs button[data-baseweb="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
        background-color: transparent !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. CACHED DATA & MODEL LOADING (Local + Cloud .gz Compatible)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading CustomerIQ segmentation data...")
def load_dashboard_data() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    data_dir = get_data_dir()
    segments_path = data_dir / "processed" / "customer_segments.csv"
    cleaned_path = data_dir / "processed" / "cleaned_retail.csv"
    cleaned_gz_path = data_dir / "processed" / "cleaned_retail.csv.gz"

    if not segments_path.exists():
        return None, None

    segments_df = pd.read_csv(segments_path)

    cleaned_df: Optional[pd.DataFrame] = None
    needed_cols = ["CustomerID", "InvoiceNo", "InvoiceDate", "Description", "Quantity", "Country", "TotalPrice"]
    if cleaned_path.exists():
        cleaned_df = pd.read_csv(cleaned_path, usecols=needed_cols)
    elif cleaned_gz_path.exists():
        cleaned_df = pd.read_csv(cleaned_gz_path, usecols=needed_cols, compression="gzip")

    if cleaned_df is not None:
        cleaned_df["InvoiceDate"] = pd.to_datetime(cleaned_df["InvoiceDate"])

    return segments_df, cleaned_df


@st.cache_resource(show_spinner="Loading K-Means model & scaler...")
def load_ml_bundle() -> Tuple[Any, Any, Dict[str, Any]]:
    return load_model_and_artifacts()


segments_df, cleaned_df = load_dashboard_data()

if segments_df is None:
    st.error("Processed customer segments not found!")
    st.info("Please run `python main.py` from the CustomerIQ folder first.")
    st.stop()

model, scaler, metadata = load_ml_bundle()


# -----------------------------------------------------------------------------
# 3. SIDEBAR CONTROLS (Matches Figma Sidebar)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:14px;">
            <div style="background:#2563EB; width:40px; height:40px; border-radius:10px;
                        display:flex; align-items:center; justify-content:center; font-size:20px;">
                🛍️
            </div>
            <div>
                <div style="font-size:1.15rem; font-weight:700; color:#0F172A; line-height:1.1;">CustomerIQ</div>
                <div style="font-size:0.75rem; color:#64748B; font-weight:500;">RFM & K-Means Engine</div>
            </div>
        </div>
        <hr style="margin:0 0 14px 0; border-color:#E2E8F0;">
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**FILTERS**")

    all_countries = sorted(segments_df["Country"].dropna().unique().tolist())
    selected_country = st.selectbox(
        "Country",
        options=[f"All Countries ({len(all_countries)})"] + all_countries,
        index=0,
    )

    st.markdown(
        "<div style='font-size:0.85rem; font-weight:600; color:#475569; margin-top:8px;'>Customer Persona</div>",
        unsafe_allow_html=True,
    )
    persona_order = [
        ("Champions / VIPs", "🟢"),
        ("Loyal Customers", "🔵"),
        ("Potential / Promising", "🟡"),
        ("At Risk / Inactive", "🔴"),
    ]
    selected_personas: List[str] = []
    for p_name, icon in persona_order:
        if p_name in segments_df["Persona"].values:
            if st.checkbox(f"{icon} {p_name}", value=True, key=f"chk_{p_name}"):
                selected_personas.append(p_name)

    p98_spend = float(np.percentile(segments_df["Monetary"], 98))
    max_slider = max(100.0, round(p98_spend, -2))
    spend_range = st.slider(
        "Spend Range ($)",
        min_value=0.0,
        max_value=max_slider,
        value=(0.0, max_slider),
        step=100.0,
        help="Filter customers by Monetary spend (slide all the way right to include top VIP outliers).",
    )
    include_top_outliers = spend_range[1] >= max_slider

    st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="background:#F1F5F9; border-radius:10px; padding:12px;">
            <div style="font-size:0.68rem; font-weight:700; color:#64748B;">ACTIVE MODEL</div>
            <div style="font-size:0.82rem; font-weight:600; color:#0F172A; margin-top:2px;">
                K-Means (k = {metadata.get('n_clusters', 4)}) • {len(segments_df):,} Users
            </div>
            <div style="font-size:0.72rem; color:#475569;">UCI Online Retail I & II</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# APPLY SIDEBAR FILTERS
# -----------------------------------------------------------------------------
filtered_seg = segments_df.copy()
if not selected_country.startswith("All Countries"):
    filtered_seg = filtered_seg[filtered_seg["Country"] == selected_country]

if selected_personas:
    filtered_seg = filtered_seg[filtered_seg["Persona"].isin(selected_personas)]
else:
    filtered_seg = filtered_seg.iloc[0:0]

if include_top_outliers:
    filtered_seg = filtered_seg[filtered_seg["Monetary"] >= spend_range[0]]
else:
    filtered_seg = filtered_seg[
        (filtered_seg["Monetary"] >= spend_range[0]) & (filtered_seg["Monetary"] <= spend_range[1])
    ]

if cleaned_df is not None:
    valid_ids = set(filtered_seg["CustomerID"].tolist())
    filtered_tx: Optional[pd.DataFrame] = cleaned_df[cleaned_df["CustomerID"].isin(valid_ids)]
else:
    filtered_tx = None


# -----------------------------------------------------------------------------
# 4. HEADER & 5 KPI CARDS (Matches Figma Top Row)
# -----------------------------------------------------------------------------
st.markdown("<div class='dash-title'>Retail Customer Segmentation</div>", unsafe_allow_html=True)
st.markdown("<div class='dash-subtitle'>Dec 2009 – Dec 2011 • RFM Behavioral Analytics</div>", unsafe_allow_html=True)

total_rev = float(filtered_seg["Monetary"].sum())
total_cust = len(filtered_seg)
total_orders = int(filtered_seg["Frequency"].sum())
aov = (total_rev / total_orders) if total_orders > 0 else 0.0
avg_recency = float(filtered_seg["Recency"].mean()) if total_cust > 0 else 0.0

rev_display = f"${total_rev / 1e6:,.2f}M" if total_rev >= 1e6 else f"${total_rev:,.0f}"

k1, k2, k3, k4, k5 = st.columns(5)
kpi_specs = [
    (k1, "TOTAL REVENUE", rev_display, "2-Year UCI Total", "#10B981"),
    (k2, "TOTAL CUSTOMERS", f"{total_cust:,}", "Active Customer IDs", "#3B82F6"),
    (k3, "TOTAL ORDERS", f"{total_orders:,}", "Unique Invoices", "#2563EB"),
    (k4, "AVG ORDER VALUE", f"${aov:,.2f}", "Per Transaction", "#F59E0B"),
    (k5, "AVG RECENCY", f"{avg_recency:.0f} days", "Mean Since Purchase", "#475569"),
]
for col, label, val, sub, sub_color in kpi_specs:
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-sub" style="color:{sub_color};">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 5. FOUR MAIN TABS (Matching the 4 Figma Screens)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Sales Overview",
    "RFM & Clusters",
    "Customer Explorer",
    "Live Predictor",
])

components.html(
    """
    <script>
    (function() {
        const doc = window.parent.document;
        if (doc.__ciqSwipeBound) return;
        doc.__ciqSwipeBound = true;

        let lastSwitch = 0;
        let accumX = 0;
        let resetTimer = null;

        function switchTab(dir) {
            const tabs = Array.from(doc.querySelectorAll('.stTabs button[data-baseweb="tab"]'));
            if (!tabs.length) return;
            const activeIdx = tabs.findIndex(t => t.getAttribute('aria-selected') === 'true');
            if (activeIdx === -1) return;
            const nextIdx = Math.max(0, Math.min(tabs.length - 1, activeIdx + dir));
            if (nextIdx !== activeIdx) {
                tabs[nextIdx].click();
                lastSwitch = Date.now();
            }
        }

        doc.addEventListener('wheel', function(e) {
            if (e.target && e.target.closest && e.target.closest('[data-testid="stDataFrame"], [role="grid"], [role="slider"], .stDataFrame')) {
                return;
            }
            if (Math.abs(e.deltaX) <= Math.abs(e.deltaY) * 1.3) return;
            if (Date.now() - lastSwitch < 550) return;

            accumX += e.deltaX;
            clearTimeout(resetTimer);
            resetTimer = setTimeout(() => { accumX = 0; }, 160);

            if (Math.abs(accumX) >= 45) {
                const dir = accumX > 0 ? 1 : -1;
                accumX = 0;
                switchTab(dir);
            }
        }, { passive: true });
    })();
    </script>
    """,
    height=0,
)


# =============================================================================
# SCREEN 1: SALES OVERVIEW (Member 2 Trend/Products + Member 1 Donut/Countries)
# =============================================================================
with tab1:
    if total_cust == 0:
        st.warning("No customers match the current filter selection. Enable at least one persona in the sidebar.")
    else:
        r1_left, r1_right = st.columns([6, 4])

        with r1_left:
            with st.container(border=True):
                st.markdown("**Monthly Revenue Trend**")
                st.caption("Total monthly store revenue ($ USD)")
                if filtered_tx is not None and len(filtered_tx) > 0:
                    monthly = (
                        filtered_tx.set_index("InvoiceDate")
                        .resample("ME")["TotalPrice"]
                        .sum()
                        .reset_index()
                    )
                    fig, ax = plt.subplots(figsize=(7.5, 3.6))
                    ax.plot(monthly["InvoiceDate"], monthly["TotalPrice"], color="#2563EB", linewidth=2.5, marker="o", markersize=4)
                    ax.fill_between(monthly["InvoiceDate"], monthly["TotalPrice"], color="#2563EB", alpha=0.10)
                    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M" if x >= 1e6 else f"${x/1e3:.0f}K"))
                    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
                    ax.tick_params(colors="#64748B", labelsize=8.5)
                    sns.despine()
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("Transaction file unavailable for monthly breakdown.")

        with r1_right:
            with st.container(border=True):
                st.markdown("**Customer Segment Share**")
                st.caption(f"Distribution of {total_cust:,} segmented buyers")

                seg_counts = filtered_seg["Persona"].value_counts()
                labels = seg_counts.index.tolist()
                sizes = seg_counts.values.tolist()
                colors = [PERSONA_STYLES.get(l, {}).get("color", "#64748B") for l in labels]

                fig, ax = plt.subplots(figsize=(5.2, 3.6))
                wedges = ax.pie(
                    sizes,
                    colors=colors,
                    startangle=90,
                    wedgeprops=dict(width=0.36, edgecolor="#FFFFFF", linewidth=2),
                )[0]
                ax.text(0, 0.08, f"{total_cust:,}", ha="center", va="center", fontsize=17, fontweight="bold", color="#0F172A")
                ax.text(0, -0.16, "Customers", ha="center", va="center", fontsize=9.5, color="#64748B")

                legend_labels = [f"{l}: {s/sum(sizes)*100:.1f}% ({s:,})" for l, s in zip(labels, sizes)]
                ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False, fontsize=8.5)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        r2_left, r2_right = st.columns(2)

        with r2_left:
            with st.container(border=True):
                st.markdown("**Top 10 Countries by Revenue**")
                st.caption("Revenue contribution across key markets")
                top_countries = (
                    filtered_seg.groupby("Country")["Monetary"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(10)
                    .sort_values(ascending=True)
                )
                fig, ax = plt.subplots(figsize=(6.5, 3.6))
                bars = ax.barh(top_countries.index, top_countries.values, color="#2563EB", height=0.62)
                for bar in bars:
                    w = bar.get_width()
                    lbl = f" ${w/1e6:.1f}M" if w >= 1e6 else f" ${w/1e3:.0f}K"
                    ax.text(w, bar.get_y() + bar.get_height()/2, lbl, va="center", fontsize=8, color="#475569")
                ax.set_xlim(0, top_countries.max() * 1.18 if len(top_countries) > 0 else 1)
                ax.xaxis.set_visible(False)
                ax.tick_params(axis="y", colors="#334155", labelsize=8.5)
                sns.despine(left=True, bottom=True)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with r2_right:
            with st.container(border=True):
                st.markdown("**Top Selling Products**")
                st.caption("Best-performing SKUs by total units sold")
                if filtered_tx is not None and len(filtered_tx) > 0:
                    top_prod = (
                        filtered_tx.groupby("Description")["Quantity"]
                        .sum()
                        .sort_values(ascending=False)
                        .head(8)
                        .sort_values(ascending=True)
                    )
                    short_names = [n[:26] + "..." if len(n) > 26 else n for n in top_prod.index]
                    fig, ax = plt.subplots(figsize=(6.5, 3.6))
                    bars = ax.barh(short_names, top_prod.values, color="#10B981", height=0.6)
                    for bar in bars:
                        w = bar.get_width()
                        lbl = f" {w/1e3:.1f}K" if w >= 1e3 else f" {w:.0f}"
                        ax.text(w, bar.get_y() + bar.get_height()/2, lbl, va="center", fontsize=8, color="#475569")
                    ax.set_xlim(0, top_prod.max() * 1.18 if len(top_prod) > 0 else 1)
                    ax.xaxis.set_visible(False)
                    ax.tick_params(axis="y", colors="#334155", labelsize=8)
                    sns.despine(left=True, bottom=True)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)


# =============================================================================
# SCREEN 2: RFM & CLUSTERS (3-Col Histograms + 2x2 Personas + Scatter Plot)
# =============================================================================
with tab2:
    if total_cust == 0:
        st.warning("No customers match the current filter selection.")
    else:
        h1, h2, h3 = st.columns(3)
        hist_specs = [
            (h1, "Recency Distribution", "Days since last order", filtered_seg["Recency"], "#3B82F6"),
            (h2, "Frequency Distribution", "Orders per customer (98th %ile cap)", filtered_seg["Frequency"].clip(upper=filtered_seg["Frequency"].quantile(0.98)), "#10B981"),
            (h3, "Monetary Distribution", "Total spend $ (95th %ile cap)", filtered_seg["Monetary"].clip(upper=filtered_seg["Monetary"].quantile(0.95)), "#F59E0B"),
        ]
        for col, title, cap, series, color in hist_specs:
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(cap)
                    fig, ax = plt.subplots(figsize=(4.5, 2.5))
                    sns.histplot(series, bins=18, color=color, edgecolor="#FFFFFF", ax=ax)
                    ax.set_xlabel("")
                    ax.set_ylabel("")
                    ax.tick_params(colors="#64748B", labelsize=8)
                    sns.despine()
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        c_left, c_right = st.columns([55, 45])

        with c_left:
            st.markdown("**Customer Clusters & Personas (2×2 Playbook)**")
            profiles = metadata.get("cluster_profiles", [])
            order_rank = {"Champions / VIPs": 0, "Loyal Customers": 1, "Potential / Promising": 2, "At Risk / Inactive": 3}
            profiles_sorted = sorted(profiles, key=lambda x: order_rank.get(x.get("Persona", ""), 99))

            for row_start in range(0, len(profiles_sorted), 2):
                p_cols = st.columns(2)
                for offset in range(2):
                    if row_start + offset < len(profiles_sorted):
                        p = profiles_sorted[row_start + offset]
                        p_name = p.get("Persona", "Segment")
                        style = PERSONA_STYLES.get(p_name, {"color": "#64748B", "bg": "#F1F5F9", "text": "#0F172A"})
                        rev_val = p.get("Total_Revenue", 0)
                        rev_str = f"${rev_val/1e6:.2f}M" if rev_val >= 1e6 else f"${rev_val/1e3:.0f}K"
                        with p_cols[offset]:
                            st.markdown(
                                f"""
                                <div class="persona-card">
                                    <div class="persona-header">
                                        <span class="persona-dot" style="background:{style['color']};"></span>
                                        {p_name}
                                    </div>
                                    <div class="persona-count">{p.get('Customer_Count', 0):,} customers ({p.get('Pct_Customers', 0)}%)</div>
                                    <div class="persona-rfm">
                                        Rev: {rev_str} ({p.get('Pct_Revenue', 0)}%) • R: {p.get('Recency_Mean', 0):.0f}d • F: {p.get('Frequency_Mean', 0):.1f}
                                    </div>
                                    <div class="persona-tip" style="background:{style['bg']}; color:{style['text']};">
                                        → {p.get('Strategy', '')}
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

        with c_right:
            with st.container(border=True):
                st.markdown("**K-Means Cluster Map**")
                st.caption("Recency (Days) vs. Monetary Spend ($ Log Scale)")

                fig, ax = plt.subplots(figsize=(5.8, 4.35))
                palette = {k: v["color"] for k, v in PERSONA_STYLES.items()}
                sns.scatterplot(
                    data=filtered_seg,
                    x="Recency",
                    y="Monetary",
                    hue="Persona",
                    palette=palette,
                    alpha=0.55,
                    s=24,
                    edgecolor=None,
                    ax=ax,
                )
                ax.set_yscale("log")
                ax.set_xlabel("Recency (Days Since Last Order)", fontsize=8.5, color="#475569")
                ax.set_ylabel("Monetary Spend ($ Log Scale)", fontsize=8.5, color="#475569")
                ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
                ax.tick_params(colors="#64748B", labelsize=8)
                ax.legend(title="", frameon=False, fontsize=7.5, loc="upper right")
                sns.despine()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                eval_res = metadata.get("eval_results")
                if eval_res and "k_values" in eval_res:
                    with st.expander("📐 View Elbow & Silhouette Diagnostics"):
                        fig_d, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.4))
                        ax1.plot(eval_res["k_values"], eval_res["inertias"], marker="o", color="#2563EB")
                        ax1.set_title("Elbow (Inertia)", fontsize=9, fontweight="bold")
                        ax1.set_xlabel("k", fontsize=8)
                        ax2.plot(eval_res["k_values"], eval_res["silhouette_scores"], marker="s", color="#10B981")
                        ax2.set_title("Silhouette Score", fontsize=9, fontweight="bold")
                        ax2.set_xlabel("k", fontsize=8)
                        sns.despine()
                        plt.tight_layout()
                        st.pyplot(fig_d)
                        plt.close(fig_d)


# =============================================================================
# SCREEN 3: CUSTOMER EXPLORER & CRM EXPORT (Member 2 Page 2 Top)
# =============================================================================
with tab3:
    with st.container(border=True):
        top_l, top_m, top_r = st.columns([4, 3, 3])
        with top_l:
            search_query = st.text_input(
                "Search Customer ID",
                placeholder="🔍 Search by Customer ID (e.g. 12346)...",
                label_visibility="collapsed",
            )

        table_df = filtered_seg.copy()
        if search_query.strip():
            try:
                cid = int(search_query.strip())
                table_df = table_df[table_df["CustomerID"] == cid]
            except ValueError:
                st.warning("Please enter a numeric Customer ID.")

        with top_m:
            st.markdown(
                f"<div style='padding-top:10px; font-weight:600; color:#475569;'>Showing {len(table_df):,} customers</div>",
                unsafe_allow_html=True,
            )

        cols_to_show = ["CustomerID", "Persona", "Recency", "Frequency", "Monetary", "Country", "Marketing_Action"]
        available_cols = [c for c in cols_to_show if c in table_df.columns]
        csv_data = table_df[available_cols].to_csv(index=False).encode("utf-8")

        with top_r:
            st.download_button(
                label="📥 Download Filtered Customers as CSV",
                data=csv_data,
                file_name="customeriq_filtered_customers.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

        st.dataframe(
            table_df[available_cols],
            use_container_width=True,
            hide_index=True,
            height=460,
            column_config={
                "CustomerID": st.column_config.NumberColumn("Customer ID", format="%d"),
                "Persona": st.column_config.TextColumn("Persona"),
                "Recency": st.column_config.NumberColumn("Recency", format="%d days"),
                "Frequency": st.column_config.NumberColumn("Frequency", format="%d orders"),
                "Monetary": st.column_config.NumberColumn("Spend ($)", format="$%.2f"),
                "Country": st.column_config.TextColumn("Country"),
                "Marketing_Action": st.column_config.TextColumn("Recommended Action"),
            },
        )


# =============================================================================
# SCREEN 4: LIVE CUSTOMER PREDICTOR (Member 2 Page 2 Bottom)
# =============================================================================
with tab4:
    p_left, p_right = st.columns([45, 55])

    with p_left:
        with st.container(border=True):
            st.markdown("### Enter Customer Details")
            st.caption("Simulate RFM inputs to classify a customer in real time.")

            in_recency = st.number_input("Recency (days since last order)", min_value=0, max_value=1500, value=45)
            in_frequency = st.number_input("Frequency (total orders placed)", min_value=1, max_value=1000, value=6)
            in_monetary = st.number_input("Monetary Spend ($ USD)", min_value=1.0, max_value=500000.0, value=2450.0, step=50.0)

            st.button("⚡ Predict Segment", type="primary", use_container_width=True)

    with p_right:
        with st.container(border=True):
            st.markdown("### Prediction Result & Marketing Playbook")

            persona_map = metadata.get("persona_map", {})
            pred = predict_customer(
                recency=in_recency,
                frequency=in_frequency,
                monetary=in_monetary,
                model=model,
                scaler=scaler,
                persona_map=persona_map,
            )

            p_name = pred.get("persona", "Unknown")
            p_style = PERSONA_STYLES.get(p_name, {"color": pred.get("color", "#2563EB"), "bg": "#EFF6FF", "text": "#1E3A8A"})
            c_id = pred.get("cluster_id")
            cluster_avg: Dict[str, Any] = next((c for c in metadata.get("cluster_profiles", []) if c.get("Cluster") == c_id), {})

            st.markdown(
                f"""
                <div style="background:{p_style['color']}; border-radius:12px; padding:22px 24px; color:#FFFFFF; margin-bottom:16px;">
                    <span style="background:rgba(255,255,255,0.22); padding:4px 12px; border-radius:999px; font-size:0.72rem; font-weight:700;">
                        CLUSTER {c_id} • PREDICTED SEGMENT
                    </span>
                    <div style="font-size:1.7rem; font-weight:700; margin:10px 0 4px 0;">{p_name}</div>
                    <div style="font-size:0.88rem; opacity:0.95;">{pred.get('description', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            cm1, cm2, cm3 = st.columns(3)
            comparisons = [
                (cm1, "INPUT RECENCY", f"{in_recency} days", f"Cluster avg: {cluster_avg.get('Recency_Mean', 0):.0f}d"),
                (cm2, "INPUT FREQUENCY", f"{in_frequency} orders", f"Cluster avg: {cluster_avg.get('Frequency_Mean', 0):.1f}"),
                (cm3, "INPUT SPEND", f"${in_monetary:,.0f}", f"Cluster avg: ${cluster_avg.get('Monetary_Mean', 0):,.0f}"),
            ]
            for col, lbl, val, avg_lbl in comparisons:
                with col:
                    st.markdown(
                        f"""
                        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:12px 14px;">
                            <div style="font-size:0.65rem; font-weight:700; color:#64748B;">{lbl}</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#0F172A; margin:2px 0;">{val}</div>
                            <div style="font-size:0.72rem; font-weight:600; color:{p_style['color']};">{avg_lbl}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown(
                f"""
                <div style="background:{p_style['bg']}; border:1px solid #E2E8F0; border-radius:10px; padding:16px 18px; margin-top:16px;">
                    <div style="font-size:0.72rem; font-weight:700; color:{p_style['color']}; margin-bottom:4px;">
                        RECOMMENDED MARKETING ACTION
                    </div>
                    <div style="font-size:0.88rem; font-weight:500; color:{p_style['text']};">
                        {pred.get('recommended_strategy', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

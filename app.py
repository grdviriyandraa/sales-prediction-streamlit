"""
UI/UX Klasifikasi Prediksi Sales E-Commerce
Model Terbaik: Linear Regression (R² = 0.4619)
NIM: 187241047
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings("ignore")

#Page Config
st.set_page_config(
    page_title="Prediksi Sales E-Commerce | 187241047",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

#Custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* Dark background with teal accent */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #0a1628 100%);
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #0f3460 0%, #16213e 40%, #0a3d62 100%);
    border: 1px solid #00d4aa33;
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, #00d4aa15 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Sora', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 1rem;
    color: #00d4aa;
    margin: 0 0 1rem 0;
    font-weight: 400;
}
.hero-meta {
    font-size: 0.82rem;
    color: #8899aa;
    font-family: 'JetBrains Mono', monospace;
}
.badge {
    display: inline-block;
    background: #00d4aa22;
    border: 1px solid #00d4aa55;
    color: #00d4aa;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    margin-right: 8px;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #0d1b2a, #16213e);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: #00d4aa55;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00d4aa;
}
.metric-label {
    font-size: 0.8rem;
    color: #8899aa;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Section headers */
.section-header {
    font-family: 'Sora', sans-serif;
    font-size: 1.25rem;
    font-weight: 600;
    color: #e0e8f0;
    border-left: 4px solid #00d4aa;
    padding-left: 12px;
    margin: 1.5rem 0 1rem 0;
}

/* Sidebar styling */
.css-1d391kg, [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #111827 100%);
    border-right: 1px solid #1e3a5f;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label {
    color: #b0c4d8 !important;
    font-size: 0.88rem;
}

/* Prediction result box */
.pred-box {
    background: linear-gradient(135deg, #0a2d1f, #0d3d2d);
    border: 2px solid #00d4aa;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 30px #00d4aa22;
}
.pred-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 3rem;
    font-weight: 700;
    color: #00d4aa;
    display: block;
}
.pred-label {
    color: #a0bcc8;
    font-size: 1rem;
    margin-top: 0.5rem;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Sora', sans-serif !important;
    color: #8899aa !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #00d4aa !important;
    border-bottom-color: #00d4aa !important;
}

/* Dataframe */
.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
}

/* Info boxes */
.stInfo, .stSuccess, .stWarning {
    border-radius: 10px;
}

/* Input widgets text */
.stSelectbox > div, .stSlider > div {
    color: #e0e8f0;
}
</style>
""", unsafe_allow_html=True)

#Data Loading & Model Training 
@st.cache_data
def load_and_train():
    df = pd.read_csv("ecommerce_sales_data.csv")

    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Profit_Margin"] = (df["Profit"] / df["Sales"] * 100).round(2)

    le_cat = LabelEncoder()
    le_reg = LabelEncoder()
    le_prod = LabelEncoder()

    df["Category_enc"] = le_cat.fit_transform(df["Category"])
    df["Region_enc"] = le_reg.fit_transform(df["Region"])
    df["Product_enc"] = le_prod.fit_transform(df["Product Name"])

    features = [
        "Quantity",
        "Category_enc",
        "Region_enc",
        "Product_enc",
        "Month",
        "Quarter",
        "Year",
    ]

    X = df[features].values
    y = df["Sales"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=8),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=100),
    }

    results = []
    trained = {}

    for name, current_model in models.items():
        current_model.fit(X_train, y_train)
        pred = current_model.predict(X_test)
        trained[name] = current_model

        results.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            "R²": round(r2_score(y_test, pred), 4),
        })

    results_df = (
        pd.DataFrame(results)
        .sort_values("R²", ascending=False)
        .reset_index(drop=True)
    )

    best_model = trained["Linear Regression"]
    best_pred = best_model.predict(X_test)

    encoders = {
        "category": le_cat,
        "region": le_reg,
        "product": le_prod,
    }

    categories = df["Category"].unique().tolist()
    regions = df["Region"].unique().tolist()
    products = df["Product Name"].unique().tolist()

    return (
        df,
        X_train,
        X_test,
        y_train,
        y_test,
        best_model,
        best_pred,
        results_df,
        encoders,
        categories,
        regions,
        products,
        features,
    )


df, X_train, X_test, y_train, y_test, model, y_pred, results_df, enc, categories, regions, products, features = load_and_train()

#SIDEBAR
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:2.5rem;'>📊</div>
        <div style='color:#00d4aa; font-size:1rem; font-weight:600; font-family:Sora,sans-serif;'>Sales Predictor</div>
        <div style='color:#556677; font-size:0.75rem; font-family:JetBrains Mono,monospace;'>NIM: 187241047</div>
    </div>
    <hr style='border-color:#1e3a5f; margin: 0.5rem 0 1.5rem 0;'>
    """, unsafe_allow_html=True)

    st.markdown("#### 🎯 Input Prediksi")

    product_sel = st.selectbox("Produk", products)
    category_sel = st.selectbox("Kategori", categories)
    region_sel = st.selectbox("Region", regions)
    quantity_sel = st.slider("Jumlah (Quantity)", min_value=1, max_value=20, value=5)
    month_sel = st.slider("Bulan", min_value=1, max_value=12, value=6, format="%d")
    year_sel = st.selectbox("Tahun", [2022, 2023, 2024, 2025], index=2)
    quarter_sel = ((month_sel - 1) // 3) + 1

    st.markdown(f"""
    <div style='background:#0a1628; border:1px solid #1e3a5f; border-radius:10px;
                padding:10px 14px; margin-top:10px; font-family:JetBrains Mono,monospace; font-size:0.78rem; color:#8899aa;'>
        <b style='color:#00d4aa;'>Auto-detected:</b><br>
        Quarter = Q{quarter_sel}
    </div>
    """, unsafe_allow_html=True)

    predict_btn = st.button("🚀 Prediksi Sekarang", use_container_width=True, type="primary")

    st.markdown("""
    <hr style='border-color:#1e3a5f; margin:1.5rem 0 1rem 0;'>
    <div style='color:#556677; font-size:0.72rem; text-align:center; font-family:JetBrains Mono,monospace;'>
        Tugas Machine Learning TM7<br>Decision Tree Classification<br>
        <span style='color:#00d4aa;'>Model Terbaik: Linear Regression</span>
    </div>
    """, unsafe_allow_html=True)

#HERO BANNER
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">📊 Prediksi Sales E-Commerce</div>
    <div class="hero-subtitle">Sistem Klasifikasi & Regresi dengan Machine Learning</div>
    <div class="hero-meta">
        <span class="badge">NIM: 187241047</span>
        <span class="badge">TM-7</span>
        <span class="badge">Best Model: Linear Regression</span>
        <span class="badge">Dataset: 3.500 records</span>
    </div>
</div>
""", unsafe_allow_html=True)

#TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Prediksi Sales",
    "📈 Evaluasi Model",
    "🔍 Eksplorasi Data",
    "ℹ️ Tentang Program",
])

# TAB 1 — PREDIKSI
with tab1:
    st.markdown('<div class="section-header">Hasil Prediksi Sales</div>', unsafe_allow_html=True)

    # Compute prediction
    cat_enc = enc["category"].transform([category_sel])[0]
    reg_enc = enc["region"].transform([region_sel])[0]
    prod_enc = enc["product"].transform([product_sel])[0]

    sample = np.array([[
        quantity_sel,
        cat_enc,
        reg_enc,
        prod_enc,
        month_sel,
        quarter_sel,
        year_sel,
    ]])

    prediction = model.predict(sample)[0]

    # Sales category
    if prediction < 1000:
        cat_label, cat_color = "🔴 Rendah", "#ff6b6b"
    elif prediction < 3000:
        cat_label, cat_color = "🟡 Menengah", "#ffd166"
    else:
        cat_label, cat_color = "🟢 Tinggi", "#00d4aa"

    col_pred, col_info = st.columns([1, 1])

    with col_pred:
        show_prediction = prediction if predict_btn else prediction

        st.markdown(f"""
        <div class="pred-box">
            <span class="pred-number">Rp {show_prediction:,.0f}</span>
            <div class="pred-label">Estimasi Sales</div>
            <div style='margin-top:1rem;'>
                <span style='background:{cat_color}22; border:1px solid {cat_color}55;
                            color:{cat_color}; border-radius:20px; padding:6px 18px;
                            font-size:0.9rem; font-family:Sora,sans-serif;'>
                    {cat_label}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_info:
        st.markdown('<div class="section-header">Detail Input</div>', unsafe_allow_html=True)

        info_df = pd.DataFrame({
            "Parameter": ["Produk", "Kategori", "Region", "Quantity", "Bulan", "Quarter", "Tahun"],
            "Nilai": [product_sel, category_sel, region_sel, quantity_sel, month_sel, f"Q{quarter_sel}", year_sel],
        })

        st.dataframe(info_df, use_container_width=True, hide_index=True)

        st.info(
            f"💡 Model Linear Regression memprediksi sales sebesar **Rp {prediction:,.0f}** berdasarkan input yang diberikan."
        )

    # Historical comparison chart
    st.markdown('<div class="section-header">Perbandingan Sales Historis vs Prediksi</div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")

    sample_actual = df.sample(30, random_state=42)["Sales"].values
    x_axis = np.arange(30)

    ax.plot(
        x_axis,
        sample_actual,
        color="#4a9eff",
        linewidth=1.5,
        label="Aktual",
        alpha=0.8,
    )

    ax.axhline(
        y=prediction,
        color="#00d4aa",
        linewidth=2,
        linestyle="--",
        label=f"Prediksi: Rp {prediction:,.0f}",
    )

    ax.fill_between(x_axis, sample_actual, alpha=0.1, color="#4a9eff")
    ax.set_title("Sales Historis vs Nilai Prediksi", color="#e0e8f0", fontsize=12, pad=12)
    ax.set_xlabel("Sample Index", color="#8899aa")
    ax.set_ylabel("Sales (Rp)", color="#8899aa")
    ax.tick_params(colors="#8899aa")
    ax.spines["bottom"].set_color("#1e3a5f")
    ax.spines["left"].set_color("#1e3a5f")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#0a1628", edgecolor="#1e3a5f", labelcolor="#e0e8f0")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 2 — EVALUASI MODEL
with tab2:
    st.markdown('<div class="section-header">Perbandingan 4 Model Machine Learning</div>', unsafe_allow_html=True)

    # Metric cards for best model
    best = results_df.iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    for col, label, val in zip(
        [c1, c2, c3, c4],
        ["Best Model", "R² Score", "MAE", "RMSE"],
        [
            best["Model"],
            f"{best['R²']:.4f}",
            f"Rp {best['MAE']:,.0f}",
            f"Rp {best['RMSE']:,.0f}",
        ],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:{'1.1rem' if label == 'Best Model' else '1.8rem'}">{val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    col_tbl, col_chart = st.columns([1, 1])

    with col_tbl:
        st.markdown('<div class="section-header">Tabel Evaluasi</div>', unsafe_allow_html=True)

        def highlight_best(s):
            is_best = s == s.max() if s.name == "R²" else s == s.min()
            return [
                "background-color: #00d4aa22; color: #00d4aa; font-weight:bold" if v else ""
                for v in is_best
            ]

        styled_df = results_df.style.apply(highlight_best, subset=["R²", "MAE", "RMSE"])

        st.dataframe(styled_df, use_container_width=True, hide_index=True)
        st.success("✅ **Linear Regression** memiliki R² tertinggi (0.4619) → Model terbaik!")

    with col_chart:
        st.markdown('<div class="section-header">Perbandingan R²</div>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#0d1b2a")
        ax.set_facecolor("#0d1b2a")

        colors_bar = [
            "#00d4aa" if m == "Linear Regression" else "#1e3a5f"
            for m in results_df["Model"]
        ]

        bars = ax.bar(
            results_df["Model"],
            results_df["R²"],
            color=colors_bar,
            edgecolor="#0d1b2a",
            width=0.6,
        )

        for bar, val in zip(bars, results_df["R²"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                color="#e0e8f0",
                fontsize=9,
            )

        ax.set_title("R² Score per Model", color="#e0e8f0", fontsize=11, pad=10)
        ax.set_ylabel("R² Score", color="#8899aa")
        ax.tick_params(colors="#8899aa", axis="both")
        ax.set_xticks(range(len(results_df["Model"])))
        ax.set_xticklabels(results_df["Model"], rotation=15, ha="right", fontsize=8)
        ax.spines["bottom"].set_color("#1e3a5f")
        ax.spines["left"].set_color("#1e3a5f")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Actual vs Predicted
    st.markdown('<div class="section-header">Aktual vs Prediksi (Linear Regression)</div>', unsafe_allow_html=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0d1b2a")

    for ax in [ax1, ax2]:
        ax.set_facecolor("#0d1b2a")
        ax.tick_params(colors="#8899aa")
        ax.spines["bottom"].set_color("#1e3a5f")
        ax.spines["left"].set_color("#1e3a5f")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.scatter(y_test[:200], y_pred[:200], alpha=0.5, color="#4a9eff", s=20)
    ax1.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--",
        linewidth=1.5,
        alpha=0.8,
    )
    ax1.set_xlabel("Aktual", color="#8899aa")
    ax1.set_ylabel("Prediksi", color="#8899aa")
    ax1.set_title("Scatter: Aktual vs Prediksi", color="#e0e8f0", fontsize=10)

    residuals = y_test - y_pred
    ax2.hist(residuals, bins=30, color="#00d4aa", edgecolor="#0d1b2a", alpha=0.85)
    ax2.axvline(0, color="#ff6b6b", linestyle="--", linewidth=1.5)
    ax2.set_xlabel("Residual", color="#8899aa")
    ax2.set_ylabel("Frekuensi", color="#8899aa")
    ax2.set_title("Distribusi Residual", color="#e0e8f0", fontsize=10)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 3 — EKSPLORASI DATA
with tab3:
    st.markdown('<div class="section-header">Overview Dataset</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    for col, label, val in zip(
        [c1, c2, c3, c4],
        ["Total Records", "Fitur", "Avg Sales", "Avg Profit"],
        [
            f"{len(df):,}",
            len(features),
            f"Rp {df['Sales'].mean():,.0f}",
            f"Rp {df['Profit'].mean():,.2f}",
        ],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:1.5rem;">{val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-header">Sample Data</div>', unsafe_allow_html=True)

    st.dataframe(
        df[["Order Date", "Product Name", "Category", "Region", "Quantity", "Sales", "Profit"]].head(10),
        use_container_width=True,
        hide_index=True,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Sales per Kategori</div>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#0d1b2a")
        ax.set_facecolor("#0d1b2a")

        cat_data = df.groupby("Category")["Sales"].sum().sort_values(ascending=True)
        colors_h = ["#00d4aa", "#4a9eff", "#ffd166"]

        ax.barh(cat_data.index, cat_data.values, color=colors_h)
        ax.set_xlabel("Total Sales", color="#8899aa")
        ax.tick_params(colors="#8899aa")
        ax.spines["bottom"].set_color("#1e3a5f")
        ax.spines["left"].set_color("#1e3a5f")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title("Total Sales per Kategori", color="#e0e8f0")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.markdown('<div class="section-header">Distribusi Sales</div>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#0d1b2a")
        ax.set_facecolor("#0d1b2a")

        ax.hist(df["Sales"], bins=25, color="#4a9eff", edgecolor="#0d1b2a", alpha=0.85)
        ax.set_xlabel("Sales (Rp)", color="#8899aa")
        ax.set_ylabel("Frekuensi", color="#8899aa")
        ax.tick_params(colors="#8899aa")
        ax.spines["bottom"].set_color("#1e3a5f")
        ax.spines["left"].set_color("#1e3a5f")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title("Distribusi Nilai Sales", color="#e0e8f0")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Sales by Region
    st.markdown('<div class="section-header">Sales per Region</div>', unsafe_allow_html=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0d1b2a")

    reg_sales = df.groupby("Region")["Sales"].sum()
    reg_colors = ["#00d4aa", "#4a9eff", "#ffd166", "#ff6b6b"]

    axes[0].set_facecolor("#0d1b2a")
    wedges, texts, autotexts = axes[0].pie(
        reg_sales.values,
        labels=reg_sales.index,
        colors=reg_colors,
        autopct="%1.1f%%",
        textprops={"color": "#e0e8f0", "fontsize": 9},
    )

    for at in autotexts:
        at.set_fontsize(8)

    axes[0].set_title("Distribusi Sales per Region", color="#e0e8f0")

    axes[1].set_facecolor("#0d1b2a")

    monthly = df.groupby(df["Order Date"].dt.to_period("M"))["Sales"].sum()
    monthly.index = monthly.index.astype(str)

    axes[1].plot(range(len(monthly)), monthly.values, color="#00d4aa", linewidth=2)
    axes[1].fill_between(range(len(monthly)), monthly.values, alpha=0.15, color="#00d4aa")
    axes[1].set_title("Tren Sales Bulanan", color="#e0e8f0")
    axes[1].set_xlabel("Periode", color="#8899aa")
    axes[1].set_ylabel("Total Sales", color="#8899aa")
    axes[1].tick_params(colors="#8899aa")
    axes[1].spines["bottom"].set_color("#1e3a5f")
    axes[1].spines["left"].set_color("#1e3a5f")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].set_xticks([])

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 4 — TENTANG PROGRAM
with tab4:
    st.markdown('<div class="section-header">Tentang Program</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style='background:#0d1b2a; border:1px solid #1e3a5f; border-radius:14px; padding:1.5rem;'>
            <div style='color:#00d4aa; font-weight:600; font-size:1rem; margin-bottom:1rem;'>📌 Informasi Tugas</div>
            <table style='width:100%; color:#b0c4d8; font-size:0.88rem;'>
                <tr><td style='padding:6px 0; color:#8899aa;'>Nama Tugas</td><td>TM7 – Decision Tree & Regresi</td></tr>
                <tr><td style='padding:6px 0; color:#8899aa;'>NIM</td><td>187241047</td></tr>
                <tr><td style='padding:6px 0; color:#8899aa;'>Dataset 1</td><td>BlaBla.xlsx (Klasifikasi Penyakit)</td></tr>
                <tr><td style='padding:6px 0; color:#8899aa;'>Dataset 2</td><td>ecommerce_sales_data.csv</td></tr>
                <tr><td style='padding:6px 0; color:#8899aa;'>Model Terbaik</td><td style='color:#00d4aa;'>Linear Regression (R²=0.4619)</td></tr>
                <tr><td style='padding:6px 0; color:#8899aa;'>Framework UI</td><td>Streamlit</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style='background:#0d1b2a; border:1px solid #1e3a5f; border-radius:14px; padding:1.5rem;'>
            <div style='color:#00d4aa; font-weight:600; font-size:1rem; margin-bottom:1rem;'>🤖 Model yang Diuji</div>
            <div style='color:#b0c4d8; font-size:0.88rem;'>
                <div style='margin-bottom:10px;'>
                    <span style='color:#00d4aa;'>①</span> <b>Linear Regression</b>
                    <span style='background:#00d4aa22; color:#00d4aa; border-radius:10px; padding:2px 10px; font-size:0.78rem; margin-left:8px;'>TERBAIK</span>
                    <div style='color:#8899aa; font-size:0.8rem; margin-left:16px;'>R²=0.4619, MAE=1415.56, RMSE=1837.44</div>
                </div>
                <div style='margin-bottom:10px;'>
                    <span style='color:#4a9eff;'>②</span> <b>Gradient Boosting</b>
                    <div style='color:#8899aa; font-size:0.8rem; margin-left:16px;'>R²=0.4327, MAE=1433.97, RMSE=1886.59</div>
                </div>
                <div style='margin-bottom:10px;'>
                    <span style='color:#ffd166;'>③</span> <b>Decision Tree</b>
                    <div style='color:#8899aa; font-size:0.8rem; margin-left:16px;'>R²=0.3684, MAE=1486.56, RMSE=1990.64</div>
                </div>
                <div>
                    <span style='color:#ff6b6b;'>④</span> <b>Random Forest</b>
                    <div style='color:#8899aa; font-size:0.8rem; margin-left:16px;'>R²=0.3574, MAE=1514.38, RMSE=2007.94</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-header">Alur Kerja Program</div>', unsafe_allow_html=True)

    steps = [
        ("📥", "Load Data", "Membaca ecommerce_sales_data.csv (3.500 records, 7 kolom)"),
        ("⚙️", "Feature Engineering", "Ekstrak Year, Month, Quarter dari Order Date, hitung Profit Margin"),
        ("🔤", "Encoding", "LabelEncoder untuk Category, Region, Product Name"),
        ("✂️", "Split Data", "80% Training / 20% Testing (random_state=42)"),
        ("🏋️", "Training", "Melatih 4 model: Linear Regression, Decision Tree, Random Forest, Gradient Boosting"),
        ("📊", "Evaluasi", "Membandingkan MAE, RMSE, R² → Linear Regression terbaik"),
        ("🎯", "Prediksi", "Input user → transform dengan encoder → predict dengan Linear Regression"),
    ]

    for i, (icon, title, desc) in enumerate(steps):
        connector = "↓" if i < len(steps) - 1 else ""

        st.markdown(f"""
        <div style='display:flex; align-items:flex-start; margin-bottom:0.5rem;'>
            <div style='background:#0f3460; border:1px solid #1e3a5f; border-radius:10px;
                        padding:0.6rem 1rem; min-width:220px; margin-right:1rem;'>
                <span style='font-size:1.2rem;'>{icon}</span>
                <span style='color:#00d4aa; font-weight:600; font-size:0.9rem; margin-left:8px;'>{title}</span>
            </div>
            <div style='color:#b0c4d8; font-size:0.87rem; padding-top:0.7rem;'>{desc}</div>
        </div>
        {f"<div style='color:#1e3a5f; margin-left:1rem; font-size:1.2rem;'>{connector}</div>" if connector else ""}
        """, unsafe_allow_html=True)

    st.markdown("""
    <hr style='border-color:#1e3a5f; margin-top:2rem;'>
    <div style='text-align:center; color:#556677; font-size:0.78rem; font-family:JetBrains Mono,monospace; padding:0.5rem;'>
        Tugas Machine Learning TM-8 · NIM 187241047 · Built with Streamlit & scikit-learn
    </div>
    """, unsafe_allow_html=True)

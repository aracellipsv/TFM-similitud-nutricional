"""
NutriSim — Nutritional substitution recommender
Master's Thesis · Bioinformatics and Biostatistics · UOC 2026
Aracelli Salinas Venegas

Usage (from the root of the TFM-similitud-nutricional repository):
    streamlit run nutrisim_app.py

Expected project structure:
    TFM-similitud-nutricional/
    ├── nutrisim_app.py          ← this file
    ├── data/processed/
    │   └── cereals_final.csv
    └── src/
        ├── scaler.pkl
        └── knn_normalized.pkl
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# ──────────────────────────────────────────────
# PAGE CONFIGURATION
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="NutriSim · Nutritional Similarity",
    page_icon="🥣",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
COLS_NUTRI = [
    "Energy",
    "Protein",
    "Carbohydrate, by difference",
    "Total lipid (fat)",
    "Fatty acids, total saturated",
    "Fiber, total dietary",
    "Total Sugars",
    "Sodium, Na",
]

COLS_LABELS = [
    "Energy (kcal)",
    "Protein (g)",
    "Carbohydrates (g)",
    "Total fat (g)",
    "Saturated fat (g)",
    "Fiber (g)",
    "Sugars (g)",
    "Sodium (mg)",
]

NS_COLOR = {
    "A": "#27ae60",
    "B": "#82c91e",
    "C": "#f5a623",
    "D": "#e67e22",
    "E": "#c0392b",
}

NS_BG = {
    "A": "#d4edda",
    "B": "#e8f5e9",
    "C": "#fff8e1",
    "D": "#fdebd0",
    "E": "#fde8e8",
}

NS_TEXT = {
    "A": "#155724",
    "B": "#2e7d32",
    "C": "#7c5e00",
    "D": "#7c3c0b",
    "E": "#721c24",
}

GRADES_ORDER = ["A", "B", "C", "D", "E"]

# ──────────────────────────────────────────────
# DATA AND MODEL LOADING (cached)
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths relative to the repository structure
PATH_CSV    = os.path.join(BASE_DIR, "data", "processed", "cereals_final.csv")
PATH_SCALER = os.path.join(BASE_DIR, "src", "scaler.pkl")
PATH_KNN    = os.path.join(BASE_DIR, "src", "knn_normalized.pkl")


@st.cache_data(show_spinner="Loading cereal catalog…")
def load_data():
    df = pd.read_csv(PATH_CSV)
    df["_label"] = (
        df["description"].str.strip()
        + "  —  "
        + df["brand_owner"].str.strip()
        + "  ["
        + df["nutriscore_grade"]
        + "]"
    )
    return df


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    scaler = joblib.load(PATH_SCALER)
    knn    = joblib.load(PATH_KNN)
    return scaler, knn


# ──────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────
def nutriscore_badge(grade: str) -> str:
    color = NS_COLOR.get(grade, "#888")
    return (
        f'<span style="background:{color};color:white;padding:3px 14px;'
        f'border-radius:5px;font-weight:bold;font-size:1.05rem;">{grade}</span>'
    )


def recommend(df, scaler, knn, row_idx: int, n: int = 10):
    X = df[COLS_NUTRI].values
    X_norm = scaler.transform(X)
    query = X_norm[[row_idx]]
    dists, idxs = knn.kneighbors(query, n_neighbors=n + 1)
    neighbors = [
        (int(idxs[0][i]), float(dists[0][i]))
        for i in range(len(idxs[0]))
        if idxs[0][i] != row_idx
    ][:n]
    return neighbors


def build_rec_table(df, neighbors):
    rows = []
    for rank, (idx, dist) in enumerate(neighbors, 1):
        r = df.iloc[idx]
        rows.append(
            {
                "#": rank,
                "Product": r["description"],
                "Brand": r["brand_owner"],
                "Nutri-Score": r["nutriscore_grade"],
                "Distance": round(dist, 3),
                "Energy": round(r["Energy"], 0),
                "Protein": round(r["Protein"], 1),
                "Carbohydrates": round(r["Carbohydrate, by difference"], 1),
                "Total fat": round(r["Total lipid (fat)"], 1),
                "Saturated fat": round(r["Fatty acids, total saturated"], 1),
                "Fiber": round(r["Fiber, total dietary"], 1),
                "Sugars": round(r["Total Sugars"], 1),
                "Sodium": round(r["Sodium, Na"], 0),
            }
        )
    return pd.DataFrame(rows)


def style_table(df_table):
    def color_ns(val):
        bg = NS_BG.get(val, "white")
        fg = NS_TEXT.get(val, "black")
        return f"background-color:{bg};color:{fg};font-weight:bold;text-align:center;"

    def dist_bar(val):
        pct = min(val / 2.0, 1.0) * 100  # expected maximum distance ~2
        return f"background: linear-gradient(90deg, #bde0fe {pct:.0f}%, white {pct:.0f}%);"

    return (
        df_table.style.map(color_ns, subset=["Nutri-Score"])
        .map(dist_bar, subset=["Distance"])
        .format({"Distance": "{:.3f}", "Energy": "{:.0f}", "Sodium": "{:.0f}"})
        .set_properties(**{"text-align": "left"})
    )


def comparison_chart(product, neighbors, df):
    VARS = [
        "Energy",
        "Protein",
        "Carbohydrate, by difference",
        "Total lipid (fat)",
        "Fiber, total dietary",
        "Total Sugars",
        "Sodium, Na",
    ]
    LABELS = [
        "Energy<br>(kcal)",
        "Protein<br>(g)",
        "Carbohydrates<br>(g)",
        "Fat<br>(g)",
        "Fiber<br>(g)",
        "Sugars<br>(g)",
        "Sodium<br>(mg)",
    ]

    fig = go.Figure()

    # Original product
    fig.add_trace(
        go.Bar(
            name=f"📌 {product['description'][:35]} [{product['nutriscore_grade']}]",
            x=LABELS,
            y=[product[v] for v in VARS],
            marker_color=NS_COLOR.get(product["nutriscore_grade"], "#888"),
            marker_line_width=0,
            opacity=0.95,
        )
    )

    # Top 3 recommendations
    palette = ["#3498db", "#9b59b6", "#16a085"]
    for i, (idx_r, dist) in enumerate(neighbors[:3]):
        rec = df.iloc[idx_r]
        fig.add_trace(
            go.Bar(
                name=f"#{i+1} {rec['description'][:28]} [{rec['nutriscore_grade']}] (d={dist:.2f})",
                x=LABELS,
                y=[rec[v] for v in VARS],
                marker_color=palette[i],
                marker_line_width=0,
                opacity=0.75,
            )
        )

    fig.update_layout(
        barmode="group",
        title="Nutritional profile: original product vs. top 3 recommendations (per 100 g)",
        yaxis_title="Amount",
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0),
        height=430,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        margin=dict(t=80, b=40),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eee")

    return fig


# ──────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────
st.markdown(
    """
    <h1 style='margin-bottom:0'>🥣 NutriSim</h1>
    <p style='color:gray;font-size:1.05rem;margin-top:4px'>
    Nutritional substitution recommender · Breakfast cereals · USDA FoodData Central
    </p>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")

st.info(
    "**ℹ️ Notice:** This system provides objective comparative information based on 8 nutritional "
    "variables. It does not consider individual conditions (allergies, diseases, clinical "
    "requirements) and **does not replace advice from a health professional or nutritionist.**"
)

# ──────────────────────────────────────────────
# LOADING
# ──────────────────────────────────────────────
try:
    df = load_data()
    scaler, knn = load_models()
except FileNotFoundError as e:
    st.error(
        f"❌ File not found: {e}\n\n"
        "Make sure you run the app **from the root of the project**:\n"
        "```\ncd TFM-similitud-nutricional\nstreamlit run nutrisim_app.py\n```\n\n"
        "Expected structure:\n"
        "- `data/processed/cereals_final.csv`\n"
        "- `src/scaler.pkl`\n"
        "- `src/knn_normalized.pkl`"
    )
    st.stop()

# ──────────────────────────────────────────────
# SEARCH
# ──────────────────────────────────────────────
st.markdown("### 🔍 Search for a product")

col_search, col_info = st.columns([3, 1])
with col_search:
    query_text = st.text_input(
        "Cereal name:",
        placeholder="E.g.: Cheerios, Granola, Corn Flakes, Bran Flakes…",
        label_visibility="collapsed",
    )
with col_info:
    st.markdown(
        f"<small>Catalog: <b>{len(df):,}</b> products</small>",
        unsafe_allow_html=True,
    )

if not query_text:
    st.markdown("👆 Type the name of a cereal to get started.")
    with st.expander("See examples of available products"):
        sample = (
            df.sample(12)[
                ["description", "brand_owner", "nutriscore_grade", "Energy",
                 "Fiber, total dietary", "Total Sugars"]
            ]
            .rename(
                columns={
                    "description": "Product",
                    "brand_owner": "Brand",
                    "nutriscore_grade": "Nutri-Score",
                    "Energy": "Energy (kcal)",
                    "Fiber, total dietary": "Fiber (g)",
                    "Total Sugars": "Sugars (g)",
                }
            )
        )
        st.dataframe(sample, width="stretch", hide_index=True)
    st.stop()

# Filter results
mask = df["description"].str.contains(query_text, case=False, na=False)
matches = df[mask]

if matches.empty:
    st.warning(
        f"No products found for '{query_text}'. "
        "Try a more general term (e.g. 'granola', 'oat', 'corn')."
    )
    st.stop()

options = matches["_label"].tolist()
selected_label = st.selectbox(
    f"Found **{len(matches)}** products. Select one:",
    options,
)
selected_pos = options.index(selected_label)
selected_row_idx = matches.index[selected_pos]
product = df.loc[selected_row_idx]

# ──────────────────────────────────────────────
# SELECTED PRODUCT
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Selected product")

c1, c2, c3 = st.columns([3, 1, 1])
with c1:
    st.markdown(f"**{product['description']}**")
    st.markdown(f"🏷️ {product['brand_owner']}  ·  📦 {product['food_category']}")
with c2:
    grade = product["nutriscore_grade"]
    st.markdown(f"**Nutri-Score**", unsafe_allow_html=True)
    st.markdown(nutriscore_badge(grade), unsafe_allow_html=True)
with c3:
    st.metric("Net score", f"{int(product['nutriscore_points'])} pts")

with st.expander("📊 See full nutritional profile (per 100 g)"):
    nutri_profile = pd.DataFrame(
        {
            "Nutrient": COLS_LABELS,
            "Value": [round(product[c], 2) for c in COLS_NUTRI],
        }
    )
    st.dataframe(nutri_profile, width="stretch", hide_index=True)

# ──────────────────────────────────────────────
# RECOMMENDATIONS
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🔄 Top 10 most nutritionally similar substitutes")

with st.spinner("Finding nearest neighbors…"):
    neighbors = recommend(df, scaler, knn, selected_row_idx, n=10)

rec_df = build_rec_table(df, neighbors)
st.dataframe(style_table(rec_df), width="stretch", hide_index=True)

# ──────────────────────────────────────────────
# COMPARISON CHART
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Visual comparison (original product vs. top 3)")

fig = comparison_chart(product, neighbors, df)
st.plotly_chart(fig, width="stretch")

# ──────────────────────────────────────────────
# NUTRI-SCORE SUMMARY
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown("### 💡 Summary")

orig_rank = GRADES_ORDER.index(grade)
improved = sum(
    1
    for _, (idx_r, _) in enumerate(neighbors)
    if GRADES_ORDER.index(df.iloc[idx_r]["nutriscore_grade"]) < orig_rank
)
equal_ns = sum(
    1
    for _, (idx_r, _) in enumerate(neighbors)
    if df.iloc[idx_r]["nutriscore_grade"] == grade
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Original Nutri-Score", grade)
m2.metric("Better Nutri-Score", improved, delta=f"+{improved}" if improved > 0 else None)
m3.metric("Same Nutri-Score", equal_ns)
m4.metric("Distance to nearest", f"{neighbors[0][1]:.3f}")

if improved > 0:
    st.success(
        f"✅ {improved} of the 10 recommendations have a **better Nutri-Score** than the original product ({grade}). "
        f"Consider checking the first options in the table."
    )
elif grade == "A":
    st.success("🏆 The selected product already has the **best Nutri-Score grade (A)**.")
else:
    st.info(
        "ℹ️ The recommended products do not improve on the original Nutri-Score. "
        "Nutritional differences are gradual in this part of the catalog."
    )

# ──────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data: USDA FoodData Central — Branded Foods (11,608 products) · "
    "Model: k-NN (k=10, Euclidean distance, z-score normalized space) · "
    "Nutri-Score: Hercberg et al., Int J Vitam Nutr Res 2022 · "
    "Master's Thesis in Bioinformatics and Biostatistics, UOC 2026"
)

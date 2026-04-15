import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ── Load artifacts ──────────────────────────────────────────────────────────
model  = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

df = pd.read_csv("data/50_Startups.csv")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Startup Profit Predictor", layout="wide", page_icon="🚀")

plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor":   "#0e1117",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "#ccc",
    "xtick.color":      "#ccc",
    "ytick.color":      "#ccc",
    "text.color":       "#ccc",
    "grid.color":       "#2a2a2a",
})

# ── Helper ───────────────────────────────────────────────────────────────────
def predict(rd, admin, mkt):
    inp = pd.DataFrame([[rd, admin, mkt]],
                       columns=["R&D Spend", "Administration", "Marketing Spend"])
    return model.predict(scaler.transform(inp))[0]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 Input Parameters")
    st.markdown("---")
    rd      = st.slider("💡 R&D Spend ($)",          0, 200000, 80000, step=1000)
    admin   = st.slider("🏢 Administration Spend ($)", 0, 150000, 60000, step=1000)
    mkt     = st.slider("📢 Marketing Spend ($)",     0, 300000, 120000, step=1000)
    total   = rd + admin + mkt or 1


# ── Header ────────────────────────────────────────────────────────────────────
st.title("🚀 Startup Profit Prediction Dashboard")
st.markdown("Predict startup profitability based on spending patterns using ML.")
st.markdown("---")

# ── Live prediction ───────────────────────────────────────────────────────────
profit = predict(rd, admin, mkt)

profit_color = "#2ecc71" if profit > 100000 else "#f39c12" if profit > 60000 else "#e74c3c"
profit_label = "🟢 High Profit" if profit > 100000 else "🟡 Moderate Profit" if profit > 60000 else "🔴 Low Profit"

c1, c2, c3, c4 = st.columns(4)
c1.metric("💰 Predicted Profit",    f"${profit:,.0f}")
c2.metric("📊 R&D Share",           f"{rd/total*100:.1f}%")
c3.metric("📢 Marketing Share",     f"{mkt/total*100:.1f}%")
c4.metric("🏢 Admin Share",         f"{admin/total*100:.1f}%")

st.markdown(
    f"<div style='background:{profit_color}22; border-left:4px solid {profit_color};"
    f"padding:10px 16px; border-radius:6px; font-size:16px;'>{profit_label} — "
    f"Estimated profit is <b>${profit:,.0f}</b></div>",
    unsafe_allow_html=True
)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, = st.tabs(["📈 Charts"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Charts
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    col_a, col_b = st.columns(2)

    # Donut chart
    with col_a:
        st.subheader("💼 Investment Split")
        fig, ax = plt.subplots(figsize=(4, 4))
        sizes  = [rd, admin, mkt]
        labels = ["R&D", "Admin", "Marketing"]
        colors = ["#3498db", "#9b59b6", "#e67e22"]
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=90,
            wedgeprops=dict(width=0.5),
            textprops={"color": "#ccc"}
        )
        for at in autotexts:
            at.set_color("white")
        ax.set_title("Spend Distribution", color="#ccc")
        st.pyplot(fig)
        plt.close()

    # Bar chart
    with col_b:
        st.subheader("📊 Spend Breakdown")
        fig, ax = plt.subplots(figsize=(4, 4))
        bars = ax.bar(labels, sizes, color=colors, edgecolor="#222", width=0.5)
        for bar, val in zip(bars, sizes):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1500,
                    f"${val:,.0f}", ha="center", fontsize=9, color="#ccc")
        ax.set_ylabel("Amount ($)")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # Profit vs each spend (3 trend lines side by side)
    st.subheader("📉 Profit Trend vs Each Spend")
    col1t, col2t, col3t = st.columns(3)
    configs = [
        ("R&D Spend",        col1t, "#3498db", rd,    0, 200000),
        ("Administration",   col2t, "#9b59b6", admin, 0, 150000),
        ("Marketing Spend",  col3t, "#e67e22", mkt,   0, 300000),
    ]
    for spend_name, col, color, current_val, lo, hi in configs:
        x_range = np.linspace(lo, hi, 60)
        y_vals  = []
        for v in x_range:
            vals = {"R&D Spend": rd, "Administration": admin, "Marketing Spend": mkt}
            vals[spend_name] = v
            y_vals.append(predict(vals["R&D Spend"], vals["Administration"], vals["Marketing Spend"]))

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(x_range, y_vals, color=color, linewidth=2)
        ax.axvline(current_val, color="white", linestyle="--", linewidth=1, alpha=0.6)
        ax.axhline(profit,      color="#2ecc71", linestyle="--", linewidth=1, alpha=0.5)
        ax.set_xlabel(spend_name, fontsize=9)
        ax.set_ylabel("Profit ($)", fontsize=9)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        col.pyplot(fig)
        plt.close()

    st.markdown("---")

    # Insights
    st.subheader("🧠 Business Insights")
    i1, i2, i3 = st.columns(3)
    with i1:
        if rd > mkt:
            st.success("✔ R&D-dominant — innovation-driven growth strategy")
        else:
            st.info("📢 Marketing-dominant — sales-driven growth strategy")
    with i2:
        if admin / total > 0.35:
            st.warning("⚠ Admin spend >35% of total — consider optimizing overhead")
        else:
            st.success("✔ Admin spend is within healthy range")
    with i3:
        if rd / total > 0.4:
            st.success("✔ Strong R&D investment — good long-term signal")
        else:
            st.warning("⚠ R&D below 40% of budget — consider increasing innovation spend")



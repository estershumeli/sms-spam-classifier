import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt

from src.data_loader import DataLoader
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------
# Premium UI CSS (dark glass)
# -----------------------------
st.markdown("""
<style>
/* Background */
.stApp{
  background:
    radial-gradient(circle at 15% 15%, rgba(59,130,246,0.25), transparent 40%),
    radial-gradient(circle at 85% 25%, rgba(16,185,129,0.22), transparent 45%),
    radial-gradient(circle at 50% 90%, rgba(236,72,153,0.18), transparent 45%),
    linear-gradient(180deg, #0B1220 0%, #070A12 100%);
}

/* Layout */
.block-container{
  padding-top: 2.2rem;
  padding-bottom: 2rem;
  max-width: 1150px;
}

/* Headings */
h1{
  color: #E5E7EB !important;
  font-weight: 900 !important;
  letter-spacing: -0.7px;
  text-align: center;
  margin-bottom: 0.2rem;
}
h2, h3, h4{
  color: rgba(229,231,235,0.95) !important;
}

.subtitle{
  text-align: center;
  color: rgba(229,231,235,0.72);
  font-size: 16px;
  margin-top: -4px;
  margin-bottom: 26px;
}

/* Glass card */
.card{
  background: rgba(17, 26, 46, 0.72);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 18px;
  box-shadow: 0 12px 30px rgba(0,0,0,0.38);
  backdrop-filter: blur(10px);
  margin-bottom: 16px;
}

/* Small section title */
.section-title{
  font-size: 18px;
  font-weight: 800;
  color: rgba(229,231,235,0.95);
  margin-bottom: 10px;
}

/* Inputs */
textarea{
  border-radius: 14px !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  background: rgba(17, 26, 46, 0.55) !important;
  color: #E5E7EB !important;
}
div[data-baseweb="select"] > div{
  border-radius: 14px !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  background: rgba(17, 26, 46, 0.55) !important;
  color: #E5E7EB !important;
}

/* Button */
div.stButton > button{
  width: 100%;
  border-radius: 14px;
  height: 48px;
  font-weight: 800;
  border: 1px solid rgba(255,255,255,0.12);
  background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
  color: white;
  box-shadow: 0 14px 34px rgba(79,70,229,0.40);
}
div.stButton > button:hover{
  transform: translateY(-1px);
  box-shadow: 0 18px 46px rgba(79,70,229,0.55);
}

/* Result badge card */
.prediction-result{
  padding: 22px;
  border-radius: 18px;
  text-align: center;
  font-size: 34px;
  font-weight: 900;
  margin-top: 12px;
  border: 1px solid rgba(255,255,255,0.12);
  box-shadow: 0 16px 40px rgba(0,0,0,0.35);
  backdrop-filter: blur(8px);
}
.spam-box{
  background: rgba(239,68,68,0.14);
  color: #F87171;
  border: 2px solid rgba(248,113,113,0.55);
}
.ham-box{
  background: rgba(16,185,129,0.14);
  color: #34D399;
  border: 2px solid rgba(52,211,153,0.55);
}

/* Metric cards (simple) */
.mini{
  background: rgba(17, 26, 46, 0.55);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px 14px;
  box-shadow: 0 10px 24px rgba(0,0,0,0.30);
}
.mini .k{
  font-size: 13px;
  color: rgba(229,231,235,0.70);
}
.mini .v{
  font-size: 22px;
  font-weight: 900;
  color: rgba(229,231,235,0.95);
}

/* Model cards */
.model-card{
  background: rgba(17, 26, 46, 0.72);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 16px;
  box-shadow: 0 12px 30px rgba(0,0,0,0.35);
  backdrop-filter: blur(10px);
  text-align: center;
  margin: 10px 0;
}
.model-name{
  font-size: 16px;
  font-weight: 800;
  color: rgba(229,231,235,0.95);
  margin-bottom: 8px;
}
.model-accuracy{
  font-size: 42px;
  font-weight: 950;
  color: #34D399;
  line-height: 1.0;
}
.model-metric{
  font-size: 14px;
  color: rgba(229,231,235,0.75);
  margin: 4px 0;
}
.divider{
  margin: 12px 0;
  border-top: 1px solid rgba(255,255,255,0.10);
}

/* Hide Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Cache model training
# -----------------------------
@st.cache_resource
def load_and_train_models():
    loader = DataLoader("data/SMSSpamCollection")
    X, y = loader.load_data()

    trainer = ModelTrainer()
    trainer.prepare_data(X, y)
    trainer.train_all_models()

    predictions = {
        "Naive Bayes": trainer.get_test_predictions("Naive Bayes"),
        "Logistic Regression": trainer.get_test_predictions("Logistic Regression"),
        "SVM": trainer.get_test_predictions("SVM")
    }

    evaluator = Evaluator()
    evaluator.evaluate_all_models(trainer.y_test, predictions)

    n_total = len(X)
    n_train = trainer.X_train_tfidf.shape[0]
    n_test = trainer.X_test_tfidf.shape[0]
    n_features = trainer.X_train_tfidf.shape[1]

    return trainer, evaluator, n_total, n_train, n_test, n_features






with st.spinner("🔄 Loading models..."):
    trainer, evaluator, n_total, n_train, n_test, n_features = load_and_train_models()


# -----------------------------
# Header
# -----------------------------
st.markdown("<h1>📱 SMS Spam Classifier</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Detect spam messages using Machine Learning • Premium Dashboard View</div>", unsafe_allow_html=True)

# Top mini metrics
best_model = "SVM"
best_acc = evaluator.results[best_model]["accuracy"] * 100

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"<div class='mini'><div class='k'>Best model</div><div class='v'>{best_model}</div></div>", unsafe_allow_html=True)
with m2:
    st.markdown(f"<div class='mini'><div class='k'>Best accuracy</div><div class='v'>{best_acc:.2f}%</div></div>", unsafe_allow_html=True)
with m3:
    st.markdown(f"<div class='mini'><div class='k'>Dataset size</div><div class='v'>{n_total}</div></div>", unsafe_allow_html=True)
with m4:
    st.markdown(f"<div class='mini'><div class='k'>TF-IDF features</div><div class='v'>{n_features}</div></div>", unsafe_allow_html=True)

st.write("")  # spacing


# -----------------------------
# Prediction Section
# -----------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>💬 Test Your Message</div>", unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])

with col1:
    user_input = st.text_area(
        "Enter SMS message",
        placeholder="Type an SMS message here... e.g. 'Congratulations! You won a prize. Click now!'",
        height=140,
        label_visibility="collapsed"
    )

with col2:
    selected_model = st.selectbox(
        "Model",
        ["SVM", "Naive Bayes", "Logistic Regression"],
        label_visibility="collapsed"
    )
    st.write("")
    predict_button = st.button("🔍 PREDICT", use_container_width=True)

if user_input and predict_button:
    prediction = trainer.predict(selected_model, [user_input])[0]
    result = "SPAM 🚫" if prediction == 1 else "HAM ✅"
    box_class = "spam-box" if prediction == 1 else "ham-box"

    st.markdown(f"""
    <div class="prediction-result {box_class}">
        {result}
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Model Performance Cards
# -----------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>📊 Model Performance Overview</div>", unsafe_allow_html=True)

models = ["Naive Bayes", "Logistic Regression", "SVM"]
c1, c2, c3 = st.columns(3)

for model, col in zip(models, [c1, c2, c3]):
    metrics = evaluator.results[model]
    with col:
        st.markdown(f"""
        <div class="model-card">
            <div class="model-name">{model}</div>
            <div class="model-accuracy">{metrics['accuracy'] * 100:.2f}%</div>
            <div class="divider"></div>
            <div class="model-metric">Precision: {metrics['precision']:.3f}</div>
            <div class="model-metric">Recall: {metrics['recall']:.3f}</div>
            <div class="model-metric">F1-Score: {metrics['f1_score']:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Plotly Charts (dark theme)
# -----------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>📈 Performance Visualizations</div>", unsafe_allow_html=True)

# ==================== PREPARE COMPARISON DATA ====================
comparison_data = []

for model in models:
    metrics = evaluator.results[model]
    comparison_data.append({
        "Model": model,
        "Accuracy": metrics["accuracy"] * 100,
        "Precision": metrics["precision"] * 100,
        "Recall": metrics["recall"] * 100,
        "F1-Score": metrics["f1_score"] * 100
    })


df_comp = pd.DataFrame(comparison_data)

PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Segoe UI", color="rgba(229,231,235,0.85)")
)

# Bar chart
fig_bar = go.Figure()
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score"]
colors = ["#4F46E5", "#22C55E", "#F59E0B", "#EC4899"]

for metric, color in zip(metrics_to_plot, colors):
    fig_bar.add_trace(go.Bar(
        name=metric,
        x=df_comp["Model"],
        y=df_comp[metric],
        marker_color=color,
        text=df_comp[metric].round(1),
        textposition="outside",
        texttemplate="%{text}%"
    ))

fig_bar.update_layout(
    **PLOTLY_THEME,
    title="All Metrics Comparison",
    barmode="group",
    height=440,
    xaxis=dict(showgrid=False),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", range=[0, 105]),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

# Radar chart
fig_radar = go.Figure()
for model in models:
    m = evaluator.results[model]
    fig_radar.add_trace(go.Scatterpolar(
        r=[m["accuracy"] * 100, m["precision"] * 100, m["recall"] * 100, m["f1_score"] * 100],
        theta=["Accuracy", "Precision", "Recall", "F1-Score"],
        fill="toself",
        name=model
    ))

fig_radar.add_trace(go.Scatterpolar(
    r=[metrics['accuracy'] * 100,
       metrics['precision'] * 100,
       metrics['recall'] * 100,
       metrics['f1_score'] * 100],
    theta=["Accuracy", "Precision", "Recall", "F1-Score"],
    fill="toself",
    opacity=0.55,
    line=dict(width=3),
    marker=dict(size=6),
    name=model
))

fig_radar.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    title=dict(
        text="Multi-Metric Radar Comparison",
        font=dict(size=20, color="rgba(255,255,255,0.95)")
    ),
    height=500,

    polar=dict(
        bgcolor="rgba(0,0,0,0)",

        radialaxis=dict(
            visible=True,
            range=[80, 100],
            tickfont=dict(size=13, color="rgba(255,255,255,0.85)"),
            gridcolor="rgba(255,255,255,0.15)",
            linecolor="rgba(255,255,255,0.25)"
        ),

        angularaxis=dict(
            tickfont=dict(size=15, color="rgba(255,255,255,0.95)"),
            gridcolor="rgba(255,255,255,0.20)",
            linecolor="rgba(255,255,255,0.25)"
        )
    ),

    legend=dict(
        font=dict(size=14, color="rgba(255,255,255,0.95)"),
        bgcolor="rgba(0,0,0,0.35)",
        bordercolor="rgba(255,255,255,0.20)",
        borderwidth=1
    )
)

# Chart 3: 3D Scatter Plot (dark styled)
fig_3d = go.Figure()

fig_3d.add_trace(go.Scatter3d(
    x=df_comp["Accuracy"],
    y=df_comp["Precision"],
    z=df_comp["Recall"],
    mode="markers+text",
    text=df_comp["Model"],
    textposition="top center",
    marker=dict(
        size=16,
        opacity=0.9,
        line=dict(width=1, color="rgba(255,255,255,0.5)")
    ),
    hovertemplate=(
        "<b>%{text}</b><br>"
        "Accuracy: %{x:.2f}%<br>"
        "Precision: %{y:.2f}%<br>"
        "Recall: %{z:.2f}%<extra></extra>"
    ),
))

fig_3d.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    title=dict(
        text="3D Performance Space",
        font=dict(size=20, color="rgba(255,255,255,0.95)")
    ),
    height=520,
    margin=dict(l=0, r=0, t=60, b=0),

    scene=dict(
        bgcolor="rgba(0,0,0,0)",

        xaxis=dict(
            title=dict(text="Accuracy (%)", font=dict(color="rgba(255,255,255,0.95)")),
            range=[95, 100],
            backgroundcolor="rgba(0,0,0,0)",
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.20)",
            tickfont=dict(color="rgba(255,255,255,0.85)")
        ),

        yaxis=dict(
            title=dict(text="Precision (%)", font=dict(color="rgba(255,255,255,0.95)")),
            range=[95, 100],
            backgroundcolor="rgba(0,0,0,0)",
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.20)",
            tickfont=dict(color="rgba(255,255,255,0.85)")
        ),

        zaxis=dict(
            title=dict(text="Recall (%)", font=dict(color="rgba(255,255,255,0.95)")),
            range=[80, 100],
            backgroundcolor="rgba(0,0,0,0)",
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.20)",
            tickfont=dict(color="rgba(255,255,255,0.85)")
        ),
    ),

    font=dict(family="Segoe UI", color="rgba(255,255,255,0.9)")
)


tab1, tab2, tab3 = st.tabs(["📊 Bar Chart", "🎯 Radar Chart", "🌐 3D View"])

with tab1:
    st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.plotly_chart(fig_radar, use_container_width=True)

with tab3:
    st.plotly_chart(fig_3d, use_container_width=True)


st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Confusion Matrices
# -----------------------------
# -----------------------------
# Confusion Matrices
# -----------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>🎯 Confusion Matrices</div>", unsafe_allow_html=True)

title_colors = {
    "Naive Bayes": "#60A5FA",          # blue
    "Logistic Regression": "#34D399",  # green
    "SVM": "#F87171"                  # red
}

cc1, cc2, cc3 = st.columns(3)

for model, col in zip(models, [cc1, cc2, cc3]):
    with col:
        st.markdown(
            f"<div style='font-size:18px; font-weight:800; color:{title_colors.get(model, '#E5E7EB')}; margin-bottom:8px;'>"
            f"{model}</div>",
            unsafe_allow_html=True
        )

        cm = evaluator.get_confusion_matrix(model)

        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="magma",
            cbar=False,
            xticklabels=["HAM", "SPAM"],
            yticklabels=["HAM", "SPAM"],
            ax=ax
        )

        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual", color="white")
        ax.tick_params(colors="white")

        for spine in ax.spines.values():
            spine.set_color((1, 1, 1, 0.12))

        st.pyplot(fig)
        plt.close(fig)

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<style>
/* ---------- Tabs: keep inactive tabs readable ---------- */

/* Tab container background (optional) */
div[data-baseweb="tab-list"]{
  gap: 10px;
}

/* ALL tabs (default) */
button[data-baseweb="tab"]{
  color: rgba(229,231,235,0.85) !important;   /* not gray */
  font-weight: 700 !important;
  background: rgba(255,255,255,0.06) !important;
  border-radius: 12px !important;
  padding: 10px 14px !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
}

/* Hover effect */
button[data-baseweb="tab"]:hover{
  background: rgba(255,255,255,0.10) !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
}

/* ACTIVE tab */
button[data-baseweb="tab"][aria-selected="true"]{
  color: #FFFFFF !important;
  background: rgba(79,70,229,0.30) !important;
  border: 1px solid rgba(129,140,248,0.55) !important;
  box-shadow: 0 10px 26px rgba(79,70,229,0.25);
}

/* The red underline that streamlit adds */
div[data-baseweb="tab-highlight"]{
  background-color: rgba(129,140,248,0.90) !important;
  height: 3px !important;
  border-radius: 999px !important;
}
</style>
""", unsafe_allow_html=True)



# -----------------------------
# Footer
# -----------------------------
st.markdown(
    "<div class='subtitle' style='margin-top:18px;'>Built with Python • scikit-learn • Streamlit</div>",
    unsafe_allow_html=True
)

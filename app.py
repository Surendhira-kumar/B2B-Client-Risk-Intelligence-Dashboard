import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

st.markdown("""
<style>

/* ---------- Gradient Title ---------- */
.gradient-title {
    font-size:48px;
    font-weight:700;
    background: linear-gradient(90deg,#7c3aed,#22d3ee,#f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ---------- Section Headings ---------- */
.section-header{
    font-size:28px;
    font-weight:600;
    margin-top:30px;
    padding-bottom:6px;
    border-bottom:2px solid rgba(255,255,255,0.15);
}

/* ---------- Subtitle ---------- */
.subtitle{
    color:#94a3b8;
    font-size:14px;
    letter-spacing:1px;
}

/* ---------- Table Styling ---------- */
.dataframe{
    border-radius:12px;
    overflow:hidden;
}

thead tr th{
    background: linear-gradient(90deg,#0f172a,#1e293b);
    color:#e2e8f0 !important;
    font-size:14px !important;
}

tbody tr{
    background:#020617;
}

tbody tr:hover{
    background:#0f172a;
}

/* ---------- Card Shadow ---------- */
.block-container{
    padding-top:2rem;
}

/* ---------- Font Upgrade ---------- */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# PAGE TITLE
# -----------------------------
st.set_page_config(layout="wide")

st.markdown(
    '<div class="gradient-title">B2B Client Risk Intelligence Dashboard</div>',
    unsafe_allow_html=True
)
st.markdown(
'<div class="subtitle">Predictive Churn Monitoring • Decision Tree ML • Responsible AI</div>',
unsafe_allow_html=True
)
# -----------------------------
# LOAD DATA
# -----------------------------

df = pd.read_csv("B2B_Client_Churn_5000.csv")

st.sidebar.title("Filters")

region_filter = st.sidebar.multiselect(
    "Select Region",
    df["Region"].unique(),
    default=df["Region"].unique()
)

industry_filter = st.sidebar.multiselect(
    "Select Industry",
    df["Industry"].unique(),
    default=df["Industry"].unique()
)

df = df[
    (df["Region"].isin(region_filter)) &
    (df["Industry"].isin(industry_filter))
]

# -----------------------------
# RISK SCORE CALCULATION
# -----------------------------

def calculate_risk(row):

    score = 0

    if row["Payment_Delay_Days"] > 30:
        score += 3

    if row["Monthly_Usage_Score"] < 40:
        score += 2

    if row["Contract_Length_Months"] < 12:
        score += 2

    if row["Support_Tickets_Last30Days"] > 5:
        score += 3

    return score

df["Risk_Score"] = df.apply(calculate_risk, axis=1)

# -----------------------------
# RISK CATEGORY
# -----------------------------

def risk_category(score):

    if score <= 2:
        return "Low"

    elif score <= 5:
        return "Medium"

    else:
        return "High"

df["Risk_Category"] = df["Risk_Score"].apply(risk_category)

# -----------------------------
# MACHINE LEARNING MODEL (BACKEND)
# -----------------------------

le = LabelEncoder()

df["Industry"] = le.fit_transform(df["Industry"])
df["Region"] = le.fit_transform(df["Region"])
df["Plan"] = le.fit_transform(df["Plan"])
df["Lead_Source"] = le.fit_transform(df["Lead_Source"])
df["Renewal_Status"] = le.fit_transform(df["Renewal_Status"])

X = df.drop(
    ["Renewal_Status","Client_ID","Company_Name","Last_Renewal_Date","Risk_Category"],
    axis=1
)

y = df["Renewal_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

cm = confusion_matrix(y_test, predictions)

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()


# -----------------------------
# KPI METRICS
# -----------------------------

# KPI calculations
total_clients = len(df)

high_risk_clients = df[df["Risk_Category"] == "High"].shape[0]

avg_revenue = df["Monthly_Revenue_USD"].mean()

st.markdown(
    '<div class="section-header">Key Business Metrics</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""
        <div style="background-color:#111827;padding:20px;border-radius:12px;border-left:6px solid #3b82f6">
        <h4>Total Clients</h4>
        <h2>{total_clients}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div style="background-color:#111827;padding:20px;border-radius:12px;border-left:6px solid #ef4444">
        <h4>High Risk Clients</h4>
        <h2>{high_risk_clients}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div style="background-color:#111827;padding:20px;border-radius:12px;border-left:6px solid #22c55e">
        <h4>Model Accuracy</h4>
        <h2>{accuracy:.2%}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

with col4:
    st.markdown(
        f"""
        <div style="background-color:#111827;padding:20px;border-radius:12px;border-left:6px solid #facc15">
        <h4>Avg Revenue / Client</h4>
        <h2>${avg_revenue:,.0f}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )
# -----------------------------
# DATASET PREVIEW
# -----------------------------

st.subheader("Dataset Preview")

def highlight_risk(val):
    if val == "High":
        return "background-color:#ef4444;color:white"
    elif val == "Medium":
        return "background-color:#facc15;color:black"
    elif val == "Low":
        return "background-color:#22c55e;color:black"

styled_df = df.style.map(highlight_risk, subset=["Risk_Category"])

st.dataframe(
    df,
    use_container_width=True,
    height=350
)
# -----------------------------

# ==============================
# VISUAL ANALYTICS DASHBOARD
# ==============================

import plotly.express as px

st.header("Client Risk Insights")

# --------------------------------
# INDUSTRY RISK DISTRIBUTION
# --------------------------------
# -----------------------------
# CLIENT RISK INSIGHTS
# -----------------------------
risk_counts = df["Risk_Category"].value_counts()

col1, col2 = st.columns(2)

# -----------------------------
# BAR CHART
# -----------------------------
with col1:

    fig_bar = px.bar(
        x=risk_counts.index,
        y=risk_counts.values,
        color=risk_counts.index,
        color_discrete_map={
            "Low": "#22c55e",
            "Medium": "#facc15",
            "High": "#ef4444"
        },
        title="Risk Category Distribution"
    )

    fig_bar.update_layout(
        template="plotly_dark",
        height=420,
        paper_bgcolor="#020617",
        plot_bgcolor="#020617",
        font=dict(color="white")
    )

    st.plotly_chart(fig_bar, use_container_width=True)


# -----------------------------
# DONUT CHART
# -----------------------------
with col2:

    fig_donut = px.pie(
        values=risk_counts.values,
        names=risk_counts.index,
        hole=0.6,
        color=risk_counts.index,
        color_discrete_map={
            "Low": "#22c55e",
            "Medium": "#facc15",
            "High": "#ef4444"
        },
        title="Risk Share"
    )

    fig_donut.update_layout(
        template="plotly_dark",
        height=420,
        paper_bgcolor="#020617",
        font=dict(color="white")
    )

    st.plotly_chart(fig_donut, use_container_width=True)

fig1 = px.histogram(
    df,
    x="Industry",
    color="Risk_Category",
    barmode="stack",
    color_discrete_map={
        "Low": "#00f5d4",
        "Medium": "#ffd60a",
        "High": "#ff006e"
    }
)

fig1.update_layout(
    template="plotly_dark",
    title="Industry-wise Risk Distribution",
    paper_bgcolor="#020617",
    plot_bgcolor="#020617",
    height=420
)

# --------------------------------
# REVENUE VS RISK SCATTER
# --------------------------------

fig2 = px.scatter(
    df,
    x="Monthly_Revenue_USD",
    y="Risk_Score",
    color="Risk_Category",
    hover_data=["Industry","Region"],
    color_discrete_map={
        "Low": "#00f5d4",
        "Medium": "#ffd60a",
        "High": "#ff006e"
    }
)

fig2.update_traces(
    marker=dict(
        size=8,
        line=dict(width=1,color="white")
    )
)

fig2.update_layout(
    template="plotly_dark",
    title="Revenue vs Risk Score",
    paper_bgcolor="#020617",
    plot_bgcolor="#020617",
    height=420
)

# --------------------------------
# REGION × RISK HEATMAP
# --------------------------------

heat = pd.crosstab(df["Region"], df["Risk_Category"])

fig3 = px.imshow(
    heat,
    text_auto=True,
    color_continuous_scale="Reds"
)

fig3.update_layout(
    template="plotly_dark",
    title="Region × Risk Heatmap",
    paper_bgcolor="#020617",
    plot_bgcolor="#020617",
    height=420
)

# --------------------------------
# CONTRACT LENGTH VS CHURN
# --------------------------------

fig4 = px.box(
    df,
    x="Renewal_Status",
    y="Contract_Length_Months",
    color="Renewal_Status",
    color_discrete_map={
        "Yes": "#00f5d4",
        "No": "#ff006e"
    }
)

fig4.update_layout(
    template="plotly_dark",
    title="Contract Length vs Churn",
    paper_bgcolor="#020617",
    plot_bgcolor="#020617",
    height=420
)

# --------------------------------
# DISPLAY LAYOUT
# --------------------------------

col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.plotly_chart(fig2, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.plotly_chart(fig4, use_container_width=True)
# -----------------------------
# REVENUE VS RISK SCATTER
# -----------------------------
st.divider()
st.subheader("Predictive Model Insights")

acc_col1, acc_col2, acc_col3 = st.columns([1,1,3])

with acc_col1:
    st.metric("Model Accuracy", f"{accuracy*100:.2f}%")

col1, col2 = st.columns(2)

with col1:

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale=["#020617","#ff006e"],
        labels=dict(x="Predicted", y="Actual")
    )

    fig_cm.update_layout(
        template="plotly_dark",
        title="Churn Prediction Matrix",
        height=400
    )

    st.plotly_chart(fig_cm, use_container_width=True)


with col2:

    fig_imp = px.bar(
        importance,
        orientation="h",
        color=importance,
        color_continuous_scale=["#00f5d4","#ff006e"],
        title="Drivers of Churn Risk"
    )

    fig_imp.update_layout(
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(fig_imp, use_container_width=True)

# -----------------------------
# TOP HIGH RISK CLIENTS
# -----------------------------

st.subheader("Top High Risk Clients")

high_risk_clients = df[df["Risk_Category"] == "High"]

st.dataframe(high_risk_clients.head(20))

# -----------------------------
# RETENTION STRATEGY BUTTON
# -----------------------------

st.header("PART E • AI-Based Retention Strategy")

if st.button("Generate Retention Strategy"):

    col1, col2 = st.columns(2)

    with col1:
        st.success("💰 Payment Flexibility Program")
        st.write("""
        Clients with payment delays greater than 30 days should be offered 
        flexible payment plans or installment options to reduce churn risk.
        """)

        st.info("📞 Dedicated Account Managers")
        st.write("""
        High revenue clients should receive a dedicated account manager 
        to maintain strong business relationships.
        """)

    with col2:
        st.warning("📄 Contract Renewal Incentives")
        st.write("""
        Clients with short contracts should be offered discounts for 
        signing longer-term agreements.
        """)

        st.error("⚙️ Support Improvement Plan")
        st.write("""
        Clients with many support tickets require faster response times 
        and proactive issue resolution.
        """)

st.header("PART F • Responsible AI — Ethical Implications")

col1, col2 = st.columns(2)

with col1:

    st.warning("⚖️ Bias in Predictive Models")
    st.write("""
    Machine learning models may inherit biases present in historical data.
    If certain industries or regions historically had higher churn rates,
    the model may unfairly label those clients as high-risk.
    """)

    st.info("🔒 Data Privacy Concerns")
    st.write("""
    Client data used in predictive analytics must be handled responsibly.
    Companies must ensure compliance with data protection laws and avoid
    misuse of sensitive business information.
    """)

with col2:

    st.error("🏷️ Impact of Labeling Clients as 'High Risk'")
    st.write("""
    Automatically labeling clients as high risk may influence how sales
    or support teams interact with them. This can harm relationships if
    predictions are incorrect.
    """)

    st.success("🤝 Responsible Decision-Making")
    st.write("""
    AI predictions should assist decision-making, not replace it.
    Human oversight should always be included when making important
    business decisions based on predictive analytics.
    """)
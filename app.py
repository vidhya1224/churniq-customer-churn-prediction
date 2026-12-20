
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="ChurnIQ",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {background: rgba(100,116,139,.10); border: 1px solid rgba(148,163,184,.23); border-radius: 14px; padding: 16px;}
[data-testid="stMetricLabel"] {font-weight: 500;}
[data-testid="stSidebar"] button {text-align: left; border-radius: 9px;}
h1 {letter-spacing: -1px;}
</style>
""", unsafe_allow_html=True)

def show_chart(fig, height=350):
    fig.update_layout(height=height, margin=dict(l=20,r=20,t=65,b=35),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13), title_font_size=17)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

# File locations
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


# Load resources
@st.cache_data
def load_data():
    return pd.read_csv(
        DATA_DIR / "telco_customer_churn_demo.csv"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_DIR / "customer_churn_demo_model.pkl"
    )


@st.cache_data
def load_report(filename):
    return pd.read_csv(REPORTS_DIR / filename)


df = load_data()

bundle = load_model()
model = bundle["model"]
threshold = bundle["threshold"]

risk_df = load_report(
    "customer_risk_predictions_demo.csv"
)

risk_colors = {
    "Low Risk": "#2ECC71",
    "Medium Risk": "#F39C12",
    "High Risk": "#E74C3C"
}

# Sidebar
st.sidebar.title("📊 ChurnIQ")

st.sidebar.warning(
    "Demo Mode: Synthetic customer data and model. "
    "Results are for demonstration purposes only."
)

st.sidebar.caption("Customer Retention Intelligence")

pages = ["Overview", "Churn Analytics", "Predict Churn",
         "Risk Segmentation", "Retention Simulator", "Model & Reports"]
if "active_page" not in st.session_state:
    st.session_state.active_page = pages[0]
for item in pages:
    if st.sidebar.button(item, key="nav_" + item,
                         type="primary" if st.session_state.active_page == item else "secondary",
                         use_container_width=True):
        st.session_state.active_page = item
        st.rerun()
page = st.session_state.active_page

st.sidebar.divider()
st.sidebar.info(
    "Telecom Customer Churn Analysis "
    "and Prediction System"
)


# PAGE 1: OVERVIEW
if page == "Overview":

    st.title("Executive Overview")
    st.caption("Customer churn and retention performance")

    total = len(df)
    churned = df["Churn"].eq("Yes").sum()
    retained = df["Churn"].eq("No").sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Churn Rate", f"{churned / total:.2%}")
    c4.metric("Retention Rate", f"{retained / total:.2%}")

    st.divider()

    left, right = st.columns(2)

    with left:
        churn_counts = (
            df["Churn"].value_counts()
            .rename_axis("Churn")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            churn_counts,
            names="Churn",
            values="Customers",
            hole=0.55,
            title="Customer Churn Distribution",
            color="Churn",
            color_discrete_map={
                "Yes": "#E74C3C",
                "No": "#2ECC71"
            }
        )

        show_chart(fig)

    with right:
        tenure = load_report("tenure_churn_summary_demo.csv")

        fig = px.bar(
            tenure,
            x="TenureGroup",
            y="Churn_Rate",
            color="Churn_Rate",
            title="Churn Rate by Tenure",
            color_continuous_scale="RdYlGn_r",
            text_auto=".2f"
        )

        show_chart(fig)

    st.subheader("Business Insights")

    st.markdown("""
    - Customers within their first year show the highest churn rate.
    - Month-to-month contracts are associated with higher churn risk.
    - Long-term customers demonstrate stronger retention.
    - Targeted retention campaigns may help reduce customer attrition.
    """)


# PAGE 2: CHURN ANALYTICS
elif page == "Churn Analytics":

    st.title("Customer Churn Analytics")

    selected_contracts = st.multiselect(
        "Filter by Contract",
        df["Contract"].unique().tolist(),
        default=df["Contract"].unique().tolist()
    )

    filtered = df[
        df["Contract"].isin(selected_contracts)
    ]

    if filtered.empty:
        st.warning("Select at least one contract type.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric("Customers", len(filtered))

    c2.metric(
        "Churn Rate",
        f'{filtered["Churn"].eq("Yes").mean():.2%}'
    )

    c3.metric(
        "Average Monthly Charges",
        f'${filtered["MonthlyCharges"].mean():,.2f}'
    )

    chart_columns = st.columns(2)
    for idx, column in enumerate([
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport"
    ]):

        summary = (
            filtered.groupby(column)["Churn"]
            .apply(lambda x: x.eq("Yes").mean() * 100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            summary,
            x=column,
            y="Churn Rate",
            color="Churn Rate",
            title=f"Churn Rate by {column}",
            labels={"InternetService":"Internet Service", "PaymentMethod":"Payment Method", "TechSupport":"Technical Support"},
            color_continuous_scale="RdYlGn_r",
            text_auto=".2f"
        )

        with chart_columns[idx % 2]:
            show_chart(fig)

    fig = px.box(
        filtered,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges by Churn Status"
    )

    show_chart(fig)


# PAGE 3: LIVE PREDICTION
elif page == "Predict Churn":

    st.title("Customer Churn Prediction")
    st.caption("Enter customer details to assess churn risk")

    st.subheader("Customer Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])

    with c2:
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    with c3:
        tenure = st.number_input(
            "Tenure (Months)", 0, 72, 12
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    st.subheader("Subscribed Services")

    c1, c2 = st.columns(2)

    with c1:
        phone = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        if phone == "No":
            multiple = "No phone service"
        else:
            multiple = st.selectbox(
                "Multiple Lines", ["Yes", "No"]
            )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    services = {}

    internet_services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    with c2:
        for service in internet_services:

            if internet == "No":
                services[service] = "No internet service"
            else:
                services[service] = st.selectbox(
                    {"OnlineSecurity":"Online Security", "OnlineBackup":"Online Backup", "DeviceProtection":"Device Protection", "TechSupport":"Technical Support", "StreamingTV":"Streaming TV", "StreamingMovies":"Streaming Movies"}[service], ["Yes", "No"]
                )

    st.subheader("Billing Information")

    c1, c2 = st.columns(2)

    with c1:
        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with c2:
        monthly = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0
        )

    # Reproduce training feature engineering
    if tenure <= 12:
        tenure_group = "0-12 Months"
    elif tenure <= 24:
        tenure_group = "13-24 Months"
    elif tenure <= 48:
        tenure_group = "25-48 Months"
    else:
        tenure_group = "49+ Months"

    total_services = (
        int(phone == "Yes")
        + int(multiple == "Yes")
        + int(internet != "No")
        + sum(v == "Yes" for v in services.values())
    )

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        **services,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total_charges,
        "TenureGroup": tenure_group,
        "TotalServices": total_services
    }

    if st.button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    ):

        customer_df = pd.DataFrame([customer])

        customer_df = customer_df[
            list(model.feature_names_in_)
        ]

        probability = model.predict_proba(
            customer_df
        )[0, 1]

        st.divider()
        st.subheader("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Churn Risk Score", f"{probability:.2%}")
        c2.metric("Total Services", total_services)
        c3.metric("Decision Threshold", f"{threshold:.2%}")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=float(probability)*100,
            number={"suffix":"%", "valueformat":".2f"},
            title={"text":"Customer churn risk score"},
            gauge={"axis":{"range":[0,100]}, "bar":{"color":"#60A5FA"},
                   "steps":[{"range":[0,40],"color":"#166534"},
                            {"range":[40,float(threshold)*100],"color":"#92400E"},
                            {"range":[float(threshold)*100,100],"color":"#991B1B"}],
                   "threshold":{"line":{"color":"#FFFFFF","width":3},
                                "value":float(threshold)*100}}))
        gauge.update_layout(title_text="Churn Risk Assessment")
        show_chart(gauge, 290)

        if probability >= threshold:
            st.error("High Risk: Customer likely to churn")

            st.markdown("""
            **Suggested actions:**
            - Contact the customer proactively.
            - Review pricing and service satisfaction.
            - Offer suitable retention incentives.
            """)

        elif probability >= 0.40:
            st.warning("Medium Risk: Customer likely to stay")

            st.write(
                "Monitor customer satisfaction and engagement."
            )

        else:
            st.success("Low Risk: Customer likely to stay")

        st.caption(
            "The score is a model estimate, not a "
            "calibrated real-world churn probability."
        )

        with st.expander("View Model Input"):
            st.dataframe(customer_df.T)


# PAGE 4: RISK SEGMENTATION
elif page == "Risk Segmentation":

    st.title("Customer Risk Segmentation")

    st.caption(
        "Predictions for the held-out test dataset"
    )

    counts = risk_df["Risk_Level"].value_counts()

    c1, c2, c3 = st.columns(3)

    c1.metric("Low Risk", int(counts.get("Low Risk", 0)))
    c2.metric("Medium Risk", int(counts.get("Medium Risk", 0)))
    c3.metric("High Risk", int(counts.get("High Risk", 0)))

    summary = (
        counts.rename_axis("Risk Level")
        .reset_index(name="Customers")
    )

    fig = px.bar(
        summary,
        x="Risk Level",
        y="Customers",
        color="Risk Level",
        color_discrete_map=risk_colors,
        text_auto=True,
        title="Customer Risk Distribution"
    )

    show_chart(fig)

    selected = st.multiselect(
        "Select Risk Levels",
        ["Low Risk", "Medium Risk", "High Risk"],
        default=["High Risk"]
    )

    filtered = risk_df[
        risk_df["Risk_Level"].isin(selected)
    ].sort_values(
        "Churn_Risk_Score",
        ascending=False
    )

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Customers",
        filtered.to_csv(index=False),
        file_name="filtered_customers.csv",
        mime="text/csv"
    )


# PAGE 5: RETENTION SIMULATOR
elif page == "Retention Simulator":

    st.title("Customer Retention Simulator")

    high_risk = risk_df[
        risk_df["Risk_Level"] == "High Risk"
    ]

    total_risk = len(high_risk)
    charges = high_risk["MonthlyCharges"].sum()

    c1, c2 = st.columns(2)

    c1.metric("High-Risk Test Customers", total_risk)
    c2.metric("Associated Monthly Charges", f"${charges:,.2f}")

    retention_rate = st.slider(
        "Assumed Additional Retention Rate (%)",
        min_value=0,
        max_value=100,
        value=20,
        step=5
    )

    rate = retention_rate / 100

    customers_saved = round(total_risk * rate)
    monthly_saved = charges * rate
    annual_saved = monthly_saved * 12

    c1, c2, c3 = st.columns(3)

    c1.metric("Potential Customers Retained", customers_saved)
    c2.metric("Potential Monthly Charges Preserved", f"${monthly_saved:,.2f}")
    c3.metric("Potential Annual Charges Preserved", f"${annual_saved:,.2f}")

    scenario = pd.DataFrame({
        "Retention Rate (%)": list(range(0, 101, 5)),
        "Annual Charges Preserved ($)": [
            charges * (r / 100) * 12
            for r in range(0, 101, 5)
        ]
    })

    fig = px.line(
        scenario,
        x="Retention Rate (%)",
        y="Annual Charges Preserved ($)",
        markers=True,
        title="Potential Retention Impact"
    )

    show_chart(fig)

    st.info(
        "This is a hypothetical scenario using test-set "
        "customers. It assumes additional retention and "
        "unchanged charges for 12 months. Campaign costs "
        "and natural retention are not included."
    )


# PAGE 6: MODEL AND REPORTS
elif page == "Model & Reports":

    st.title("Model Performance and Reports")

    st.subheader("Optimized Logistic Regression")

    performance = load_report("model_performance_demo.csv")

    columns = st.columns(len(performance))

    for col, (_, row) in zip(
        columns, performance.iterrows()
    ):
        col.metric(
            row["Metric"],
            f'{row["Score"]:.2%}'
        )

    fig = px.bar(
        performance,
        x="Metric",
        y="Score",
        color="Metric",
        title="Final Test Set Performance",
        text_auto=".3f"
    )

    fig.update_yaxes(range=[0, 1])

    show_chart(fig)

    st.subheader("Top Model Features")

    importance = load_report("feature_importance_demo.csv")

    fig = px.bar(
        importance.head(15).sort_values("Importance"),
        x="Coefficient",
        y="Feature",
        orientation="h",
        color="Coefficient",
        color_continuous_scale="RdBu_r",
        title="Logistic Regression Coefficients"
    )

    show_chart(fig)

    st.caption(
        "Coefficients describe model associations, "
        "not proven causal effects."
    )

    st.subheader("Download Business Reports")

    report_columns = st.columns(2)
    for idx, file in enumerate(sorted(
        f for f in REPORTS_DIR.glob("*_demo.csv")
        if f.name not in {
            "customer_risk_predictions_demo.csv",
            "high_risk_customers_demo.csv"
        }
    )):

        report_columns[idx % 2].download_button(
            label=f"Download {file.stem.replace('_', ' ').title()}",
            data=file.read_bytes(),
            file_name=file.name,
            mime="text/csv",
            key=file.name,
            use_container_width=True
        )



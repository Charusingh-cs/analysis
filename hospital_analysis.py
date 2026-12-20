"""
Hospital Patient Data Analysis - Streamlit Dashboard

Install:
    pip install streamlit pandas numpy plotly kagglehub

Run locally:
    streamlit run hospital_analysis.py

The dataset is retrieved from Kaggle using KaggleHub.
For Kaggle datasets that require authentication, configure Kaggle credentials
in the environment or use Streamlit Secrets on Streamlit Community Cloud.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Hospital Patient Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# BLUE AND WHITE DASHBOARD STYLE
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F8FC;
        color: #17324D;
    }
    [data-testid="stSidebar"] {
        background-color: #E8F1FA;
    }
    .main-title {
        color: #123B63;
        font-size: 34px;
        font-weight: 800;
        margin-bottom: 2px;
    }
    .subtitle {
        color: #58738D;
        font-size: 15px;
        margin-bottom: 22px;
    }
    .metric-card {
        background: white;
        border: 1px solid #D8E5F1;
        border-radius: 13px;
        padding: 17px 18px;
        min-height: 112px;
        box-shadow: 0 2px 8px rgba(28, 75, 117, 0.05);
    }
    .metric-label {
        color: #5B7188;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .metric-value {
        color: #123B63;
        font-size: 25px;
        font-weight: 800;
    }
    .section-heading {
        color: #123B63;
        font-size: 21px;
        font-weight: 750;
        margin-top: 18px;
        margin-bottom: 8px;
    }
    .insight-card {
        background: white;
        border-left: 4px solid #2782C5;
        border-radius: 8px;
        padding: 12px 15px;
        margin-bottom: 9px;
        color: #294761;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data(show_spinner="Connecting to Kaggle and loading the hospital dataset...")
def load_data():
    """Retrieve the Kaggle dataset and load its CSV into Pandas."""
    import kagglehub

    dataset_path = kagglehub.dataset_download(
        "prasad22/healthcare-dataset"
    )

    csv_files = list(Path(dataset_path).rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV file was found in the Kaggle dataset.")

    preferred = [
        file for file in csv_files
        if file.name.lower() == "healthcare_dataset.csv"
    ]
    csv_path = preferred[0] if preferred else csv_files[0]

    data = pd.read_csv(csv_path)
    data.columns = [str(c).strip() for c in data.columns]

    # Standardize commonly used column names.
    lookup = {
        c.lower().replace("_", " ").strip(): c
        for c in data.columns
    }
    aliases = {
        "Age": ["age"],
        "Gender": ["gender", "sex"],
        "Medical Condition": ["medical condition", "condition"],
        "Date of Admission": ["date of admission", "admission date"],
        "Discharge Date": ["discharge date", "date of discharge"],
        "Admission Type": ["admission type"],
        "Hospital": ["hospital", "hospital name"],
        "Billing Amount": ["billing amount", "bill amount"],
    }

    rename = {}
    for standard, names in aliases.items():
        for name in names:
            if name in lookup:
                rename[lookup[name]] = standard
                break
    data = data.rename(columns=rename)

    # Remove duplicate records and convert data types.
    data = data.drop_duplicates().copy()

    if "Age" in data.columns:
        data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
        data = data[
            data["Age"].isna() | data["Age"].between(0, 120)
        ].copy()

    if "Billing Amount" in data.columns:
        data["Billing Amount"] = pd.to_numeric(
            data["Billing Amount"], errors="coerce"
        )
        data = data[
            data["Billing Amount"].isna()
            | (data["Billing Amount"] >= 0)
        ].copy()

    for col in ["Date of Admission", "Discharge Date"]:
        if col in data.columns:
            data[col] = pd.to_datetime(data[col], errors="coerce")

    if {"Date of Admission", "Discharge Date"}.issubset(data.columns):
        stay = (
            data["Discharge Date"] - data["Date of Admission"]
        ).dt.days
        data["Length of Stay"] = stay.where(stay >= 0)

    return data


# ---------------------------------------------------------
# LOAD DATA AND HANDLE ERRORS
# ---------------------------------------------------------

try:
    df = load_data()
except Exception as error:
    st.error("The hospital dataset could not be loaded.")
    st.markdown(
        """
        **Please check:**
        1. Your internet connection.
        2. Kaggle dataset access.
        3. Kaggle authentication, if requested.
        4. That `kagglehub` is included in your requirements.
        """
    )
    st.code(str(error))
    st.stop()

if df.empty:
    st.error("The dataset is empty. Please check the Kaggle dataset.")
    st.stop()


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">🏥 Hospital Patient Data Analysis</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">A data-driven overview of patient records, '
    'admissions, medical conditions and hospital billing.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="background:#DCECF9; padding:13px 17px; border-radius:10px;
                border:1px solid #C6DDED; margin-bottom:18px;">
        <b style="color:#174C78;">Project overview</b><br>
        <span style="color:#355A78;">
        This dashboard explores a healthcare dataset using Python, Pandas,
        NumPy and Plotly. Use the filters to explore different patient groups.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------

st.sidebar.title("🔎 Dashboard Filters")
st.sidebar.caption("Select values to update all dashboard sections.")

filtered_df = df.copy()

filter_columns = ["Gender", "Medical Condition", "Admission Type"]

for column in filter_columns:
    if column in df.columns:
        options = sorted(
            df[column].dropna().astype(str).unique().tolist()
        )
        selected = st.sidebar.multiselect(
            f"Filter by {column}",
            options=options,
            default=options,
            key=f"filter_{column}",
        )

        if selected:
            filtered_df = filtered_df[
                filtered_df[column].astype(str).isin(selected)
            ]
        else:
            filtered_df = filtered_df.iloc[0:0]

st.sidebar.divider()
st.sidebar.write(f"Original records: **{len(df):,}**")
st.sidebar.write(f"Filtered records: **{len(filtered_df):,}**")

if st.sidebar.button("Reset all filters", use_container_width=True):
    for column in filter_columns:
        st.session_state[f"filter_{column}"] = sorted(
            df[column].dropna().astype(str).unique().tolist()
        ) if column in df.columns else []
    st.rerun()


if filtered_df.empty:
    st.warning("No records match the selected filters. Select at least one value in each filter.")
    st.stop()


# ---------------------------------------------------------
# KPI CARDS
# ---------------------------------------------------------

total_patients = len(filtered_df)
average_age = (
    filtered_df["Age"].mean()
    if "Age" in filtered_df.columns else np.nan
)
total_billing = (
    filtered_df["Billing Amount"].sum()
    if "Billing Amount" in filtered_df.columns else np.nan
)
average_billing = (
    filtered_df["Billing Amount"].mean()
    if "Billing Amount" in filtered_df.columns else np.nan
)

st.markdown('<div class="section-heading">Key Performance Indicators</div>',
            unsafe_allow_html=True)

kpi_columns = st.columns(4)

kpis = [
    ("Total Patient Records", f"{total_patients:,}"),
    ("Average Patient Age", f"{average_age:.1f} years" if pd.notna(average_age) else "N/A"),
    ("Total Billing Amount", f"{total_billing:,.2f}" if pd.notna(total_billing) else "N/A"),
    ("Average Billing Amount", f"{average_billing:,.2f}" if pd.notna(average_billing) else "N/A"),
]

for col, (label, value) in zip(kpi_columns, kpis):
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------
# PATIENT DEMOGRAPHICS
# ---------------------------------------------------------

st.markdown('<div class="section-heading">Patient Demographics</div>',
            unsafe_allow_html=True)

left, right = st.columns(2)

with left:
    st.subheader("Gender Distribution")
    if "Gender" in filtered_df.columns:
        gender_data = (
            filtered_df["Gender"].value_counts()
            .rename_axis("Gender")
            .reset_index(name="Patients")
        )
        fig = px.pie(
            gender_data,
            names="Gender",
            values="Patients",
            hole=0.48,
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig.update_layout(
            margin=dict(t=20, b=15, l=10, r=10),
            legend_title_text="Gender",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Gender column is not available.")

with right:
    st.subheader("Patient Age Distribution")
    if "Age" in filtered_df.columns:
        fig = px.histogram(
            filtered_df.dropna(subset=["Age"]),
            x="Age",
            nbins=20,
            color_discrete_sequence=["#2878B5"],
            labels={"Age": "Patient age"},
        )
        fig.update_layout(
            xaxis_title="Age (years)",
            yaxis_title="Number of patients",
            margin=dict(t=20, b=15, l=10, r=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Age column is not available.")


# ---------------------------------------------------------
# MEDICAL CONDITIONS AND ADMISSION TYPES
# ---------------------------------------------------------

st.markdown('<div class="section-heading">Medical Conditions & Admissions</div>',
            unsafe_allow_html=True)

left, right = st.columns(2)

with left:
    st.subheader("Medical Condition Distribution")
    if "Medical Condition" in filtered_df.columns:
        condition_data = (
            filtered_df["Medical Condition"].value_counts()
            .rename_axis("Medical Condition")
            .reset_index(name="Patients")
        )
        fig = px.bar(
            condition_data,
            x="Patients",
            y="Medical Condition",
            orientation="h",
            text="Patients",
            color="Patients",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            coloraxis_showscale=False,
            margin=dict(t=20, b=15, l=10, r=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Medical Condition column is not available.")

with right:
    st.subheader("Admission Type Distribution")
    if "Admission Type" in filtered_df.columns:
        admission_data = (
            filtered_df["Admission Type"].value_counts()
            .rename_axis("Admission Type")
            .reset_index(name="Patients")
        )
        fig = px.bar(
            admission_data,
            x="Admission Type",
            y="Patients",
            text="Patients",
            color="Patients",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            coloraxis_showscale=False,
            margin=dict(t=20, b=15, l=10, r=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Admission Type column is not available.")


# ---------------------------------------------------------
# HOSPITAL ANALYSIS
# ---------------------------------------------------------

st.markdown('<div class="section-heading">Hospital Analysis</div>',
            unsafe_allow_html=True)

if "Hospital" in filtered_df.columns:
    hospital_data = (
        filtered_df["Hospital"].value_counts()
        .head(10)
        .rename_axis("Hospital")
        .reset_index(name="Patient Records")
    )

    fig = px.bar(
        hospital_data,
        x="Patient Records",
        y="Hospital",
        orientation="h",
        text="Patient Records",
        color="Patient Records",
        color_continuous_scale="Blues",
        title="Top 10 Hospitals by Patient Records",
    )
    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        coloraxis_showscale=False,
        margin=dict(t=55, b=15, l=10, r=10),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Hospital column is not available.")


# ---------------------------------------------------------
# BILLING ANALYSIS
# ---------------------------------------------------------

st.markdown('<div class="section-heading">Billing Analysis</div>',
            unsafe_allow_html=True)

if {"Medical Condition", "Billing Amount"}.issubset(filtered_df.columns):
    billing_data = (
        filtered_df.groupby("Medical Condition", as_index=False)
        ["Billing Amount"].mean()
        .sort_values("Billing Amount", ascending=False)
    )

    fig = px.bar(
        billing_data,
        x="Medical Condition",
        y="Billing Amount",
        text_auto=".2s",
        color="Billing Amount",
        color_continuous_scale="Blues",
        title="Average Billing Amount by Medical Condition",
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Medical condition",
        yaxis_title="Average billing amount",
        margin=dict(t=55, b=15, l=10, r=10),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Billing or Medical Condition column is not available.")


# ---------------------------------------------------------
# AUTOMATIC INSIGHTS
# ---------------------------------------------------------

st.markdown('<div class="section-heading">Automatically Generated Insights</div>',
            unsafe_allow_html=True)

insights = []

if "Age" in filtered_df.columns and filtered_df["Age"].notna().any():
    insights.append(
        f"Average patient age in the selected records is "
        f"{filtered_df['Age'].mean():.1f} years."
    )

if "Gender" in filtered_df.columns:
    counts = filtered_df["Gender"].value_counts()
    if not counts.empty:
        insights.append(
            f"The most common gender category is {counts.index[0]}, "
            f"with {counts.iloc[0]:,} records."
        )

if "Medical Condition" in filtered_df.columns:
    counts = filtered_df["Medical Condition"].value_counts()
    if not counts.empty:
        insights.append(
            f"The most frequently recorded medical condition is "
            f"{counts.index[0]}, with {counts.iloc[0]:,} records."
        )

if "Admission Type" in filtered_df.columns:
    counts = filtered_df["Admission Type"].value_counts()
    if not counts.empty:
        insights.append(
            f"The most common admission type is {counts.index[0]}, "
            f"with {counts.iloc[0]:,} records."
        )

if "Billing Amount" in filtered_df.columns:
    bills = filtered_df["Billing Amount"].dropna()
    if not bills.empty:
        insights.append(
            f"The average billing amount for the selected records is "
            f"{bills.mean():,.2f}."
        )

if {"Medical Condition", "Billing Amount"}.issubset(filtered_df.columns):
    condition_bill = (
        filtered_df.groupby("Medical Condition")["Billing Amount"]
        .mean()
        .dropna()
        .sort_values(ascending=False)
    )
    if not condition_bill.empty:
        insights.append(
            f"{condition_bill.index[0]} has the highest average billing "
            f"amount ({condition_bill.iloc[0]:,.2f}) among the selected conditions."
        )

if "Hospital" in filtered_df.columns:
    counts = filtered_df["Hospital"].value_counts()
    if not counts.empty:
        insights.append(
            f"{counts.index[0]} has the most patient records "
            f"({counts.iloc[0]:,}) in the filtered data."
        )

for i, insight in enumerate(insights, start=1):
    st.markdown(
        f'<div class="insight-card"><b>{i}.</b> {insight}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# DATA PREVIEW AND DOWNLOAD
# ---------------------------------------------------------

with st.expander("View filtered dataset"):
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download filtered dataset as CSV",
    data=csv_data,
    file_name="filtered_healthcare_data.csv",
    mime="text/csv",
)

st.caption(
    "Data source: Kaggle Healthcare Dataset by prasad22. "
    "This is a dataset analysis project; the dashboard does not provide medical advice."
)

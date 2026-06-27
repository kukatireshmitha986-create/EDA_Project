import streamlit as st
import pandas as pd
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Heart Disease EDA Dashboard",
    page_icon="❤️",
    layout="wide"
)

# ---------------- TITLE ----------------
st.title("❤️ Heart Disease Analysis Dashboard")
st.markdown(
    "### Exploratory Data Analysis using Python, Pandas, Plotly and Streamlit"
)

# ---------------- LOAD DATA ----------------
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak',
    'slope', 'ca', 'thal', 'target'
]

df = pd.read_csv(
    "../Data/heart.csv",
    names=columns,
    na_values='?'
)

# Fill missing values
df = df.fillna(df.median(numeric_only=True))

# ---------------- SIDEBAR ----------------
st.sidebar.title("Filters")

gender = st.sidebar.selectbox(
    "Select Gender",
    ["All", "Male", "Female"]
)

if gender == "Male":
    df = df[df["sex"] == 1]

elif gender == "Female":
    df = df[df["sex"] == 0]

# ---------------- KPI CARDS ----------------
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", len(df))

with col2:
    st.metric("Total Features", len(df.columns))

with col3:
    st.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

# ---------------- DATASET PREVIEW ----------------
st.markdown("---")

st.subheader("Dataset Preview")

st.dataframe(df.head())

# ---------------- DATASET SUMMARY ----------------
st.subheader("Dataset Summary")

st.write(f"Number of Records : {len(df)}")
st.write(f"Number of Features : {len(df.columns)}")

# ---------------- CHART 1 ----------------
st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    fig1 = px.histogram(
        df,
        x="age",
        title="Age Distribution"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

# ---------------- CHART 2 ----------------
with c2:
    fig2 = px.histogram(
        df,
        x="sex",
        title="Gender Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

# ---------------- CHART 3 ----------------
fig3 = px.histogram(
    df,
    x="target",
    title="Heart Disease Count"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# ---------------- CHART 4 ----------------
corr = df.corr(numeric_only=True)

fig4 = px.imshow(
    corr,
    text_auto=True,
    title="Correlation Heatmap"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# ---------------- CHART 5 ----------------
fig5 = px.scatter(
    df,
    x="age",
    y="chol",
    color="target",
    title="Age vs Cholesterol"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

# ---------------- FINDINGS ----------------
st.markdown("---")

st.subheader("Key Findings")

st.write("""
• Dataset contains 303 patient records.

• No missing values remain after preprocessing.

• Most patients belong to the age group of 40–60 years.

• Male patients are more represented than female patients.

• Cholesterol levels vary across age groups.

• Several variables show correlation with heart disease.

• EDA helps identify patterns useful for predictive modeling.
""")

# ---------------- CONCLUSION ----------------
st.markdown("---")

st.subheader("Conclusion")

st.success(
    "The Heart Disease dataset was analyzed using Exploratory Data Analysis. "
    "Various trends, distributions and relationships were identified using "
    "interactive visualizations. This analysis can serve as a foundation for "
    "future machine learning models."
)

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Heart Disease EDA Dashboard | Developed using Streamlit")
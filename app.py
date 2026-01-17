import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Page config
st.set_page_config(page_title="California Housing Dashboard", layout="wide")

# Title
st.title("🏠 California Housing Data Dashboard")

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("housing.csv")

df = load_data()

# Sidebar
st.sidebar.header("Navigation")
section = st.sidebar.radio(
    "Go to",
    [
        "Dataset Overview",
        "Summary Statistics",
        "Ocean Proximity Analysis",
        "Visual Analysis",
        "Feature Engineering Insights",
    ]
)

# -------------------- DATASET OVERVIEW --------------------
if section == "Dataset Overview":
    st.header("📄 Dataset Overview")

    st.write("Shape of dataset:")
    st.code(df.shape)

    st.write("First 5 rows:")
    st.dataframe(df.head())

    st.write("Missing values per column:")
    st.dataframe(df.isnull().sum())

# -------------------- SUMMARY STATISTICS --------------------
elif section == "Summary Statistics":
    st.header("📊 Summary Statistics")

    numeric_cols = df.select_dtypes(include=np.number).columns
    selected_col = st.selectbox("Select a numeric column", numeric_cols)

    st.write(df[selected_col].describe())

    fig, ax = plt.subplots()
    sns.histplot(df[selected_col], bins=50, kde=True, ax=ax)
    ax.set_title(f"Distribution of {selected_col}")
    st.pyplot(fig)

# -------------------- OCEAN PROXIMITY --------------------
elif section == "Ocean Proximity Analysis":
    st.header("🌊 Ocean Proximity Analysis")

    avg_price = (
        df.groupby("ocean_proximity")["median_house_value"]
        .mean()
        .sort_values(ascending=False)
    )

    st.write("Average House Value by Ocean Proximity:")
    st.dataframe(avg_price)

    fig, ax = plt.subplots()
    avg_price.plot(kind="bar", ax=ax)
    ax.set_ylabel("Median House Value")
    ax.set_title("House Value by Ocean Proximity")
    st.pyplot(fig)

# -------------------- VISUAL ANALYSIS --------------------
elif section == "Visual Analysis":
    st.header("📈 Visual Analysis")

    st.subheader("Income vs House Value")
    fig1, ax1 = plt.subplots()
    ax1.scatter(df["median_income"], df["median_house_value"], alpha=0.1)
    ax1.set_xlabel("Median Income")
    ax1.set_ylabel("Median House Value")
    st.pyplot(fig1)

    st.subheader("Geographical Price Distribution")
    fig2, ax2 = plt.subplots()
    scatter = ax2.scatter(
        df["longitude"],
        df["latitude"],
        c=df["median_house_value"],
        cmap="viridis",
        alpha=0.4
    )
    plt.colorbar(scatter, ax=ax2, label="House Value")
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    st.pyplot(fig2)

# -------------------- FEATURE ENGINEERING --------------------
elif section == "Feature Engineering Insights":
    st.header("🧮 Feature Engineering")

    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]

    st.write("Engineered Features Preview:")
    st.dataframe(
        df[
            [
                "rooms_per_household",
                "bedrooms_per_room",
                "population_per_household",
                "median_house_value",
            ]
        ].head()
    )

    corr = df[
        [
            "rooms_per_household",
            "bedrooms_per_room",
            "population_per_household",
            "median_house_value",
        ]
    ].corr()

    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

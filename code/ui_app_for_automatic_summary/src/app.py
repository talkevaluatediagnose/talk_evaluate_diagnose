import streamlit as st
from features.consistency_viz import consistency_viz_ui
import os
import re


def main():
    default_df_path = "./error_summary/final_error_summary.csv"

    st.sidebar.header("Select a Feature")
    feature = st.sidebar.selectbox("Choose a feature", ["Automated Error Analysis"])

    st.sidebar.header("Data Selection")
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV file to analyse",
        type=["csv"],
        help="Upload your CSV file for analysis. If not uploaded, the default sample data will be used."
    )

    if uploaded_file is not None:
        df_path = uploaded_file
    else:
        df_path = default_df_path

    st.title(f"Automated Error Analysis Tool")
    
    if feature == "Automated Error Analysis":
        consistency_viz_ui(csv_path=df_path)


if __name__ == "__main__":
    main()
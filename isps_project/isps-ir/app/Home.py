import streamlit as st

st.set_page_config(
    page_title="ISPS — Strategic Plan Synchronization",
    page_icon="📌",
    layout="wide"
)

st.title(" 📌 Intelligent Strategic Plan Synchronization System (ISPS) ")
st.write(
    """

This app analyzes how well an **Action Plan** aligns with a **Strategic Plan** for an apparel organization.

## What you can do here
- Upload Strategic Plan & Action Plan (.xlsx or .csv)
- Compute overall and strategy-wise alignment
- Generate improvement suggestions 
- View dashboard insights and export results
"""
)

st.info(
    "open **Upload & Validate** from the left sidebar to upload your files."
)

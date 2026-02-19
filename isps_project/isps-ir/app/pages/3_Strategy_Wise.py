# app/pages/3_Strategy_Wise.py

import os
import sys
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# --- sys.path fix so "src" imports work in Streamlit multipage ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.title("🧭 Strategy-wise Synchronization for System Mapping (Top-1)")

# --- Check required session data ---
if "strategic_df" not in st.session_state or "action_df" not in st.session_state:
    st.warning("Please upload Strategic and Action plans in **Upload & Validate** first.")
    st.stop()

if "alignment_result_df" not in st.session_state:
    st.warning("Please run **Overall Alignment** scoring first to generate matches.")
    st.stop()

df_so = st.session_state["strategic_df"].copy()
df_res = st.session_state["alignment_result_df"].copy()

# --- Fix Excel merged-cells (carry down values like Main_SO / Strategic_Theme) ---
for col in ["Main_SO", "Strategic_Theme"]:
    if col in df_so.columns:
        df_so[col] = df_so[col].replace("", pd.NA).ffill()

# Always group by Main_SO
group_by = "Main_SO"

# Use the same weak threshold chosen in Overall Alignment (fallback 0.55)
weak_threshold = float(st.session_state.get("weak_threshold", 0.55))
st.caption(f"Using weak threshold from Overall Alignment: **{weak_threshold:.2f}**")

# --- Validate required columns exist ---
required_res_cols = {"Action_ID", "Action_Title", "Match_1_SO_ID", "Match_1_SO_Title", "Match_1_Score"}
missing_res = required_res_cols - set(df_res.columns)
if missing_res:
    st.error(f"Missing columns in alignment results: {sorted(missing_res)}")
    st.stop()

required_so_cols = {"SO_ID", "Title", "Main_SO", "Strategic_Theme"}
missing_so = required_so_cols - set(df_so.columns)
if missing_so:
    st.error(f"Strategic file missing required columns: {sorted(missing_so)}")
    st.stop()

# --- Clean IDs to avoid merge misses (spaces / non-breaking spaces) ---
df_so["SO_ID"] = df_so["SO_ID"].astype(str).str.replace("\u00A0", "", regex=False).str.strip()
df_res["Match_1_SO_ID"] = df_res["Match_1_SO_ID"].astype(str).str.replace("\u00A0", "", regex=False).str.strip()

# --- Build mapping from SO_ID -> Main_SO + Strategic_Theme ---
so_map = df_so[["SO_ID", "Title", "Main_SO", "Strategic_Theme"]].copy()

# Main_SO -> Strategic_Theme (if multiple, join unique values)
main_theme_map = (
    df_so[["Main_SO", "Strategic_Theme"]]
    .dropna(subset=["Main_SO"])
    .astype(str)
    .groupby("Main_SO")["Strategic_Theme"]
    .apply(lambda s: " | ".join(sorted(set([x.strip() for x in s if x.strip()]))))
    .to_dict()
)

# --- Merge: action results (Match_1_SO_ID) -> SO mapping ---
df_join = df_res.merge(
    so_map,
    left_on="Match_1_SO_ID",
    right_on="SO_ID",
    how="left",
    suffixes=("", "_so")
)

# Fill any missing group/theme
df_join[group_by] = df_join[group_by].fillna("Unknown")
df_join["Strategic_Theme"] = df_join["Strategic_Theme"].fillna("Unknown")

# --- Compute strategy-wise summary ---
df_join["is_weak"] = df_join["Match_1_Score"] < weak_threshold

summary = (
    df_join.groupby(group_by, dropna=False)
    .agg(
        Actions=("Action_ID", "count"),
        Avg_Top1_Score=("Match_1_Score", "mean"),
        Weak_Actions=("is_weak", "sum"),
    )
    .reset_index()
)

summary["Weak_%"] = (summary["Weak_Actions"] / summary["Actions"] * 100).round(1)
summary["Avg_Top1_Score"] = summary["Avg_Top1_Score"].round(3)

# Add Strategic_Theme column for clarity
summary["Strategic_Theme"] = summary[group_by].astype(str).map(main_theme_map).fillna("Unknown")

# Sort best to worst
summary = summary.sort_values(by="Avg_Top1_Score", ascending=False)

# Reorder columns for display
summary = summary[[group_by, "Strategic_Theme", "Actions", "Avg_Top1_Score", "Weak_Actions", "Weak_%"]]

# --- Top-level metrics ---
top1 = df_join["Match_1_Score"].astype(float)
overall_avg = float(top1.mean())
overall_weak = float((top1 < weak_threshold).mean()) * 100

m1, m2, m3 = st.columns(3)
m1.metric("Overall Avg Top-1", f"{overall_avg:.3f}")
m2.metric("% Weak Actions", f"{overall_weak:.1f}%")
m3.metric("Main Strategies", f"{summary.shape[0]}")

st.subheader("Strategy-wise Summary (Grouped by Main_SO)")
st.dataframe(summary, use_container_width=True)

# --- Bar chart: Avg score by Main_SO ---
st.subheader("Average Top-1 Score by Main_SO")

fig, ax = plt.subplots(figsize=(7, 3.2), dpi=120)  # ✅ smaller chart
ax.bar(summary[group_by].astype(str), summary["Avg_Top1_Score"])

ax.set_ylabel("Avg Top-1 Similarity")
ax.set_xlabel(group_by)

ax.tick_params(axis="x", labelrotation=45)
for label in ax.get_xticklabels():
    label.set_ha("right")

fig.tight_layout()  # ✅ reduces extra whitespace / prevents label cut-off
st.pyplot(fig, clear_figure=True)


# --- Drill-down ---
st.subheader("Drill-down by Main_SO")
selected = st.selectbox("Select a Main_SO to inspect actions", summary[group_by].astype(str).tolist())

df_focus = df_join[df_join[group_by].astype(str) == str(selected)].copy()
df_focus = df_focus.sort_values(by="Match_1_Score", ascending=True)

st.write(f"Showing actions mapped to **{selected}** (sorted low → high score).")

show_cols = [
    "Action_ID", "Action_Title",
    "Strategic_Theme",
    "Match_1_SO_ID", "Match_1_SO_Title",
    "Match_1_Score",
]

df_view = df_focus[show_cols].copy()
df_view["Weak?"] = df_focus["is_weak"].map({True: "⚠️ Weak", False: "✅ OK"})

st.dataframe(df_view, use_container_width=True)

# --- Download ---
st.download_button(
    "⬇️ Download Strategy Summary (CSV)",
    data=summary.to_csv(index=False).encode("utf-8"),
    file_name="strategy_summary_main_so.csv",
    mime="text/csv"
)

st.download_button(
    "⬇️ Download Strategy Drill-down (CSV)",
    data=df_view.to_csv(index=False).encode("utf-8"),
    file_name=f"strategy_drilldown_{selected}.csv",
    mime="text/csv"
)

# app/pages/7_Testing_Evaluation.py

import os
import sys
import streamlit as st
import pandas as pd

# --- sys.path fix so imports work in Streamlit multipage ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.title("🧪 Testing & Evaluation (System vs Declared Mapping)")
weak_threshold = float(st.session_state.get("weak_threshold", 0.55))
st.caption(f"Low-confidence threshold (from Overall Alignment): **{weak_threshold:.2f}**")

# -----------------------------
# Preconditions / Session checks
# -----------------------------
need_keys = ["action_df", "alignment_result_df"]
missing = [k for k in need_keys if k not in st.session_state]
if missing:
    st.warning(
        "Please complete these steps first:\n"
        "1) Upload files in **Upload & Validate**\n"
        "2) Run scoring in **Overall Alignment**"
    )
    st.stop()

df_a = st.session_state["action_df"].copy()
df_res = st.session_state["alignment_result_df"].copy()

# -----------------------------
# Helpers
# -----------------------------
def clean_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\u00A0", "").strip()

def norm_id(x) -> str:
    return clean_str(x).upper()

def detect_k_columns(df: pd.DataFrame):
    """Detect Match_i_* columns available in alignment results."""
    ks = []
    i = 1
    while True:
        so_col = f"Match_{i}_SO_ID"
        score_col = f"Match_{i}_Score"
        if so_col in df.columns:
            ks.append((i, so_col, score_col if score_col in df.columns else None))
            i += 1
        else:
            break
    return ks

def safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)

def pct(num: int, den: int) -> float:
    return (num / den * 100.0) if den else 0.0

def get_relevant_set(primary: str, secondary: str) -> set:
    """Ground truth relevant SO IDs for an action (Primary + Secondary)."""
    rel = {norm_id(primary), norm_id(secondary)}
    rel.discard("")
    return rel

def get_topk_preds(row: pd.Series, k_cols: list, k: int) -> list[str]:
    preds = []
    for i, so_col, _ in k_cols[:k]:
        preds.append(norm_id(row.get(so_col, "")))
    return [p for p in preds if p]  # remove blanks

def precision_recall_at_k(row: pd.Series, k_cols: list, k: int) -> tuple[float, float]:
    """
    Precision@K = (# relevant retrieved in Top-K) / K
    Recall@K = (# relevant retrieved in Top-K) / (# relevant total)
    """
    rel = get_relevant_set(row.get("Primary_SO", ""), row.get("Secondary_SO", ""))
    if not rel:
        return None, None  # cannot compute without ground truth
    preds = get_topk_preds(row, k_cols, k)
    hits = len([p for p in preds if p in rel])
    prec = hits / float(k)
    rec = hits / float(len(rel))
    return prec, rec

def hit_at_k(row: pd.Series, k_cols: list, k: int) -> bool:
    """Hit@K (aka Recall@K for single-label case): any correct in Top-K."""
    rel = get_relevant_set(row.get("Primary_SO", ""), row.get("Secondary_SO", ""))
    if not rel:
        return False
    preds = get_topk_preds(row, k_cols, k)
    return any(p in rel for p in preds)

# -----------------------------
# Normalize core columns
# -----------------------------
for c in ["Action_ID", "Primary_SO", "Secondary_SO", "Title"]:
    if c in df_a.columns:
        df_a[c] = df_a[c].map(clean_str)

# Convert match columns
for c in df_res.columns:
    if c.endswith("_Score"):
        df_res[c] = pd.to_numeric(df_res[c], errors="coerce")
    elif c.startswith("Match_") or c == "Action_ID":
        df_res[c] = df_res[c].map(clean_str)

# Ensure required cols exist
need_res_cols = {"Action_ID", "Match_1_SO_ID", "Match_1_Score"}
if not need_res_cols.issubset(set(df_res.columns)):
    st.error(f"alignment_result_df is missing required columns: {sorted(list(need_res_cols - set(df_res.columns)))}")
    st.stop()

need_a_cols = {"Action_ID", "Primary_SO", "Secondary_SO"}
if not need_a_cols.issubset(set(df_a.columns)):
    st.error(f"action_df is missing required columns: {sorted(list(need_a_cols - set(df_a.columns)))}")
    st.stop()

# Merge for evaluation
eval_df = df_res.merge(
    df_a[["Action_ID", "Primary_SO", "Secondary_SO"] + (["Title"] if "Title" in df_a.columns else [])],
    on="Action_ID",
    how="left"
)

eval_df["Primary_SO_n"] = eval_df["Primary_SO"].map(norm_id)
eval_df["Secondary_SO_n"] = eval_df["Secondary_SO"].map(norm_id)
eval_df["Top1_SO_n"] = eval_df["Match_1_SO_ID"].map(norm_id)
eval_df["Top1_Score"] = pd.to_numeric(eval_df["Match_1_Score"], errors="coerce").fillna(0.0)

# -----------------------------
# Basic Accuracy Metrics (Top-1)
# -----------------------------
total = int(len(eval_df))
has_declared = (eval_df["Primary_SO_n"] != "") | (eval_df["Secondary_SO_n"] != "")
declared_total = int(has_declared.sum())

top1_primary_ok = (eval_df["Top1_SO_n"] == eval_df["Primary_SO_n"]) & (eval_df["Primary_SO_n"] != "")
top1_primary_or_secondary_ok = has_declared & (
    (eval_df["Top1_SO_n"] == eval_df["Primary_SO_n"]) | (eval_df["Top1_SO_n"] == eval_df["Secondary_SO_n"])
)

low_conf_mask = eval_df["Top1_Score"] < weak_threshold
high_conf_mask = ~low_conf_mask

m_top1_primary = pct(int(top1_primary_ok.sum()), declared_total)
m_top1_p_or_s = pct(int(top1_primary_or_secondary_ok.sum()), declared_total)
m_low_conf = pct(int(low_conf_mask.sum()), total)

m_acc_high = pct(int((top1_primary_or_secondary_ok & high_conf_mask).sum()), int((has_declared & high_conf_mask).sum()))
m_acc_low = pct(int((top1_primary_or_secondary_ok & low_conf_mask).sum()), int((has_declared & low_conf_mask).sum()))

# -----------------------------
# Top-K + Precision/Recall@K
# -----------------------------
K_COLS = detect_k_columns(df_res)
max_k_available = len(K_COLS)

# Choose which K values to report (only if available)
k_values = []
if max_k_available >= 1:
    k_values.append(1)
if max_k_available >= 3:
    k_values.append(3)
if max_k_available >= 5:
    k_values.append(5)

# Compute Hit@K and Precision@K / Recall@K averages
results_k = {}
if k_values:
    for k in k_values:
        # Hit@K on rows that have declared mapping
        hit_series = eval_df.apply(lambda r: hit_at_k(r, K_COLS, k), axis=1)
        hit_k = pct(int((hit_series & has_declared).sum()), declared_total)

        # Precision/Recall@K (only where declared mapping exists)
        pr_list = eval_df[has_declared].apply(lambda r: precision_recall_at_k(r, K_COLS, k), axis=1).tolist()
        pr_list = [(p, r) for (p, r) in pr_list if p is not None and r is not None]

        if pr_list:
            avg_prec = sum(p for p, _ in pr_list) / len(pr_list)
            avg_rec = sum(r for _, r in pr_list) / len(pr_list)
        else:
            avg_prec = None
            avg_rec = None

        results_k[k] = {
            "hit_pct": hit_k,                 # same as "Top-K Acc (P or S)"
            "precision": avg_prec,            # 0..1
            "recall": avg_rec                 # 0..1
        }

# -----------------------------
# UI Summary
# -----------------------------
st.subheader("Summary Metrics")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Actions evaluated", f"{total}")
c2.metric("Declared mappings available", f"{declared_total}")
c3.metric("% Low-confidence (Top-1)", f"{m_low_conf:.1f}%")
c4.metric("Top-1 Acc (Primary OR Secondary)", f"{m_top1_p_or_s:.1f}%")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Top-1 Acc (Primary only)", f"{m_top1_primary:.1f}%")
c6.metric("Acc (High-confidence)", f"{m_acc_high:.1f}%")
c7.metric("Acc (Low-confidence)", f"{m_acc_low:.1f}%")

if 3 in results_k:
    c8.metric("Hit@3 (≈ Recall@3)", f"{results_k[3]['hit_pct']:.1f}%")
else:
    c8.metric("Hit@3 (≈ Recall@3)", "—")

# Precision/Recall panel
st.markdown("### Retrieval Metrics (Precision@K / Recall@K)")
st.caption(
    "Note: Precision@K can look low because only 1–2 SOs are relevant per action, but K results are returned."
)

if results_k:
    rows = []
    for k, d in results_k.items():
        rows.append({
            "K": k,
            "Hit@K (Top-K Acc)": f"{d['hit_pct']:.1f}%",
            "Precision@K (avg)": f"{(d['precision']*100):.1f}%" if d["precision"] is not None else "—",
            "Recall@K (avg)": f"{(d['recall']*100):.1f}%" if d["recall"] is not None else "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.info("No Match_* columns detected for Top-K evaluation.")

st.info(
    "How to interpret:\n"
    "- **Top-1 Acc (Primary OR Secondary)** = how often the system’s best match agrees with your declared mapping.\n"
    "- **Hit@K** is the same idea for Top-K: did we retrieve a correct SO within Top-K.\n"
    "- **Recall@K** answers: 'Did we retrieve the relevant SO(s)?'\n"
    "- **Precision@K** answers: 'How many of the Top-K were actually relevant?' (often lower by design).\n"
    "- If **Acc (High-confidence)** is much higher than **Acc (Low-confidence)**, your threshold is working well."
)

# -----------------------------
# Error analysis tables
# -----------------------------
st.subheader("Error Analysis")
show_n = st.slider("How many rows to show", 10, 200, 30, step=10)

# Mismatches (declared exists, but top-1 is neither primary nor secondary)
mismatch_mask = has_declared & ~top1_primary_or_secondary_ok
mismatch_df = eval_df.loc[mismatch_mask].copy().sort_values("Top1_Score", ascending=True)

cols = []
if "Title" in mismatch_df.columns:
    cols.append("Title")
cols += ["Primary_SO", "Secondary_SO", "Match_1_SO_ID", "Top1_Score"]

st.write("### Declared mismatches (Top-1 does NOT match Primary or Secondary)")
if mismatch_df.empty:
    st.success("No mismatches found (based on current data).")
else:
    out = mismatch_df[["Action_ID"] + cols].head(show_n).copy()
    out.rename(columns={"Match_1_SO_ID": "System_Top1_SO", "Top1_Score": "System_Top1_Score"}, inplace=True)
    st.dataframe(out, use_container_width=True)

# Lowest confidence actions
st.write("### Lowest-confidence actions (smallest Top-1 similarity)")
low_df = eval_df.sort_values("Top1_Score", ascending=True).copy()
out2 = low_df[["Action_ID"] + (["Title"] if "Title" in low_df.columns else []) + ["Match_1_SO_ID", "Top1_Score", "Primary_SO", "Secondary_SO"]].head(show_n)
out2.rename(columns={"Match_1_SO_ID": "System_Top1_SO", "Top1_Score": "System_Top1_Score"}, inplace=True)
st.dataframe(out2, use_container_width=True)

# -----------------------------
# Download
# -----------------------------
st.divider()
st.subheader("Download")

download_df = eval_df.copy()
download_df["Top1_Primary_OK"] = top1_primary_ok.astype(int)
download_df["Top1_PrimaryOrSecondary_OK"] = top1_primary_or_secondary_ok.astype(int)
download_df["Low_Confidence"] = low_conf_mask.astype(int)

# Add per-row precision/recall for a chosen K (optional, choose 3 if available else 1)
chosen_k = 3 if max_k_available >= 3 else 1
download_df[f"Hit@{chosen_k}"] = download_df.apply(lambda r: int(hit_at_k(r, K_COLS, chosen_k)), axis=1)

# Precision/Recall per row (only if declared mapping exists)
pr_vals = download_df.apply(
    lambda r: precision_recall_at_k(r, K_COLS, chosen_k),
    axis=1
)
download_df[f"Precision@{chosen_k}"] = [None if p is None else round(p, 4) for p, _ in pr_vals]
download_df[f"Recall@{chosen_k}"] = [None if rc is None else round(rc, 4) for _, rc in pr_vals]

st.download_button(
    "⬇️ Download evaluation table (CSV)",
    data=download_df.to_csv(index=False).encode("utf-8"),
    file_name="testing_evaluation_results.csv",
    mime="text/csv"
)

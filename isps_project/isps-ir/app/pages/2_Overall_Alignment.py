import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.align_engine import build_so_text, build_action_text, faiss_topk, build_alignment_table


# -----------------------------
# Helpers
# -----------------------------
def clean_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\u00A0", "").strip()

def norm_so_id(x) -> str:
    return clean_str(x).upper()

def agreement_badge(system_top1: str, primary: str, secondary: str) -> str:
    r = norm_so_id(system_top1)
    p = norm_so_id(primary)
    s = norm_so_id(secondary)
    if not p and not s:
        return "—"
    if p and r == p:
        return "✅ System agrees with Primary"
    if s and r == s:
        return "✅ System agrees with Secondary"
    return "⚠️ System mismatch vs document"


# -----------------------------
# Page Title
# -----------------------------
st.title("📊 Synchronization Assessment (System + Document Audit)")

if "strategic_df" not in st.session_state or "action_df" not in st.session_state:
    st.warning("Please upload your Strategic Plan and Action Plan in **Upload & Validate** first.")
    st.stop()

df_so = st.session_state["strategic_df"].copy()
df_a = st.session_state["action_df"].copy()

# -----------------------------
# Layout: main (left) + settings (right)
# -----------------------------
main_col, settings_col = st.columns([4, 1], gap="large")

with settings_col:
    st.markdown(
        "<div style='font-size:18px; font-weight:700; margin-bottom:6px;'>Settings</div>",
        unsafe_allow_html=True
    )

    top_k = st.number_input(
        "Top-K matches",
        min_value=1, max_value=10, value=3, step=1,
        help="How many SO suggestions to return per action (system retrieval)."
    )

    system_threshold = st.number_input(
        "Low confidence threshold (system)",
        min_value=0.0, max_value=1.0, value=0.55, step=0.01, format="%.2f",
        help="Top-1 similarity below this => low confidence retrieval."
    )

    audit_threshold = st.number_input(
        "Audit threshold (document mapping)",
        min_value=0.0, max_value=1.0, value=float(system_threshold), step=0.01, format="%.2f",
        help="Declared Primary/Secondary mapping is considered weak if similarity is below this."
    )

# keep for other pages
st.session_state["weak_threshold"] = float(system_threshold)


@st.cache_resource
def load_model():
    return SentenceTransformer("all-mpnet-base-v2")

model = load_model()

# -----------------------------
# Main: containers for A and B
# -----------------------------
with main_col:
    st.subheader("A) System Alignment (Semantic Retrieval Results)")
    st.caption("System retrieves the best-matching Strategic Objective (Top-1 / Top-K) based on semantic similarity.")

    run_btn = st.button("Run Alignment Scoring")

    # Output placeholders (so results appear under A and B properly)
    a_status = st.empty()
    a_metrics = st.container()
    a_table = st.container()

    st.divider()

    st.subheader("B) Document Audit (Compare System vs Declared Mapping)")
    st.caption("Audits whether the organization’s declared Primary/Secondary mapping is strongly aligned to Action text.")

    b_status = st.empty()
    b_metrics = st.container()
    b_table = st.container()

    st.divider()

    st.subheader("Combined Results (System + Audit)")
    combined_table = st.container()
    download_area = st.container()

    # -----------------------------
    # Run scoring
    # -----------------------------
    if run_btn:
        with st.spinner("Scoring alignment..."):
            # ---- Build texts ----
            so_texts = build_so_text(df_so)
            action_texts = build_action_text(df_a)

            # ---- A) System retrieval (FAISS Top-K) ----
            scores, idxs = faiss_topk(model, so_texts, action_texts, top_k=int(top_k))
            result_df = build_alignment_table(df_a, df_so, scores, idxs)

            top1 = scores[:, 0]
            overall_avg = float(np.mean(top1))
            lowconf_pct = float(np.mean(top1 < float(system_threshold))) * 100

            # Save partial (system) for other pages
            st.session_state["alignment_result_df"] = result_df
            st.session_state["top1_scores"] = top1

        # Render A outputs INSIDE A containers
        a_status.success("✅ System alignment scoring complete.")
        with a_metrics:
            m1, m2, m3 = st.columns(3)
            m1.metric("System Avg Top-1 Similarity", f"{overall_avg:.3f}")
            m2.metric("System Low-confidence %", f"{lowconf_pct:.1f}%")
            m3.metric("Actions Scored", f"{len(df_a)}")

        with a_table:
            st.markdown("**System Top Matches (Top-1 shown + Top-K columns in table)**")
            st.dataframe(result_df, use_container_width=True)

        # ---- B) Document audit ----
        with st.spinner("Running document audit..."):
            # Basic checks
            if "SO_ID" not in df_so.columns:
                b_status.error("Strategic plan missing required column: SO_ID")
                st.stop()
            if "Action_ID" not in df_a.columns:
                b_status.error("Action plan missing required column: Action_ID")
                st.stop()

            df_so["SO_ID"] = df_so["SO_ID"].map(clean_str)
            df_a["Action_ID"] = df_a["Action_ID"].map(clean_str)

            primary_col = "Primary_SO"
            secondary_col = "Secondary_SO"
            if primary_col not in df_a.columns:
                df_a[primary_col] = ""
            if secondary_col not in df_a.columns:
                df_a[secondary_col] = ""

            df_a[primary_col] = df_a[primary_col].map(clean_str)
            df_a[secondary_col] = df_a[secondary_col].map(clean_str)

            # Embed once (normalized => cosine = dot)
            so_emb = model.encode(so_texts, normalize_embeddings=True)
            a_emb = model.encode(action_texts, normalize_embeddings=True)

            so_id_to_idx = {norm_so_id(sid): i for i, sid in enumerate(df_so["SO_ID"].tolist())}

            primary_scores, secondary_scores = [], []
            audit_target, audit_target_score, audit_strength = [], [], []

            for i in range(len(df_a)):
                p = norm_so_id(df_a.iloc[i].get(primary_col, ""))
                s = norm_so_id(df_a.iloc[i].get(secondary_col, ""))

                ps = np.nan
                ss = np.nan
                if p and p in so_id_to_idx:
                    ps = float(np.dot(a_emb[i], so_emb[so_id_to_idx[p]]))
                if s and s in so_id_to_idx:
                    ss = float(np.dot(a_emb[i], so_emb[so_id_to_idx[s]]))

                primary_scores.append(ps)
                secondary_scores.append(ss)

                # Audit target = Primary if exists else Secondary
                if p:
                    tgt, tgt_score = p, ps
                elif s:
                    tgt, tgt_score = s, ss
                else:
                    tgt, tgt_score = "", np.nan

                audit_target.append(tgt)
                audit_target_score.append(tgt_score)

                if np.isnan(tgt_score):
                    audit_strength.append("—")
                elif tgt_score >= float(audit_threshold):
                    audit_strength.append("✅ Declared mapping strong")
                else:
                    audit_strength.append("⚠️ Declared mapping weak")

            # Add audit columns onto result_df
            result_df["Primary_SO_ID"] = df_a.get(primary_col, "")
            result_df["Secondary_SO_ID"] = df_a.get(secondary_col, "")
            result_df["Primary_SO_Score"] = [round(x, 3) if not np.isnan(x) else np.nan for x in primary_scores]
            result_df["Secondary_SO_Score"] = [round(x, 3) if not np.isnan(x) else np.nan for x in secondary_scores]
            result_df["Audit_Target_SO_ID"] = audit_target
            result_df["Audit_Target_Score"] = [round(x, 3) if not np.isnan(x) else np.nan for x in audit_target_score]
            result_df["Audit_Strength"] = audit_strength

            if "Match_1_SO_ID" in result_df.columns:
                result_df["System_vs_Document"] = [
                    agreement_badge(
                        result_df.iloc[i].get("Match_1_SO_ID", ""),
                        result_df.iloc[i].get("Primary_SO_ID", ""),
                        result_df.iloc[i].get("Secondary_SO_ID", "")
                    )
                    for i in range(len(result_df))
                ]
            else:
                result_df["System_vs_Document"] = "—"

            # Audit metrics
            audit_scores = pd.to_numeric(result_df["Audit_Target_Score"], errors="coerce")
            audit_weak_pct = float((audit_scores < float(audit_threshold)).mean()) * 100
            audit_avg = float(audit_scores.mean()) if audit_scores.notna().any() else np.nan
            mismatch_pct = float((result_df["System_vs_Document"].astype(str).str.startswith("⚠️")).mean()) * 100

            # Save final DF (with audit cols) for other pages
            st.session_state["alignment_result_df"] = result_df

        # Render B outputs INSIDE B containers
        b_status.success("✅ Document audit complete.")
        with b_metrics:
            bm1, bm2, bm3 = st.columns(3)
            bm1.metric("Audit Avg Similarity (Declared)", f"{audit_avg:.3f}" if not np.isnan(audit_avg) else "—")
            bm2.metric("Audit Weak %", f"{audit_weak_pct:.1f}%")
            bm3.metric("System↔Doc Mismatch %", f"{mismatch_pct:.1f}%")

        with b_table:
            st.markdown("**Audit Columns (Declared mapping quality + agreement with system)**")
            show_cols = [
                "Action_ID", "Action_Title",
                "Match_1_SO_ID", "Match_1_Score",
                "Primary_SO_ID", "Primary_SO_Score",
                "Secondary_SO_ID", "Secondary_SO_Score",
                "Audit_Target_SO_ID", "Audit_Target_Score", "Audit_Strength",
                "System_vs_Document"
            ]
            existing = [c for c in show_cols if c in result_df.columns]
            st.dataframe(result_df[existing], use_container_width=True)

        # Combined table + download
        with combined_table:
            st.dataframe(result_df, use_container_width=True)

        with download_area:
            st.download_button(
                "⬇️ Download results (CSV)",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="synchronization_assessment_results.csv",
                mime="text/csv"
            )

    else:
        a_status.info("Click **Run Alignment Scoring** to compute system alignment and document audit.")
        b_status.info("Audit results will appear after scoring.")

# app/pages/5_Executive_Summary.py

import os
import sys
import re
import streamlit as st
import pandas as pd
from langchain_ollama import OllamaLLM

# --- sys.path fix so imports work in Streamlit multipage ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.title("🧾 Executive Summary")

# -----------------------------
# Preconditions / Session checks
# -----------------------------
need_keys = ["strategic_df", "action_df", "alignment_result_df"]
missing = [k for k in need_keys if k not in st.session_state]
if missing:
    st.warning(
        "Please complete these steps first:\n"
        "1) Upload files in **Upload & Validate**\n"
        "2) Run scoring in **Overall Alignment**"
    )
    st.stop()

df_so = st.session_state["strategic_df"].copy()
df_a = st.session_state["action_df"].copy()
df_res = st.session_state["alignment_result_df"].copy()

# -----------------------------
# Helpers
# -----------------------------
def clean_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\u00A0", "").strip()

def norm_so_id(x: str) -> str:
    return clean_str(x).upper()

def mismatch_badge(retrieved: str, primary: str, secondary: str) -> str:
    """Declared mapping check: does retrieved SO match primary or secondary?"""
    if not primary and not secondary:
        return "—"
    r = norm_so_id(retrieved)
    p = norm_so_id(primary)
    s = norm_so_id(secondary)
    if p and r == p:
        return "Matches Primary"
    if s and r == s:
        return "Matches Secondary"
    return "Mismatch"

def clean_model_noise(text: str) -> str:
    """
    Remove bracket tokens like [SMARTBOARD] and compress blank lines.
    """
    if not text:
        return ""
    # Remove bracket tags: [....]
    text = re.sub(r"\[[^\]]+\]", "", text)
    # Normalize whitespace
    text = text.replace("\r\n", "\n")
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return "\n".join(lines).strip()

def build_data_block(
    actions_count: int,
    avg_top1: float,
    low_conf_pct: float,
    mismatch_pct: float,
    threshold: float,
    low_conf_examples: list[str],
    main_so_summary: list[dict]
) -> str:
    """
    Keep DATA short & numeric to reduce hallucination.
    """
    lines = []
    lines.append(f"Actions: {actions_count}")
    lines.append(f"System_Avg_Top1_Similarity: {avg_top1:.3f}")
    lines.append(f"Low_Confidence_Threshold: {threshold:.2f}")
    lines.append(f"Low_Confidence_Percentage: {low_conf_pct:.1f}%")
    lines.append(f"Declared_vs_System_Mismatch_Percentage: {mismatch_pct:.1f}%")

    lines.append("")
    lines.append("Top_Main_SO_By_Volume (allowed for Strengths line):")
    if main_so_summary:
        for row in main_so_summary[:5]:
            lines.append(
                f"- {row['main_so']}: actions={row['count']}, avg_top1={row['avg']:.3f}, low_conf%={row['weak_pct']:.1f}"
            )
    else:
        lines.append("None")

    lines.append("")
    lines.append("Low_Confidence_Action_Examples (allowed for Risks examples):")
    if low_conf_examples:
        for ex in low_conf_examples[:5]:
            lines.append(f"- {ex}")
    else:
        lines.append("None")

    return "\n".join(lines).strip()

def build_onecall_prompt(data_block: str) -> str:
    """
    Single call, single combined output (NOT two topics).
    Force strict formatting with markers and allowed lists.
    """
    return f"""
You must generate ONE combined "Executive Summary" output using ONLY the DATA below.

ABSOLUTE RULES:
- Use ONLY numbers and items that appear in DATA.
- Do NOT invent trends (no "increase/decrease").
- Do NOT invent outcomes (no ROI, customer satisfaction, brand recognition).
- Do NOT suggest solutions (no training/software/automation ideas).
- Do NOT output placeholder text like "<...>".
- Do NOT output anything inside [] brackets.
- Keep it short and readable.

FORMAT (must follow exactly):
METRICS:
- Actions evaluated: <short meaning>
- System Avg Top-1 similarity: <short meaning>
- Low-confidence threshold: <short meaning>
- % Low-confidence actions: <short meaning>
- Declared vs System mismatch %: <short meaning>
- What to review next: <1 short sentence>

SUMMARY:
Overall Snapshot: <1 sentence using only DATA>
Strengths (from data): <1 sentence using ONLY the Main_SO names from Top_Main_SO_By_Volume>
Risks / Misalignments (from data): <1 sentence using low-confidence% + mismatch% + up to 3 Action_ID examples from Low_Confidence_Action_Examples>
Next-Quarter Focus: <1 sentence saying to review low-confidence actions + mismatches first; no solutions>

DATA:
{data_block}
""".strip()

def parse_combined_output(text: str) -> tuple[str, str]:
    """
    Returns (metrics_block, summary_block).
    Expects:
    METRICS:
    ...
    SUMMARY:
    ...
    """
    t = clean_model_noise(text or "")
    if not t:
        return "", ""

    # Find METRICS and SUMMARY markers
    m = re.split(r"^SUMMARY:\s*$", t, flags=re.MULTILINE, maxsplit=1)
    if len(m) != 2:
        return "", ""

    metrics_part = m[0].strip()
    summary_part = m[1].strip()

    # Remove "METRICS:" header
    metrics_part = re.sub(r"^METRICS:\s*", "", metrics_part, flags=re.IGNORECASE).strip()
    summary_part = summary_part.strip()

    return metrics_part, summary_part

def is_valid_metrics(metrics_txt: str) -> bool:
    if not metrics_txt:
        return False
    required = [
        "- Actions evaluated:",
        "- System Avg Top-1 similarity:",
        "- Low-confidence threshold:",
        "- % Low-confidence actions:",
        "- Declared vs System mismatch %:",
        "- What to review next:"
    ]
    lines = [ln.strip() for ln in metrics_txt.splitlines() if ln.strip()]
    if len(lines) < 6:
        return False
    for r in required:
        if not any(ln.startswith(r) for ln in lines):
            return False
    # Block forbidden words
    bad = ["roi", "customer satisfaction", "brand recognition", "increase", "decrease", "<"]
    if any(b in metrics_txt.lower() for b in bad):
        return False
    return True

def is_valid_summary(summary_txt: str) -> bool:
    if not summary_txt:
        return False
    lines = [ln.strip() for ln in summary_txt.splitlines() if ln.strip()]
    if len(lines) != 4:
        return False
    required = [
        "Overall Snapshot:",
        "Strengths (from data):",
        "Risks / Misalignments (from data):",
        "Next-Quarter Focus:"
    ]
    for i, r in enumerate(required):
        if not lines[i].startswith(r):
            return False

    # Strengths must not mention Action_IDs
    if re.search(r"\bA\d{3}\b", lines[1]):
        return False

    # Block forbidden hallucinations
    bad = ["roi", "customer satisfaction", "brand recognition", "increase", "decrease", "<", "["]
    if any(b in summary_txt.lower() for b in bad):
        return False

    return True

def data_only_metrics_fallback(
    actions_count: int,
    avg_top1: float,
    low_conf_pct: float,
    mismatch_pct: float,
    threshold: float
) -> str:
    return (
        f"- Actions evaluated: {actions_count} actions were checked.\n"
        f"- System Avg Top-1 similarity: average best-match similarity across actions is {avg_top1:.3f}.\n"
        f"- Low-confidence threshold: scores below {threshold:.2f} are treated as low-confidence.\n"
        f"- % Low-confidence actions: {low_conf_pct:.1f}% of actions are below the threshold.\n"
        f"- Declared vs System mismatch %: {mismatch_pct:.1f}% of system Top-1 matches differ from declared Primary/Secondary.\n"
        f"- What to review next: check low-confidence and mismatched actions first (see expanders above)."
    )

def data_only_exec_fallback(
    actions_count: int,
    avg_top1: float,
    low_conf_pct: float,
    mismatch_pct: float,
    threshold: float,
    main_so_summary: list[dict],
    low_conf_examples: list[str]
) -> str:
    mains = [x["main_so"] for x in main_so_summary[:3]] if main_so_summary else []
    ex_ids = [e.split("—")[0].strip() for e in low_conf_examples[:3]] if low_conf_examples else []
    return (
        f"Overall Snapshot: Actions={actions_count}; Avg Top-1={avg_top1:.3f}; Low-confidence={low_conf_pct:.1f}% (thr={threshold:.2f}); Mismatch={mismatch_pct:.1f}%\n"
        f"Strengths (from data): {', '.join(mains) if mains else 'Not provided'}\n"
        f"Risks / Misalignments (from data): Low-confidence={low_conf_pct:.1f}%, mismatch={mismatch_pct:.1f}%, examples={', '.join(ex_ids) if ex_ids else 'None'}\n"
        f"Next-Quarter Focus: Review low-confidence actions and mismatched declared mappings (prioritize listed examples)."
    )

# -----------------------------
# Prepare metrics from computed results
# -----------------------------
weak_threshold = float(st.session_state.get("weak_threshold", 0.55))

df_res = df_res.copy()
df_res["Match_1_Score"] = pd.to_numeric(df_res.get("Match_1_Score", 0.0), errors="coerce").fillna(0.0)
df_res["Match_1_SO_ID"] = df_res.get("Match_1_SO_ID", "").astype(str).map(clean_str)

actions_count = int(len(df_res))
avg_top1 = float(df_res["Match_1_Score"].mean())
low_conf_pct = float((df_res["Match_1_Score"] < weak_threshold).mean() * 100)

# Declared vs system mismatch %
df_a2 = df_a.copy()
for c in ["Action_ID", "Primary_SO", "Secondary_SO", "Title"]:
    if c in df_a2.columns:
        df_a2[c] = df_a2[c].map(clean_str)

merged = df_res.merge(df_a2[["Action_ID", "Primary_SO", "Secondary_SO"]], on="Action_ID", how="left")
merged["Declared_Check"] = merged.apply(
    lambda r: mismatch_badge(r.get("Match_1_SO_ID", ""), r.get("Primary_SO", ""), r.get("Secondary_SO", "")),
    axis=1
)
mismatch_pct = float((merged["Declared_Check"] == "Mismatch").mean() * 100)

# Main_SO summary by volume (if available)
df_so2 = df_so.copy()
if "SO_ID" in df_so2.columns:
    df_so2["SO_ID"] = df_so2["SO_ID"].astype(str).map(lambda x: clean_str(x).upper())

for col in ["Main_SO", "Strategic_Theme"]:
    if col in df_so2.columns:
        df_so2[col] = df_so2[col].replace("", pd.NA).ffill()

merged2 = merged.copy()
merged2["Match_1_SO_ID"] = merged2["Match_1_SO_ID"].map(lambda x: clean_str(x).upper())

main_so_summary = []
if "Main_SO" in df_so2.columns and "SO_ID" in df_so2.columns:
    merged2 = merged2.merge(df_so2[["SO_ID", "Main_SO"]], left_on="Match_1_SO_ID", right_on="SO_ID", how="left")
    if "Main_SO" in merged2.columns:
        grp = merged2.groupby("Main_SO", dropna=True).agg(
            count=("Action_ID", "count"),
            avg=("Match_1_Score", "mean"),
            weak_pct=("Match_1_Score", lambda s: float((s < weak_threshold).mean() * 100)),
        ).reset_index().sort_values(["count", "avg"], ascending=[False, False])

        for _, r in grp.head(10).iterrows():
            main_so_summary.append({
                "main_so": clean_str(r["Main_SO"]) if pd.notna(r["Main_SO"]) else "Not provided",
                "count": int(r["count"]),
                "avg": float(r["avg"]),
                "weak_pct": float(r["weak_pct"]),
            })

# Low-confidence examples (Action_ID — Title)
low_conf_ids = df_res.loc[df_res["Match_1_Score"] < weak_threshold, "Action_ID"].astype(str).tolist()
low_conf_examples = []
if low_conf_ids and "Title" in df_a2.columns:
    tmap = dict(zip(df_a2["Action_ID"], df_a2["Title"]))
    for aid in low_conf_ids[:10]:
        title = tmap.get(aid, "")
        low_conf_examples.append(f"{aid} — {title}".strip())

# -----------------------------
# UI Snapshot
# -----------------------------
st.caption(f"Low-confidence threshold (from Overall Alignment): **{weak_threshold:.2f}**")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Actions", f"{actions_count}")
m2.metric("System Avg Top-1", f"{avg_top1:.3f}")
m3.metric("% Low-confidence", f"{low_conf_pct:.1f}%")
m4.metric("Declared vs System mismatch", f"{mismatch_pct:.1f}%")

with st.expander("📌 Main_SO summary (system Top-1 grouped)") :
    if main_so_summary:
        st.dataframe(pd.DataFrame(main_so_summary), use_container_width=True)
    else:
        st.write("Not provided (Main_SO column not available).")

with st.expander("⚠️ Low-confidence action examples"):
    if low_conf_examples:
        st.write("\n".join([f"- {x}" for x in low_conf_examples[:10]]))
    else:
        st.write("None (no actions below the threshold).")

# -----------------------------
# One-click combined generation
# -----------------------------
st.subheader("Generate Executive Summary (One click)")

model_choice = st.selectbox("Ollama model", ["qwen2:0.5b"], index=0)
show_prompt = st.checkbox("Show prompt (debug)", value=False)

data_block = build_data_block(
    actions_count=actions_count,
    avg_top1=avg_top1,
    low_conf_pct=low_conf_pct,
    mismatch_pct=mismatch_pct,
    threshold=weak_threshold,
    low_conf_examples=low_conf_examples,
    main_so_summary=main_so_summary
)

prompt = build_onecall_prompt(data_block)
if show_prompt:
    st.code(prompt)

if st.button("✨ Generate Executive Summary (LLM)", type="primary"):
    llm = OllamaLLM(
        model=model_choice,
        options={
            "num_ctx": 768,
            "num_predict": 220,  # keep moderate
            "temperature": 0.0,
            "top_p": 0.7,
            "repeat_penalty": 1.2,
        }
    )

    with st.spinner("Generating with Ollama..."):
        try:
            raw = llm.invoke(prompt)
        except Exception as e:
            st.error(f"Ollama call failed: {e}")
            raw = ""

    raw = clean_model_noise(clean_str(raw))
    metrics_txt, summary_txt = parse_combined_output(raw)

    # Validate & fallback
    if not is_valid_metrics(metrics_txt):
        #st.caption("Model output for metrics explanation looked unsupported. Showing data-only explanation instead.")
        metrics_txt = data_only_metrics_fallback(actions_count, avg_top1, low_conf_pct, mismatch_pct, weak_threshold)

    if not is_valid_summary(summary_txt):
        #st.caption("Model output for summary looked unsupported. Showing data-only executive summary instead.")
        summary_txt = data_only_exec_fallback(
            actions_count, avg_top1, low_conf_pct, mismatch_pct, weak_threshold, main_so_summary, low_conf_examples
        )

    st.success("Executive Summary generated.")

    # Single combined display (NOT two topics)
    st.markdown("### Executive Summary")
    st.markdown("**Metrics explanation**")
    st.markdown(metrics_txt)

    st.markdown("**Summary**")
    st.text(summary_txt)

    # Save for download
    combined = (
        "METRICS:\n" + metrics_txt.strip() + "\n\n"
        "SUMMARY:\n" + summary_txt.strip()
    )

    st.session_state["last_exec_combined"] = combined

# -----------------------------
# Download (single file)
# -----------------------------
st.divider()
st.subheader("Download")

if "last_exec_combined" in st.session_state:
    st.download_button(
        "⬇️ Download Executive Summary (TXT)",
        data=st.session_state["last_exec_combined"].encode("utf-8"),
        file_name="executive_summary.txt",
        mime="text/plain"
    )
else:
    st.caption("Generate once to enable download.")

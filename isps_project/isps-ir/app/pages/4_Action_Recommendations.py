# app/pages/4_Action_Recommendations.py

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

st.title("🛠️ Action Recommendations")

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

def safe_get(row: pd.Series, col: str) -> str:
    if col not in row or pd.isna(row[col]):
        return ""
    return clean_str(row[col])

def norm_so_id(x: str) -> str:
    return clean_str(x).upper()

def detect_k_columns(df: pd.DataFrame):
    ks = []
    i = 1
    while True:
        so_col = f"Match_{i}_SO_ID"
        title_col = f"Match_{i}_SO_Title"
        score_col = f"Match_{i}_Score"
        if so_col in df.columns and score_col in df.columns:
            ks.append((i, so_col, title_col, score_col))
            i += 1
        else:
            break
    return ks

def mismatch_badge(retrieved: str, primary: str, secondary: str) -> str:
    if not primary and not secondary:
        return "—"
    r = norm_so_id(retrieved)
    p = norm_so_id(primary)
    s = norm_so_id(secondary)
    if p and r == p:
        return "✅ Matches Primary mapping"
    if s and r == s:
        return "✅ Matches Secondary mapping"
    return "⚠️ Different from declared mapping"

def pick_target_so_id(
    retrieved_so: str,
    retrieved_score: float,
    primary_so: str,
    weak_threshold: float,
    df_so_: pd.DataFrame
):
    """
    Recommendation target selection:
    - If system similarity is LOW and Primary_SO exists -> use Primary_SO (declared mapping)
    - Else use system retrieved Top-1
    """
    retrieved_so_n = norm_so_id(retrieved_so)
    primary_so_n = norm_so_id(primary_so)

    primary_exists = False
    if primary_so_n:
        primary_exists = not df_so_[df_so_["SO_ID"].astype(str) == primary_so_n].empty

    if (retrieved_score < weak_threshold) and primary_so_n and primary_exists:
        return primary_so_n, "Used declared Primary mapping because system confidence is low"
    return retrieved_so_n, "Used system Top-1 because confidence is acceptable"

def build_context(action_row: pd.Series, fixed_target: dict, weak_threshold: float) -> str:
    lines = []
    lines.append("=== ACTION ===")
    lines.append(f"Action_ID: {safe_get(action_row, 'Action_ID')}")
    lines.append(f"Title: {safe_get(action_row, 'Title')}")
    lines.append(f"Description: {safe_get(action_row, 'Description')}")
    lines.append(f"Timeline: {safe_get(action_row, 'Timeline')}")
    lines.append(f"Deliverable: {safe_get(action_row, 'Deliverable')}")
    lines.append(f"Linked_KPIs: {safe_get(action_row, 'Linked_KPIs')}")
    primary = safe_get(action_row, "Primary_SO")
    secondary = safe_get(action_row, "Secondary_SO")
    if primary or secondary:
        lines.append(f"Declared Primary_SO: {primary}")
        lines.append(f"Declared Secondary_SO: {secondary}")
    lines.append("")
    lines.append("=== TARGET SO (FIXED) ===")
    lines.append(f"SO_ID: {fixed_target.get('SO_ID','')}")
    lines.append(f"SO Title: {fixed_target.get('Title','')}")
    lines.append(f"SO Objective: {fixed_target.get('Objective','')}")
    lines.append(f"SO KPIs: {fixed_target.get('KPIs','')}")
    lines.append(f"(System Top-1 similarity: {fixed_target.get('Score', 0):.3f} | low-confidence threshold: {weak_threshold:.2f})")
    return "\n".join(lines).strip()

def dedupe_if_looping(text: str) -> str:
    t = str(text).strip()
    if not t:
        return t
    # If it repeats the main section, cut after first full pass
    marker = "B) Improvement Recommendation:"
    if t.count(marker) > 1:
        first = t.find(marker)
        second = t.find(marker, first + len(marker))
        return t[:second].strip()
    return t

def sanitize_llm_output(text: str) -> str:
    """
    Remove prompt-echo artifacts, debug blocks, and extra sections.
    Keep only A) and B) sections.
    """
    if not text:
        return ""

    t = str(text).strip()

    # Hard cut: remove anything after common leaked markers
    for marker in [
        "SHORT TEXTS", "Short Texts", "DATA (use this", "FULL_CONTEXT:", "ACTION_TEXT:", "TARGET_SO_TEXT:",
        "C) ", "C) Systematic Alignment"
    ]:
        if marker in t:
            t = t.split(marker, 1)[0].strip()

    # Remove placeholder tokens if any
    t = t.replace("<1–2 bullets>", "").replace("<bullet>", "").replace("<text>", "")

    # Ensure only A and B exist (if model adds junk above A)
    a_idx = t.find("A) Match Explanation:")
    if a_idx != -1:
        t = t[a_idx:].strip()

    # If B missing, keep as-is (still show whatever it produced)
    return t.strip()

def split_sections(out: str):
    """
    Split output into A and B sections for nicer UI.
    """
    a = ""
    b = ""
    if "A) Match Explanation:" in out and "B) Improvement Recommendation:" in out:
        a = out.split("A) Match Explanation:", 1)[1].split("B) Improvement Recommendation:", 1)[0].strip()
        b = out.split("B) Improvement Recommendation:", 1)[1].strip()
    else:
        # fallback: show everything in B
        b = out.strip()
    return a, b

def build_prompt_expl_plus_reco(action_text: str, so_text: str, context_text: str, fixed_so_id: str) -> str:
    """
    Single call: explanation + recommendation.
    Prompt is designed to NOT echo instructions or show debug text.
    """
    return f"""
You are a strategy alignment assistant.

Do NOT repeat or quote any instruction text.
Do NOT include any debug blocks, and do NOT include any section named "Short Texts", "DATA", or "CONTEXT".
Do NOT output placeholders like "<bullet>".
If something is missing, write: Not provided.

Return ONLY this structure:

A) Match Explanation:
<2–3 sentences explaining overlap between the Action and the Target SO, referencing 2–3 shared terms>

B) Improvement Recommendation:
1) Diagnosis:
- <bullet>
- <bullet>

2) Improved Action:
- Revised Title: <text>
- Revised Description: <text>
- Revised Timeline: <text>
- Revised Deliverable: <text>
- KPI Linkage: <text>  (use SO KPIs if possible, else add ONE measurable KPI)

3) Optional Missing Action:
None OR <one line>

TARGET_SO_ID (fixed): {fixed_so_id}

ACTION_TEXT:
{action_text}

TARGET_SO_TEXT:
{so_text}

FULL_CONTEXT:
{context_text}
""".strip()

@st.cache_resource
def get_llm(model_name: str):
    # Cache client: prevents re-init overhead
    return OllamaLLM(
        model=model_name,
        options={
            "num_ctx": 384,
            "num_predict": 140,
            "temperature": 0.15
        }
    )

# -----------------------------
# Data cleanup
# -----------------------------
for col in ["Main_SO", "Strategic_Theme"]:
    if col in df_so.columns:
        df_so[col] = df_so[col].replace("", pd.NA).ffill()

if "SO_ID" in df_so.columns:
    df_so["SO_ID"] = df_so["SO_ID"].map(lambda x: clean_str(x).upper())

for c in ["Action_ID"]:
    if c in df_a.columns:
        df_a[c] = df_a[c].map(clean_str)
    if c in df_res.columns:
        df_res[c] = df_res[c].map(clean_str)

weak_threshold = float(st.session_state.get("weak_threshold", 0.55))
st.caption(f"Using low-confidence threshold from Overall Alignment: **{weak_threshold:.2f}**")

K_COLS = detect_k_columns(df_res)
if not K_COLS:
    st.error("No Match_* columns found in alignment results. Please re-run Overall Alignment scoring.")
    st.stop()

# -----------------------------
# UI controls
# -----------------------------
st.subheader("Controls")
c1, c2 = st.columns([1.4, 1.0])

with c1:
    low_conf_only = st.checkbox("Show low-confidence actions only (system)", value=True)
    st.caption("Low-confidence = system Top-1 similarity is below the threshold.")

with c2:
    model_choice = st.selectbox("Model", ["qwen2:0.5b"], index=0)

tmp = df_res.copy()
tmp["Match_1_Score"] = pd.to_numeric(tmp.get("Match_1_Score", 0.0), errors="coerce").fillna(0.0)
if low_conf_only:
    tmp = tmp[tmp["Match_1_Score"] < weak_threshold].copy()

# Create label
if "Action_Title" not in tmp.columns and "Title" in df_a.columns:
    tmp = tmp.merge(df_a[["Action_ID", "Title"]], on="Action_ID", how="left")
    tmp["Action_Title"] = tmp["Title"].fillna("")

tmp["label"] = tmp["Action_ID"].astype(str) + " — " + tmp.get("Action_Title", tmp["Action_ID"]).astype(str)
labels = tmp["label"].tolist()
if not labels:
    st.info("No actions found for the current filter. Try disabling the low-confidence filter or lowering threshold.")
    st.stop()

selected_label = st.selectbox(" Select an Action to improve", labels)
selected_action_id = selected_label.split(" — ")[0].strip()

# Find action + result rows
a_match = df_a[df_a["Action_ID"].astype(str) == str(selected_action_id)]
r_match = df_res[df_res["Action_ID"].astype(str) == str(selected_action_id)]
if a_match.empty or r_match.empty:
    st.error("Selected action not found in uploaded data / alignment results.")
    st.stop()

action_row = a_match.iloc[0]
res_row = r_match.iloc[0]

retrieved_top1_so = clean_str(safe_get(res_row, "Match_1_SO_ID")).upper()
retrieved_top1_score = float(pd.to_numeric(res_row.get("Match_1_Score", 0.0), errors="coerce") or 0.0)

primary_so = clean_str(safe_get(action_row, "Primary_SO")).upper()
secondary_so = clean_str(safe_get(action_row, "Secondary_SO")).upper()

target_so_id, target_reason = pick_target_so_id(
    retrieved_so=retrieved_top1_so,
    retrieved_score=retrieved_top1_score,
    primary_so=primary_so,
    weak_threshold=weak_threshold,
    df_so_=df_so
)

# Build fixed target details
target_row = df_so[df_so["SO_ID"].astype(str) == str(target_so_id)]
if target_row.empty:
    fixed_target = {
        "SO_ID": target_so_id,
        "Title": "",
        "Objective": "",
        "Rationale": "",
        "KPIs": "",
        "Main_SO": "",
        "Strategic_Theme": "",
        "Score": retrieved_top1_score,
    }
else:
    tr = target_row.iloc[0]
    fixed_target = {
        "SO_ID": safe_get(tr, "SO_ID"),
        "Title": safe_get(tr, "Title"),
        "Objective": safe_get(tr, "Objective"),
        "Rationale": safe_get(tr, "Rationale"),
        "KPIs": safe_get(tr, "KPIs"),
        "Main_SO": safe_get(tr, "Main_SO"),
        "Strategic_Theme": safe_get(tr, "Strategic_Theme"),
        "Score": retrieved_top1_score,
    }

# -----------------------------
# Evaluation Snapshot
# -----------------------------
st.subheader(" Evaluation Snapshot")
e1, e2, e3, e4 = st.columns([1.1, 1.1, 1.2, 1.4])
e1.metric("System Top-1 SO", retrieved_top1_so or "—")
e2.metric("System Similarity", f"{retrieved_top1_score:.3f}")
e3.metric("Declared Primary / Secondary", f"{primary_so or '—'} / {secondary_so or '—'}")
e4.write(f"**Declared mapping check:** {mismatch_badge(retrieved_top1_so, primary_so, secondary_so)}")

is_low_conf = retrieved_top1_score < weak_threshold
target_source = "Declared Primary mapping" if "declared" in target_reason.lower() else "System Top-1 retrieval"

msg = (
    f"**Recommendation target selected:** `{fixed_target['SO_ID']}` ({target_source})\n\n"
    f"**Why this target was used:** {target_reason}.\n\n"
)
if is_low_conf:
    msg += (
        f"**What this means:** System similarity **{retrieved_top1_score:.3f}** is below the low-confidence threshold "
        f"**{weak_threshold:.2f}**, so recommendations are grounded on the **declared Primary_SO** to avoid using a weak retrieval."
    )
else:
    msg += (
        f"**What this means:** System similarity **{retrieved_top1_score:.3f}** is above the threshold "
        f"**{weak_threshold:.2f}**, so recommendations are grounded on the system’s **Top-1 retrieved SO**."
    )
st.info(msg)

# -----------------------------
# Generate Recommendation (ONE CALL)
# -----------------------------
st.subheader("Generate Recommendation")
#st.caption("One-step generation (explanation + recommendation) is faster and more reliable on CPU machines.")

show_debug = st.checkbox("Show context used (debug)", value=False)
generate_btn = st.button("✨ Generate Improvement Recommendation", type="primary")

if generate_btn:
    action_text_for_expl = " | ".join([
        f"Title: {safe_get(action_row,'Title')}",
        f"Description: {safe_get(action_row,'Description')}",
        f"Linked_KPIs: {safe_get(action_row,'Linked_KPIs')}",
    ])

    so_text_for_expl = " | ".join([
        f"Title: {fixed_target.get('Title','')}",
        f"Objective: {fixed_target.get('Objective','')}",
        f"KPIs: {fixed_target.get('KPIs','')}",
    ])

    context_text = build_context(action_row, fixed_target, weak_threshold)
    prompt_text = build_prompt_expl_plus_reco(
        action_text=action_text_for_expl,
        so_text=so_text_for_expl,
        context_text=context_text,
        fixed_so_id=fixed_target["SO_ID"]
    )

    llm = get_llm(model_choice)

    with st.spinner("Generating explanation + recommendation with Ollama..."):
        try:
            raw = llm.invoke(prompt_text)
        except Exception as e:
            st.error(f"Ollama call failed: {e}")
            st.stop()

    out = dedupe_if_looping(raw)
    out = sanitize_llm_output(out)

    a_sec, b_sec = split_sections(out)

    st.success("Recommendation generated.")

    st.markdown("## ✅ Match Explanation")
    st.write(a_sec if a_sec else "Not provided.")

    st.markdown("## ✨ Improvement Recommendation")
    st.markdown(b_sec if b_sec else "Not provided.")

    if show_debug:
        with st.expander("🔍 Context used (debug)"):
            st.text(context_text)

    st.session_state["last_improvement_suggestion"] = {
        "Action_ID": selected_action_id,
        "System_Top1_SO": retrieved_top1_so,
        "System_Top1_Score": retrieved_top1_score,
        "Declared_Primary_SO": primary_so,
        "Declared_Secondary_SO": secondary_so,
        "Recommendation_Target_SO": fixed_target["SO_ID"],
        "Target_Selection_Reason": target_reason,
        "Recommendation_Output": str(out),
        "Model": model_choice
    }

# -----------------------------
# Download
# -----------------------------
st.divider()
st.subheader("Download")

if "last_improvement_suggestion" in st.session_state:
    rec = st.session_state["last_improvement_suggestion"]
    out_df = pd.DataFrame([rec])
    st.download_button(
        "⬇️ Download last recommendation (CSV)",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name=f"recommendation_{rec.get('Action_ID','')}.csv",
        mime="text/csv"
    )
else:
    st.info("Generate a recommendation to enable download.")

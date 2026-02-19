import streamlit as st
import pandas as pd
import re
from pathlib import Path

st.title("📤 Upload & Validate Plans")

# ----------------------------
# Required columns (minimum)
# ----------------------------
REQUIRED_STRATEGIC_COLS = {"SO_ID", "Title", "Objective"}  # KPIs/Rationale can be optional but recommended
REQUIRED_ACTION_COLS = {"Action_ID", "Title", "Description", "Timeline"}

# Optional-but-useful columns (we will not fail if missing)
OPTIONAL_STRATEGIC_COLS = {"KPIs", "Rationale", "Main_SO", "Strategic_Theme", "Serial_No", "serial_no"}
OPTIONAL_ACTION_COLS = {"Deliverable", "Linked_KPIs", "Primary_SO", "Secondary_SO", "Responsible_Person", "Responsible_Department", "serial_no", "Serial_No"}

# ----------------------------
# Helpers
# ----------------------------
def norm_col(name: str) -> str:
    """
    Normalize column name so variations match:
    - "Serial No" == "Serial_No" == "serial no" == "Serial-No"
    """
    name = str(name).strip()
    name = re.sub(r"\s+", " ", name)
    name = name.lower()
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-z0-9_]", "", name)  # keep only letters, digits, underscore
    return name

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean typical Excel artifacts."""
    df = df.copy()

    # Strip column names
    df.columns = [str(c).strip() for c in df.columns]

    # Drop columns like "Unnamed: 0"
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", na=False)]

    # Drop fully empty rows
    df = df.dropna(how="all")

    return df

def find_header_row_in_excel(uploaded_file, sheet_name: str, required_cols: set, max_scan: int = 40):
    """
    Read sheet with header=None and scan rows to find one that contains all required columns.
    Returns 0-based header row index, or None.
    """
    df_raw = pd.read_excel(uploaded_file, sheet_name=sheet_name, header=None)
    required_norm = {norm_col(c) for c in required_cols}

    rows_to_scan = min(max_scan, len(df_raw))
    for i in range(rows_to_scan):
        row_vals = df_raw.iloc[i].tolist()
        row_norm = {norm_col(v) for v in row_vals if pd.notna(v)}

        # Because Excel may have empty cells, we check subset
        if required_norm.issubset(row_norm):
            return i
    return None

def find_header_row_in_csv(uploaded_file, required_cols: set, max_scan: int = 40):
    """
    CSV equivalent header scan: read header=None and scan for required columns.
    Returns 0-based header row index, or None.
    """
    df_raw = pd.read_csv(uploaded_file, header=None)
    required_norm = {norm_col(c) for c in required_cols}

    rows_to_scan = min(max_scan, len(df_raw))
    for i in range(rows_to_scan):
        row_vals = df_raw.iloc[i].tolist()
        row_norm = {norm_col(v) for v in row_vals if pd.notna(v)}
        if required_norm.issubset(row_norm):
            return i
    return None

def load_table_auto(uploaded_file, required_cols: set, sheet_name: str | None = None, manual_header_excel_row: int | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Load .xlsx/.xls/.csv and auto-detect header row.
    manual_header_excel_row is 1-based (Excel row number); if provided, overrides auto-detect.
    Returns: (df, meta)
    """
    suffix = Path(uploaded_file.name).suffix.lower()
    meta = {"file": uploaded_file.name, "type": suffix}

    if suffix in [".xlsx", ".xls"]:
        # list sheets
        xls = pd.ExcelFile(uploaded_file)
        sheets = xls.sheet_names

        if sheet_name is None:
            sheet_name = sheets[0]
        meta["sheet"] = sheet_name

        if manual_header_excel_row is not None:
            header_row = max(manual_header_excel_row - 1, 0)  # convert 1-based -> 0-based
            meta["header_row_0based"] = header_row
            meta["header_mode"] = "manual"
        else:
            header_row = find_header_row_in_excel(uploaded_file, sheet_name, required_cols)
            meta["header_row_0based"] = header_row
            meta["header_mode"] = "auto"

        if header_row is None:
            raise ValueError(
                f"Could not auto-detect a header row containing required columns: {sorted(required_cols)}.\n"
                f"Tip: ensure the header row contains these exact labels (case-insensitive), "
                f"or use the manual header row override."
            )

        df = pd.read_excel(uploaded_file, sheet_name=sheet_name, header=header_row)
        df = clean_dataframe(df)
        return df, meta

    elif suffix == ".csv":
        if manual_header_excel_row is not None:
            header_row = max(manual_header_excel_row - 1, 0)
            meta["header_row_0based"] = header_row
            meta["header_mode"] = "manual"
        else:
            header_row = find_header_row_in_csv(uploaded_file, required_cols)
            meta["header_row_0based"] = header_row
            meta["header_mode"] = "auto"

        if header_row is None:
            raise ValueError(
                f"Could not auto-detect a header row containing required columns: {sorted(required_cols)}.\n"
                f"Tip: ensure the header row contains these labels, or use the manual header row override."
            )

        df = pd.read_csv(uploaded_file, header=header_row)
        df = clean_dataframe(df)
        return df, meta

    else:
        raise ValueError("Unsupported file type. Please upload .xlsx, .xls, or .csv")

def validate_required(df: pd.DataFrame, required_cols: set) -> list[str]:
    """Return missing columns (case/space-insensitive)."""
    df_cols_norm = {norm_col(c) for c in df.columns}
    required_norm = {norm_col(c) for c in required_cols}

    missing_norm = required_norm - df_cols_norm
    # map missing_norm back to original expected labels for readability
    missing_pretty = []
    for r in required_cols:
        if norm_col(r) in missing_norm:
            missing_pretty.append(r)
    return missing_pretty

# ----------------------------
# UI
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Strategic Plan")
    strategic_file = st.file_uploader("Upload Strategic Plan (.xlsx / .csv)", type=["xlsx", "xls", "csv"], key="strategic_upload")

with col2:
    st.subheader("Action Plan")
    action_file = st.file_uploader("Upload Action Plan (.xlsx / .csv)", type=["xlsx", "xls", "csv"], key="action_upload")

st.markdown("### ⚙️ Header handling")
adv_col1, adv_col2 = st.columns(2)

with adv_col1:
    use_manual_header = st.checkbox("Manually set header row (if auto-detect fails)", value=False)
with adv_col2:
    manual_header_row = st.number_input(
        "Header row number (Excel row number, 1-based)",
        min_value=1,
        value=4,
        step=1,
        disabled=not use_manual_header
    )

# If Excel, allow selecting sheet (optional)
strategic_sheet = None
action_sheet = None

if strategic_file and Path(strategic_file.name).suffix.lower() in [".xlsx", ".xls"]:
    try:
        sheets = pd.ExcelFile(strategic_file).sheet_names
        strategic_sheet = st.selectbox("Strategic: choose sheet", sheets, index=0)
    except Exception:
        strategic_sheet = None

if action_file and Path(action_file.name).suffix.lower() in [".xlsx", ".xls"]:
    try:
        sheets = pd.ExcelFile(action_file).sheet_names
        action_sheet = st.selectbox("Action: choose sheet", sheets, index=0)
    except Exception:
        action_sheet = None

# ----------------------------
# Load + Validate Strategic
# ----------------------------
strategic_df = None
action_df = None

if strategic_file:
    try:
        strategic_df, meta = load_table_auto(
            strategic_file,
            REQUIRED_STRATEGIC_COLS,
            sheet_name=strategic_sheet,
            manual_header_excel_row=(manual_header_row if use_manual_header else None),
        )

        st.success(f"Loaded Strategic Plan: {strategic_df.shape[0]} rows × {strategic_df.shape[1]} columns")
        st.caption(f"Header mode: **{meta['header_mode']}**, header row (0-based): **{meta['header_row_0based']}**" + (f", sheet: **{meta.get('sheet','')}**" if meta.get("sheet") else ""))

        st.dataframe(strategic_df.head(10), use_container_width=True)

        missing = validate_required(strategic_df, REQUIRED_STRATEGIC_COLS)
        if missing:
            st.error(f"Missing required Strategic columns: {missing}")
        else:
            st.success("✅ Strategic Plan required columns found.")

        # Save into session for other pages
        st.session_state["strategic_df"] = strategic_df
        st.session_state["strategic_name"] = strategic_file.name

        # Optional columns check (info only)
        opt_missing = validate_required(strategic_df, OPTIONAL_STRATEGIC_COLS)
        if opt_missing:
            st.info(f"Optional Strategic columns not found (OK): {opt_missing}")

    except Exception as e:
        st.error(f"Failed to load Strategic Plan: {e}")

# ----------------------------
# Load + Validate Action
# ----------------------------
if action_file:
    try:
        action_df, meta = load_table_auto(
            action_file,
            REQUIRED_ACTION_COLS,
            sheet_name=action_sheet,
            manual_header_excel_row=(manual_header_row if use_manual_header else None),
        )

        st.success(f"Loaded Action Plan: {action_df.shape[0]} rows × {action_df.shape[1]} columns")
        st.caption(f"Header mode: **{meta['header_mode']}**, header row (0-based): **{meta['header_row_0based']}**" + (f", sheet: **{meta.get('sheet','')}**" if meta.get("sheet") else ""))

        st.dataframe(action_df.head(10), use_container_width=True)

        missing = validate_required(action_df, REQUIRED_ACTION_COLS)
        if missing:
            st.error(f"Missing required Action columns: {missing}")
        else:
            st.success("✅ Action Plan required columns found.")

        # Save into session for other pages
        st.session_state["action_df"] = action_df
        st.session_state["action_name"] = action_file.name

        # Optional columns check (info only)
        opt_missing = validate_required(action_df, OPTIONAL_ACTION_COLS)
        if opt_missing:
            st.info(f"Optional Action columns not found (OK): {opt_missing}")

    except Exception as e:
        st.error(f"Failed to load Action Plan: {e}")

st.divider()
st.caption(
    "✅ Tip: You can keep document headings above the table. The app auto-detects the real header row by scanning for required column names."
)

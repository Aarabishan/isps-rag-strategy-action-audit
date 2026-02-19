# app/pages/6_Ontology_KG.py

import os
import sys
import streamlit as st
import pandas as pd

from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, RDFS, XSD

from pyvis.network import Network
import streamlit.components.v1 as components

# --- sys.path fix so imports work in Streamlit multipage ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.title("🧩 Ontology & Knowledge Graph View ")
st.caption(
    f"Using low-confidence threshold from Overall Alignment: **{float(st.session_state.get('weak_threshold', 0.55)):.2f}**"
)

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

def norm_id(x: str) -> str:
    return clean_str(x).upper()

def safe_get(row: pd.Series, col: str) -> str:
    if col not in row or pd.isna(row[col]):
        return ""
    return clean_str(row[col])

def mismatch_badge(retrieved: str, primary: str, secondary: str) -> str:
    """Declared mapping check: does retrieved SO match primary or secondary?"""
    if not primary and not secondary:
        return "—"
    r = norm_id(retrieved)
    p = norm_id(primary)
    s = norm_id(secondary)
    if p and r == p:
        return "MatchesPrimary"
    if s and r == s:
        return "MatchesSecondary"
    return "Mismatch"

# -----------------------------
# Build KG (RDFLib)
# -----------------------------
def build_kg(df_so: pd.DataFrame, df_a: pd.DataFrame, df_res: pd.DataFrame, weak_threshold: float) -> Graph:
    """
    Creates an RDF knowledge graph linking:
    - Action -> retrieved Top-1 Strategic Objective
    - Action -> declared Primary/Secondary SO (if available)
    - Flags mismatch and low-confidence
    - Adds Main_SO / Theme where available
    """
    g = Graph()

    EX = Namespace("http://example.org/isps#")
    g.bind("ex", EX)

    # Classes
    Action = EX.Action
    StrategicObjective = EX.StrategicObjective

    # Predicates
    hasTitle = EX.hasTitle
    hasDescription = EX.hasDescription
    hasTimeline = EX.hasTimeline
    hasDeliverable = EX.hasDeliverable
    hasLinkedKPIs = EX.hasLinkedKPIs

    retrievedTop1 = EX.retrievedTop1SO
    declaredPrimary = EX.declaredPrimarySO
    declaredSecondary = EX.declaredSecondarySO

    hasScore = EX.top1Similarity
    isLowConfidence = EX.isLowConfidence
    isDeclaredMismatch = EX.isDeclaredMismatch

    hasMainSO = EX.hasMainSO
    hasTheme = EX.hasTheme

    # Ensure key columns exist / clean
    df_res2 = df_res.copy()
    df_res2["Action_ID"] = df_res2["Action_ID"].astype(str).map(clean_str)
    df_res2["Match_1_SO_ID"] = df_res2.get("Match_1_SO_ID", "").astype(str).map(clean_str)
    df_res2["Match_1_Score"] = pd.to_numeric(df_res2.get("Match_1_Score", 0.0), errors="coerce").fillna(0.0)

    df_a2 = df_a.copy()
    for c in ["Action_ID", "Title", "Description", "Timeline", "Deliverable", "Linked_KPIs", "Primary_SO", "Secondary_SO"]:
        if c in df_a2.columns:
            df_a2[c] = df_a2[c].astype(str).map(clean_str)

    df_so2 = df_so.copy()
    if "SO_ID" in df_so2.columns:
        df_so2["SO_ID"] = df_so2["SO_ID"].astype(str).map(lambda x: clean_str(x).upper())
    for col in ["Main_SO", "Strategic_Theme"]:
        if col in df_so2.columns:
            df_so2[col] = df_so2[col].replace("", pd.NA).ffill()

    # Build quick maps
    action_map = {row["Action_ID"]: row for _, row in df_a2.iterrows() if "Action_ID" in row}
    so_map = {row["SO_ID"]: row for _, row in df_so2.iterrows() if "SO_ID" in row}

    # Add triples per action
    for _, r in df_res2.iterrows():
        aid = clean_str(r.get("Action_ID", ""))
        if not aid:
            continue

        act_uri = EX[f"Action_{aid}"]
        g.add((act_uri, RDF.type, Action))
        g.add((act_uri, RDFS.label, Literal(aid)))

        # Action details
        arow = action_map.get(aid, None)
        if arow is not None:
            title = arow.get("Title", "")
            desc = arow.get("Description", "")
            tl = arow.get("Timeline", "")
            deliv = arow.get("Deliverable", "")
            kpis = arow.get("Linked_KPIs", "")
            prim = norm_id(arow.get("Primary_SO", ""))
            sec = norm_id(arow.get("Secondary_SO", ""))

            if title: g.add((act_uri, hasTitle, Literal(title)))
            if desc: g.add((act_uri, hasDescription, Literal(desc)))
            if tl: g.add((act_uri, hasTimeline, Literal(tl)))
            if deliv: g.add((act_uri, hasDeliverable, Literal(deliv)))
            if kpis: g.add((act_uri, hasLinkedKPIs, Literal(kpis)))

            if prim:
                so_uri = EX[f"SO_{prim}"]
                g.add((so_uri, RDF.type, StrategicObjective))
                g.add((so_uri, RDFS.label, Literal(prim)))
                g.add((act_uri, declaredPrimary, so_uri))

            if sec:
                so_uri = EX[f"SO_{sec}"]
                g.add((so_uri, RDF.type, StrategicObjective))
                g.add((so_uri, RDFS.label, Literal(sec)))
                g.add((act_uri, declaredSecondary, so_uri))
        else:
            prim = ""
            sec = ""

        # System retrieved Top-1
        top1 = norm_id(r.get("Match_1_SO_ID", ""))
        score = float(r.get("Match_1_Score", 0.0))

        if top1:
            so_uri = EX[f"SO_{top1}"]
            g.add((so_uri, RDF.type, StrategicObjective))
            g.add((so_uri, RDFS.label, Literal(top1)))
            g.add((act_uri, retrievedTop1, so_uri))
            g.add((act_uri, hasScore, Literal(score, datatype=XSD.decimal)))

            # Enrich from strategic plan (Main_SO/Theme)
            so_row = so_map.get(top1, None)
            if so_row is not None:
                ms = clean_str(so_row.get("Main_SO", ""))
                th = clean_str(so_row.get("Strategic_Theme", ""))
                if ms:
                    g.add((so_uri, hasMainSO, Literal(ms)))
                if th:
                    g.add((so_uri, hasTheme, Literal(th)))

        # Low-confidence
        low_conf = score < weak_threshold
        g.add((act_uri, isLowConfidence, Literal(bool(low_conf), datatype=XSD.boolean)))

        # Declared mismatch
        if arow is not None:
            check = mismatch_badge(top1, prim, sec)
            mismatch = (check == "Mismatch")
            g.add((act_uri, isDeclaredMismatch, Literal(bool(mismatch), datatype=XSD.boolean)))

    return g

# -----------------------------
# CLEAN audit visualization (Action <-> SO only)
# -----------------------------
def show_audit_graph_pyvis(g: Graph, max_actions: int = 80):
    """
    Clean audit view:
    - only Action nodes + SO nodes
    - only edges: retrievedTop1SO / declaredPrimarySO / declaredSecondarySO
    - highlight low-confidence and mismatch actions
    """
    EX = Namespace("http://example.org/isps#")

    # Collect actions
    actions = list(g.subjects(RDF.type, EX.Action))

    # Limit for speed
    actions = actions[:max_actions]

    net = Network(height="650px", width="100%", bgcolor="#0E1117", font_color="white", directed=True)

    # Helper to get label
    def get_label(uri: URIRef) -> str:
        lbl = None
        for o in g.objects(uri, RDFS.label):
            lbl = str(o)
            break
        if lbl:
            return lbl
        # fallback
        s = str(uri)
        return s.split("#")[-1] if "#" in s else s.split("/")[-1]

    # Node styles
    def add_action_node(act_uri: URIRef):
        aid = get_label(act_uri)

        # flags
        low_conf = False
        mismatch = False
        for o in g.objects(act_uri, EX.isLowConfidence):
            low_conf = (str(o).lower() == "true")
            break
        for o in g.objects(act_uri, EX.isDeclaredMismatch):
            mismatch = (str(o).lower() == "true")
            break

        # tooltip with details (no literal nodes in the graph)
        title = f"<b>Action {aid}</b><br>"
        so_top1 = None
        score = None
        for so in g.objects(act_uri, EX.retrievedTop1SO):
            so_top1 = get_label(so)
            break
        for sc in g.objects(act_uri, EX.top1Similarity):
            score = str(sc)
            break

        title += f"Top-1 SO: {so_top1 or '—'}<br>"
        title += f"Top-1 similarity: {score or '—'}<br>"
        title += f"Low-confidence: {'Yes' if low_conf else 'No'}<br>"
        title += f"Declared mismatch: {'Yes' if mismatch else 'No'}<br>"

        # Color logic
        # mismatch = highest attention, then low-confidence
        color = "#7AA2F7"         # normal action
        border = "#7AA2F7"
        if low_conf:
            color = "#F7C873"     # orange-ish
            border = "#F7C873"
        if mismatch:
            color = "#F7768E"     # red-ish
            border = "#F7768E"

        net.add_node(
            f"Action_{aid}",
            label=f"Action {aid}",
            title=title,
            color=color,
            borderWidth=3,
            shape="dot",
            size=18,
        )

        return aid

    def add_so_node(so_uri: URIRef):
        sid = get_label(so_uri)
        title = f"<b>SO {sid}</b><br>"

        # Optional: show main_so/theme in tooltip (still not nodes)
        ms = None
        th = None
        for o in g.objects(so_uri, EX.hasMainSO):
            ms = str(o); break
        for o in g.objects(so_uri, EX.hasTheme):
            th = str(o); break
        if ms:
            title += f"Main_SO: {ms}<br>"
        if th:
            title += f"Theme: {th}<br>"

        net.add_node(
            f"SO_{sid}",
            label=f"SO {sid}",
            title=title,
            color="#9ECE6A",     # green-ish
            borderWidth=2,
            shape="dot",
            size=16,
        )
        return sid

    # Add nodes/edges
    for act_uri in actions:
        aid = add_action_node(act_uri)

        # retrieved edge
        for so_uri in g.objects(act_uri, EX.retrievedTop1SO):
            sid = add_so_node(so_uri)
            net.add_edge(
                f"Action_{aid}",
                f"SO_{sid}",
                label="retrievedTop1SO",
                arrows="to",
                width=2,
            )

        # declared primary edge
        for so_uri in g.objects(act_uri, EX.declaredPrimarySO):
            sid = add_so_node(so_uri)
            net.add_edge(
                f"Action_{aid}",
                f"SO_{sid}",
                label="declaredPrimarySO",
                arrows="to",
                dashes=True,
                width=3,
            )

        # declared secondary edge
        for so_uri in g.objects(act_uri, EX.declaredSecondarySO):
            sid = add_so_node(so_uri)
            net.add_edge(
                f"Action_{aid}",
                f"SO_{sid}",
                label="declaredSecondarySO",
                arrows="to",
                dashes=[2, 6],
                width=1,
            )

    # Physics / layout
    net.repulsion(node_distance=220, central_gravity=0.10, spring_length=200)
    html = net.generate_html()
    components.html(html, height=700, scrolling=True)

# -----------------------------
# Controls
# -----------------------------
weak_threshold = float(st.session_state.get("weak_threshold", 0.55))

st.subheader("Graph controls")
max_actions = st.slider("Max actions to draw", min_value=20, max_value=200, value=80, step=10)

# -----------------------------
# Build button (STORE IN SESSION STATE)
# -----------------------------
if st.button("🧠 Build Knowledge Graph", type="primary"):
    g = build_kg(df_so, df_a, df_res, weak_threshold)

    ttl_text = g.serialize(format="turtle")
    ttl_bytes = ttl_text.encode("utf-8")

    st.session_state["kg_ttl"] = ttl_bytes
    st.session_state["kg_triples"] = len(g)

    st.success(f"Graph created. Triples: {len(g)}")

# -----------------------------
# If KG exists in session, show download + preview + queries
# -----------------------------
if "kg_ttl" in st.session_state:
    st.download_button(
        "⬇️ Download graph (TTL)",
        data=st.session_state["kg_ttl"],
        file_name="isps_kg.ttl",
        mime="text/turtle"
    )

    # Re-load graph safely from session TTL
    g_view = Graph()
    g_view.parse(data=st.session_state["kg_ttl"].decode("utf-8"), format="turtle")

    st.subheader("Clean Audit Graph (Action ↔ SO)")
    show_audit_graph_pyvis(g_view, max_actions=max_actions)
    st.caption(
        "Legend: Normal Action=blue, Low-confidence=orange, Declared mismatch=red. "
        "SO nodes are green. Edges: retrieved=solid, primary=dashed, secondary=dotted."
    )

    # -----------------------------
    # SPARQL Queries
    # -----------------------------
    st.divider()
    st.subheader("SPARQL Audit Queries")

    q1 = """
PREFIX ex: <http://example.org/isps#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?action ?top1 ?primary ?secondary
WHERE {
  ?a a ex:Action ;
     rdfs:label ?action ;
     ex:isDeclaredMismatch true .
  OPTIONAL { ?a ex:retrievedTop1SO ?so1 . ?so1 rdfs:label ?top1 . }
  OPTIONAL { ?a ex:declaredPrimarySO ?p . ?p rdfs:label ?primary . }
  OPTIONAL { ?a ex:declaredSecondarySO ?s . ?s rdfs:label ?secondary . }
}
LIMIT 50
"""

    q2 = """
PREFIX ex: <http://example.org/isps#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?action ?top1 ?score
WHERE {
  ?a a ex:Action ;
     rdfs:label ?action ;
     ex:isLowConfidence true ;
     ex:top1Similarity ?score .
  OPTIONAL { ?a ex:retrievedTop1SO ?so1 . ?so1 rdfs:label ?top1 . }
}
ORDER BY ?score
LIMIT 50
"""

    q3 = """
PREFIX ex: <http://example.org/isps#>
SELECT ?mainSO (COUNT(?a) as ?actions)
WHERE {
  ?a a ex:Action ;
     ex:retrievedTop1SO ?so .
  ?so ex:hasMainSO ?mainSO .
}
GROUP BY ?mainSO
ORDER BY DESC(?actions)
LIMIT 20
"""

    def sparql_to_df(g: Graph, query: str) -> pd.DataFrame:
        res = g.query(query)
        cols = [str(v) for v in res.vars]
        rows = []
        for row in res:
            rows.append([str(x) for x in row])
        return pd.DataFrame(rows, columns=cols)

    with st.expander("Query 1: Declared mismatch actions"):
        st.code(q1.strip())
        try:
            st.dataframe(sparql_to_df(g_view, q1), use_container_width=True)
        except Exception as e:
            st.error(f"Query failed: {e}")

    with st.expander("Query 2: Low-confidence actions"):
        st.code(q2.strip())
        try:
            st.dataframe(sparql_to_df(g_view, q2), use_container_width=True)
        except Exception as e:
            st.error(f"Query failed: {e}")

    with st.expander("Query 3: Actions grouped by Main_SO (Top-1)"):
        st.code(q3.strip())
        try:
            st.dataframe(sparql_to_df(g_view, q3), use_container_width=True)
        except Exception as e:
            st.error(f"Query failed: {e}")

else:
    st.info("Click **Build Knowledge Graph** to create the RDF graph and enable preview + download + SPARQL queries.")

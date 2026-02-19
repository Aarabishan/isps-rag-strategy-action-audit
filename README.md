# 📌 ISPS — Intelligent Strategic Plan Synchronization System (Strategy–Action Alignment)

ISPS is a Streamlit-based decision-support application that evaluates how well an organization's **Action Plan**
is synchronized with its **Strategic Objectives (SOs)** using **semantic embeddings + Top-K retrieval (FAISS)**,
a **confidence-aware audit workflow**, and an **RDF/Knowledge Graph layer (RDFLib + SPARQL)**.

This project was developed for the **Information Retrieval coursework (MSc Data Science, Coventry University, UK)**.

---

## Why ISPS?
Organizations often maintain Strategic Objectives and Action Plans as separate documents written by different teams.
This can cause:
- weak visibility of alignment,
- execution drift away from strategy,
- poor governance and KPI traceability.

ISPS provides an **audit-style view** of alignment quality and highlights **low-confidence** and **mismatched** items
for review.

---

## Tech Stack

- Python, Streamlit
- SentenceTransformers (embeddings)
- FAISS (vector search / Top-K retrieval)
- RDFLib (ontology / KG + SPARQL)
- PyVis (graph preview inside Streamlit)
- Ollama + Qwen model for LLM summaries/recommendations (local runtime)

---

## Key Capabilities
### 1) Semantic Alignment Engine (System Mapping)
- Builds text representations for Strategic Objectives and Actions
- Generates embeddings with **SentenceTransformer** (e.g., `all-mpnet-base-v2`)
- Uses **FAISS** to retrieve **Top-K** most similar SOs for each Action
- Produces outputs such as:
  - Top-1 match + similarity score
  - Top-K candidates
  - Low-confidence flags (e.g., threshold = 0.55)

### 2) Synchronization Audit (Declared vs System Mapping)
- Compares system Top-1 match against declared mappings in the Action Plan:
  - `Primary_SO` / `Secondary_SO`
- Labels actions as:
  - Matches Primary
  - Matches Secondary
  - Mismatch
- Generates audit metrics and evidence lists for review

### 3) Recommendations (Controlled LLM – Local Mode)
- Generates short improvement recommendations for selected actions
- Uses **Ollama + qwen2:0.5b** (local inference)
- Includes fallback logic:
  - If retrieval is low-confidence, ground recommendations using declared `Primary_SO`

### 4) Ontology / Knowledge Graph (Auditability)
- Builds an RDF graph linking:
  - Action → retrievedTop1SO
  - Action → declaredPrimarySO / declaredSecondarySO
  - Action → mismatch flag
  - Action → low-confidence flag
  - SO → Main_SO / Theme (if provided)
- Supports governance queries via **SPARQL**
- Exports KG as `.ttl` (Turtle)

---

## App Pages (Streamlit)
- **Upload & Validate**: upload Strategic Plan + Action Plan, schema checks, previews
- **Overall Alignment (System + Audit)**: Top-K retrieval results + mismatch audit metrics
- **Strategy-wise View**: aggregate insights by Main_SO / Theme with drill-down
- **Action Recommendations**: low-confidence filter + controlled recommendations
- **Executive Summary**: management-ready summary with key metrics
- **Ontology / Knowledge Graph**: KG generation, preview, SPARQL audit queries, TTL download

---

## Dataset Notes
This repository uses **synthetic planning documents** created for academic use.
The company context is fictional and contains no real confidential organizational data.

---

## Evaluation Metrics Implemented
From the evaluation dashboard:
- Actions evaluated: **80**
- Declared mappings available: **78**
- Top-1 Accuracy (Primary OR Secondary): **73.1%**
- Top-1 Accuracy (Primary only): **62.8%**
- Low-confidence threshold: **0.55**
- % Low-confidence (Top-1): **2.5%**
- Accuracy (High-confidence): **73.7%**
- Accuracy (Low-confidence): **50.0%**
- Hit@3: **85.9%**
- Precision@1: **73.1%**, Recall@1: **45.5%**
- Precision@3: **35.5%**, Recall@3: **63.5%**

---

## Project Structure 

```text

app/
  Home.py
  pages/
    1_Upload_Validate.py
    2_Overall_Alignment.py
    3_Strategy_Wise.py
    4_Action_Recommendations.py
    5_Executive_Summary.py
    6_Ontology_KG.py
    7_Testing_Evaluation.py
data/
  sample_inputs/
    action_plan.xlsx
    strategic_plan.xlsx
outputs/ (generated_exports)
src/
  _init_
  align_engine
  llm_local
requirements.txt

```
---

Deployment Note 

The current implementation uses Ollama (local runtime) for the LLM module, so it is not directly compatible
with free public hosts like Streamlit Cloud / HuggingFace Spaces.

Public deployment path:

Replace Ollama calls with a hosted LLM endpoint (OpenAI/Azure/self-hosted API)

Keep embeddings + FAISS retrieval unchanged

Store API keys as platform secrets / environment variables
  

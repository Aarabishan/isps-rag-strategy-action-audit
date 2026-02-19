import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

def build_so_text(df_so: pd.DataFrame) -> list[str]:
    """Create a single text field per SO row for embedding."""
    def safe(x):
        return "" if pd.isna(x) else str(x)

    texts = []
    for _, r in df_so.iterrows():
        t = " | ".join([
            f"SO_ID: {safe(r.get('SO_ID'))}",
            f"Title: {safe(r.get('Title'))}",
            f"Objective: {safe(r.get('Objective'))}",
            f"KPIs: {safe(r.get('KPIs'))}",
            f"Rationale: {safe(r.get('Rationale'))}",
            f"Strategic_Theme: {safe(r.get('Strategic_Theme'))}",
            f"Main_SO: {safe(r.get('Main_SO'))}",
        ])
        texts.append(t)
    return texts


def build_action_text(df_a: pd.DataFrame) -> list[str]:
    """Create a single text field per Action row for embedding."""
    def safe(x):
        return "" if pd.isna(x) else str(x)

    texts = []
    for _, r in df_a.iterrows():
        t = " | ".join([
            f"Action_ID: {safe(r.get('Action_ID'))}",
            f"Title: {safe(r.get('Title'))}",
            f"Description: {safe(r.get('Description'))}",
            f"Deliverable: {safe(r.get('Deliverable'))}",
            f"Linked_KPIs: {safe(r.get('Linked_KPIs'))}",
            f"Timeline: {safe(r.get('Timeline'))}",
        ])
        texts.append(t)
    return texts


# ----------------------------
# FAISS-based Top-K Retrieval
# ----------------------------
def faiss_topk(
    model: SentenceTransformer,
    so_texts: list[str],
    action_texts: list[str],
    top_k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """
    FAISS retrieval using cosine similarity (inner product on normalized embeddings).

    Returns:
      scores: (n_actions, top_k) similarity scores (cosine)
      idxs:   (n_actions, top_k) indices of matched SO rows
    """
    # Encode and normalize so cosine = inner product
    so_emb = model.encode(so_texts, normalize_embeddings=True, show_progress_bar=False)
    a_emb = model.encode(action_texts, normalize_embeddings=True, show_progress_bar=False)

    # FAISS expects float32 numpy arrays
    so_emb = np.asarray(so_emb, dtype=np.float32)
    a_emb = np.asarray(a_emb, dtype=np.float32)

    dim = so_emb.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner product index
    index.add(so_emb)                # add SO vectors

    scores, idxs = index.search(a_emb, top_k)  # (n_actions, top_k)

    return scores, idxs


def build_alignment_table(
    df_a: pd.DataFrame,
    df_so: pd.DataFrame,
    scores: np.ndarray,
    idxs: np.ndarray
) -> pd.DataFrame:
    """
    Create a readable result table:
    Action_ID, Action_Title, Match_1_SO_ID, Match_1_Score, ...
    """
    out = pd.DataFrame({
        "Action_ID": df_a["Action_ID"].astype(str).values,
        "Action_Title": df_a["Title"].astype(str).values
    })

    for k in range(scores.shape[1]):
        so_rows = df_so.iloc[idxs[:, k]]
        out[f"Match_{k+1}_SO_ID"] = so_rows["SO_ID"].astype(str).values
        out[f"Match_{k+1}_SO_Title"] = so_rows["Title"].astype(str).values
        out[f"Match_{k+1}_Score"] = scores[:, k].round(4)

    return out

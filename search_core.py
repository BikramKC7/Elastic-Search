# search_core.py
from __future__ import annotations
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import glob, math, re
from datetime import datetime
from typing import List, Optional, Dict, Any

ES_URL = "http://localhost:9200"
INDEX_NAME = "hybrid_search_v2"
MODEL_NAME = "nomic-ai/nomic-embed-text-v2-moe"
EMBED_DIMS = 768

# --- Connections / Model ---
def connect_es() -> Elasticsearch:
    es = Elasticsearch(ES_URL)
    if not es.ping():
        raise RuntimeError(f"Elasticsearch not responding at {ES_URL}")
    return es

model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

def get_embeddings(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    cleaned = [t.replace("\n", " ") if isinstance(t, str) else "" for t in texts]
    vecs = model.encode(cleaned, batch_size=batch_size, convert_to_numpy=False)
    return [v.tolist() for v in vecs]

# --- Index mapping ---
MAPPINGS = {
    "mappings": {
        "properties": {
            "id": {"type": "keyword"},
            "type": {"type": "keyword"},
            "product_name": {"type": "text"},
            "description": {"type": "text"},
            "category": {"type": "keyword"},
            "merchant_name": {"type": "text"},
            "template_name": {"type": "text"},
            "payee_name": {"type": "text"},
            "title": {"type": "text"},
            "content": {"type": "text"},
            "topic": {"type": "text"},
            "answer": {"type": "text"},
            "question_variants": {"type": "text"},
            "tags": {"type": "keyword"},
            "keywords": {"type": "keyword"},
            "price": {"type": "float"},
            "available": {"type": "boolean"},
            "vendor": {"type": "keyword"},
            "updated_at": {"type": "date"},
            "amount": {"type": "float"},
            "currency": {"type": "keyword"},
            "date": {"type": "date"},
            "status": {"type": "keyword"},
            "combined_vector": {
                "type": "dense_vector",
                "dims": EMBED_DIMS,
                "index": True,
                "similarity": "cosine"
            }
        }
    }
}

def create_index(es: Elasticsearch, force_recreate: bool = True) -> None:
    if force_recreate and es.indices.exists(index=INDEX_NAME):
        es.indices.delete(index=INDEX_NAME)
    es.indices.create(index=INDEX_NAME, body=MAPPINGS)

# --- Data loading / cleaning ---
def load_json_files(pattern: str = "*.json") -> pd.DataFrame:
    files = glob.glob(pattern)
    if not files:
        return pd.DataFrame()
    frames = [pd.read_json(f) for f in files]
    return pd.concat(frames, ignore_index=True)

def clean_for_es(val):
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        cleaned = [clean_for_es(v) for v in val if v is not None]
        return [v for v in cleaned if v is not None]
    if isinstance(val, float) and math.isnan(val):
        return None
    if not isinstance(val, (list, tuple)) and getattr(pd, "isna")(val):
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    if hasattr(val, "tolist"):
        return val.tolist()
    return val

def combine_fields(doc: Dict[str, Any]) -> str:
    fields = [
        doc.get("product_name", ""),
        doc.get("description", ""),
        doc.get("merchant_name", ""),
        doc.get("category", ""),
        doc.get("template_name", ""),
        doc.get("payee_name", ""),
        doc.get("title", ""),
        doc.get("content", ""),
        doc.get("topic", ""),
        doc.get("answer", ""),
        " ".join(doc.get("question_variants", [])) if isinstance(doc.get("question_variants"), list) else "",
        " ".join(doc.get("tags", [])) if isinstance(doc.get("tags"), list) else "",
        " ".join(doc.get("keywords", [])) if isinstance(doc.get("keywords"), list) else "",
    ]
    return " ".join([str(f) for f in fields if f])

# --- Indexing helpers ---
def build_actions_from_df(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    docs = []
    for _, row in df.iterrows():
        d = {col: clean_for_es(row[col]) for col in df.columns}
        if "id" not in d or d["id"] is None:
            continue
        docs.append(d)

    texts = [combine_fields(d) for d in docs]
    vectors = get_embeddings(texts, batch_size=64)

    actions = []
    for d, vec in zip(docs, vectors):
        d["combined_vector"] = vec
        actions.append({"_index": INDEX_NAME, "_id": d["id"], "_source": d})
    return actions

def bulk_index(es: Elasticsearch, actions: List[Dict[str, Any]]) -> int:
    if not actions:
        return 0
    helpers.bulk(es, actions)
    return len(actions)

# --- Search helpers ---
def normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower().strip()) if text else ""

def lexical_search(es: Elasticsearch, query: str, top_k: int = 10, type_filter: Optional[str] = None):
    q = {
        "bool": {
            "must": {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "product_name^3", "description^2", "merchant_name", "category",
                        "template_name", "payee_name", "title^2", "content", "topic^2", "answer",
                        "question_variants^5", "tags", "keywords"
                    ]
                }
            }
        }
    }
    if type_filter and type_filter.lower() != "all":
        q["bool"]["filter"] = [{"term": {"type": type_filter}}]

    res = es.search(index=INDEX_NAME, body={"query": q, "size": top_k}, source_excludes=["combined_vector"])
    hits = res["hits"]["hits"]
    max_score = max([h["_score"] for h in hits], default=1.0)
    for h in hits:
        h["_normalized_score"] = h["_score"] / max_score
    return hits

def semantic_search(es: Elasticsearch, query: str, top_k: int = 10, type_filter: Optional[str] = None):
    qvec = get_embeddings([query])[0]
    knn = {"field": "combined_vector", "query_vector": qvec, "k": top_k, "num_candidates": 100}
    if type_filter and type_filter.lower() != "all":
        knn["filter"] = {"term": {"type": type_filter}}

    res = es.search(index=INDEX_NAME, body={"knn": knn}, source_excludes=["combined_vector"])
    hits = res["hits"]["hits"]
    max_score = max([h["_score"] for h in hits], default=1.0)
    for h in hits:
        h["_normalized_score"] = h["_score"] / max_score
    return hits

def reciprocal_rank_fusion(lexical_hits, semantic_hits, k=60):
    scores = {}
    all_ids = set([hit["_id"] for hit in lexical_hits] + [hit["_id"] for hit in semantic_hits])
    for doc_id in all_ids:
        scores[doc_id] = 0
        for hits in [lexical_hits, semantic_hits]:
            for rank, hit in enumerate(hits):
                if hit["_id"] == doc_id:
                    scores[doc_id] += 1 / (k + rank + 1)

    combined = []
    for doc_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        source = next((h["_source"] for h in lexical_hits if h["_id"] == doc_id), None) or \
                 next((h["_source"] for h in semantic_hits if h["_id"] == doc_id), {})
        combined.append({
            "_id": doc_id,
            **source,
            "rrf_score": score
        })
    return combined

def hybrid_search(es: Elasticsearch, query: str, lexical_top_k=5, semantic_top_k=5, type_filter: Optional[str] = None):
    lex = lexical_search(es, query, lexical_top_k, type_filter)
    sem = semantic_search(es, query, semantic_top_k, type_filter)

    # Combine results with RRF
    fused = reciprocal_rank_fusion(lex, sem)

    # --- Exact match detection ---
    exact_matches = []
    query_norm = normalize(query)

    for hit in lex + sem:
        candidate_texts = []

        for f in ["title", "product_name", "question"]:
            if f in hit["_source"] and hit["_source"][f]:
                candidate_texts.append(normalize(str(hit["_source"][f])))

        if "question_variants" in hit["_source"] and isinstance(hit["_source"]["question_variants"], list):
            candidate_texts += [normalize(q) for q in hit["_source"]["question_variants"]]

        if query_norm in candidate_texts:
            exact_matches.append(hit)

    # Deduplicate exact matches by _id
    seen_ids = set()
    exact_matches_normalized = []
    max_rrf = max([h["rrf_score"] for h in fused], default=0.001)
    for h in exact_matches:
        if h["_id"] not in seen_ids:
            exact_matches_normalized.append({
                "_id": h["_id"],
                **h["_source"],
                "rrf_score": max_rrf + 0.001
            })
            seen_ids.add(h["_id"])

    # Remove exact matches from fused
    fused = [h for h in fused if h["_id"] not in seen_ids]

    # Combine exact matches at the top
    fused = exact_matches_normalized + fused

    # --- Final deduplication just in case ---
    final_docs = []
    seen_ids.clear()
    for h in fused:
        if h["_id"] not in seen_ids:
            final_docs.append(h)
            seen_ids.add(h["_id"])

    return final_docs


# --- Display helpers ---
def best_question_variant(source: Dict[str, Any], query: str) -> Optional[str]:
    variants = source.get("question_variants")
    if not isinstance(variants, list) or not variants:
        return None
    q = model.encode(query, convert_to_tensor=True)
    v = model.encode(variants, convert_to_tensor=True)
    sims = util.cos_sim(q, v)[0]
    idx = sims.argmax().item()
    return variants[idx]

def display_title(source: Dict[str, Any], query: str) -> str:
    v = best_question_variant(source, query)
    if v: return v
    return (
        source.get("product_name")
        or source.get("title")
        or source.get("template_name")
        or source.get("merchant_name")
        or source.get("topic")
        or source.get("name")
        or "No Title"
    )

# backend/api/llm/routes.py
from fastapi import APIRouter, HTTPException
from typing import Dict, Optional
from backend.core.config_state import get_config
from sklearn.manifold import MDS
from sklearn.cluster import AgglomerativeClustering
import numpy as np
import hashlib
import time
import aiohttp
import os
import traceback
import logging

from .models import (
    LLMRequest, PatternStore, PatternRecall, HybridResponse
)
from backend.core.sdm.memory import SparseDistributedMemory, generate_sparse_vector
from backend.core.sdm.ternary_memory import TernarySparseDistributedMemory, generate_ternary_vector
from backend.core.storage import init_db, save_pattern, load_all_patterns, clear_all_patterns as db_clear
from sklearn.decomposition import PCA

config = get_config()
logger = logging.getLogger(__name__)

init_db()
_pattern_storage: Dict[str, Dict] = load_all_patterns()
_memory_instances: Dict[str, object] = {}
logger.info("LOADED %d patterns from db", len(_pattern_storage)) 

async def _replay_patterns_into_sdm():
    """Re-write loaded patterns into SDM on startup"""
    for pid, data in _pattern_storage.items():
        binary_vec = np.array(data["vectors"]["binary"], dtype=np.int8)
        ternary_vec = np.array(data["vectors"]["ternary"], dtype=np.int8)
        get_memory("binary").write(binary_vec, strength=5)
        get_memory("ternary").write(ternary_vec, strength=5)
        
# Ollama configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = config.llm_model if hasattr(config, "llm_model") else "qwen2.5:7b"

router = APIRouter()

async def get_embedding(text: str) -> np.ndarray:
    try:
        timeout = aiohttp.ClientTimeout(total=60) 
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={
                    "model": "nomic-embed-text",
                    "prompt": text
                }
            ) as response:
                if response.status != 200:
                    raise HTTPException(status_code=503, detail=f"Embedding service error: {response.status}")
                data = await response.json()
                return np.array(data["embedding"], dtype=np.float32)
    except aiohttp.ClientConnectionError:
        raise HTTPException(status_code=503, detail="Ollama is not running. Start it with: ollama serve")
    except aiohttp.ServerTimeoutError:
        raise HTTPException(status_code=504, detail="Ollama timed out")
    except aiohttp.ClientConnectorError:
        raise HTTPException(status_code=503, detail=f"Cannot connect to Ollama at {OLLAMA_BASE_URL}")

async def text_to_vector(
    text: str,
    mode: str = "ternary",
    sparsity: float = 0.05
) -> np.ndarray:

    embedding = await get_embedding(text)
    embedding = np.array(embedding, dtype=np.float32)

    # normalize
    norm = np.linalg.norm(embedding)

    if norm == 0:
        return np.zeros_like(embedding, dtype=np.int8)

    embedding = embedding / norm
    sparse = np.zeros_like(embedding, dtype=np.int8)
    mean = np.mean(embedding)
    std = np.std(embedding)
    pos_threshold = mean + 0.5 * std
    neg_threshold = mean - 0.5 * std

    if mode == "binary":
        sparse[embedding >= pos_threshold] = 1
    else:  # ternary
        sparse[embedding >= pos_threshold] = 1
        sparse[embedding <= neg_threshold] = -1
    logger.info(
        "VECTOR mode=%s nonzero=%d pos=%d neg=%d",
        mode,
        int(np.count_nonzero(sparse)),
        int(np.sum(sparse == 1)),
        int(np.sum(sparse == -1))
    )
    return sparse


def get_memory(mode: str):
    config = get_config()

    vector_dim = config.embedding.dimension
    params = config.memory_params

    key = f"{mode}_{vector_dim}_{params.num_locations}_{params.access_radius}"

    if key not in _memory_instances:
        if mode == "binary":
            _memory_instances[key] = SparseDistributedMemory(
                vector_dim=vector_dim,
                num_locations=params.num_locations,
                access_radius=params.access_radius 
            )
        else:
            _memory_instances[key] = TernarySparseDistributedMemory(
                vector_dim=vector_dim,
                num_locations=params.num_locations,
                access_radius=params.access_radius  
            )

    return _memory_instances[key]

async def _call_ollama(
    query: str, 
    sdm_context: Optional[Dict],
    model: str = DEFAULT_MODEL
) -> str:
    """Call Ollama API for LLM response"""
    try:
        # Build prompt with SDM context if available
        if sdm_context and sdm_context.get("patterns"):
            context_text = "\n".join([f"- {p['text']}" for p in sdm_context["patterns"]])
            prompt = f"""You have access to these relevant memories:
{context_text}

User query: {query}

Provide a helpful answer using the above context when relevant."""
        else:
            prompt = query
        
        # Call Ollama API
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                }
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("response", "No response from LLM")
                else:
                    return f"Error calling Ollama: {response.status}"
    
    except Exception as e:
        return f"Error connecting to Ollama: {str(e)}"


@router.post("/store", response_model=Dict)
async def store_pattern(request: PatternStore):
    """Store text as an SDM pattern (SDM memory)"""
    try:
        # STEP 1: get embedding once
        raw_embedding = await get_embedding(request.text)
        norm = np.linalg.norm(raw_embedding)
        embedding_norm = (raw_embedding / (norm + 1e-9))

        # STEP 2: compute sparse vectors from embedding
        e = embedding_norm
        mean, std = np.mean(e), np.std(e)
        
        binary_vec = np.zeros_like(e, dtype=np.int8)
        binary_vec[e >= mean + 0.5 * std] = 1

        ternary_vec = np.zeros_like(e, dtype=np.int8)
        ternary_vec[e >= mean + 0.5 * std] = 1
        ternary_vec[e <= mean - 0.5 * std] = -1

        # STEP 3: store in SDM
        results = []
        memory_b = get_memory("binary")
        activated_b = memory_b.write(binary_vec, strength=5)
        results.append(("binary", activated_b))

        memory_t = get_memory("ternary")
        activated_t = memory_t.write(ternary_vec, strength=5)
        results.append(("ternary", activated_t))

        # STEP 4: metadata store
        pattern_id = hashlib.sha256(request.text.encode()).hexdigest()[:16]
        embedding_list = embedding_norm.tolist()

        _pattern_storage[pattern_id] = {
            "text": request.text,
            "vectors": {
                "binary": binary_vec.tolist(),
                "ternary": ternary_vec.tolist()
            },
            "embedding": embedding_list,
            "metadata": request.metadata or {},
            "mode": request.mode,
            "timestamp": time.time()
        }
        save_pattern(
            pattern_id=pattern_id,
            text=request.text,
            mode=request.mode,
            binary_vector=binary_vec.tolist(),
            ternary_vector=ternary_vec.tolist(),
            embedding=embedding_list,
            metadata=request.metadata or {},
            timestamp=time.time()
        )
        return {
            "success": True,
            "pattern_id": pattern_id,
            "activated_locations": sum(r[1] for r in results),
            "message": "Pattern stored in both binary and ternary modes"
        }

    except Exception as e:
        logger.error("LLM STORE FAILED: %s", str(e))
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Store failed: {str(e)}")
    
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity for sparse semantic vectors
    """
    
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    
    if denom == 0:
        return 0.0
    
    return float(np.dot(a, b) / denom)

@router.post("/recall", response_model=Dict)
async def recall_patterns(request: PatternRecall):
    try:
        raw_embedding = await get_embedding(request.query)
        query_embedding = raw_embedding / (np.linalg.norm(raw_embedding) + 1e-9)
        
        query_vector = np.zeros_like(query_embedding, dtype=np.int8)
        mean, std = np.mean(query_embedding), np.std(query_embedding)
        if request.mode == "binary":
            query_vector[query_embedding >= mean + 0.5 * std] = 1
        else:
            query_vector[query_embedding >= mean + 0.5 * std] = 1
            query_vector[query_embedding <= mean - 0.5 * std] = -1

        memory = get_memory(request.mode)
        start_time = time.time()
        recalled_vector, confidence = memory.read(query_vector)
        recall_time = (time.time() - start_time) * 1000

        similar_patterns = []
        for pattern_id, pattern_data in _pattern_storage.items():
            stored_emb = pattern_data.get("embedding")
            if stored_emb:
                query_sim = float(np.dot(np.array(stored_emb, dtype=np.float32), query_embedding))
            else:
                stored_vec = np.array(pattern_data["vectors"][request.mode])
                query_sim = cosine_similarity(stored_vec, query_vector)

            stored_vec = np.array(pattern_data["vectors"][request.mode])
            sdm_sim = cosine_similarity(stored_vec, recalled_vector)
            similarity = (sdm_sim * 0.2) + (query_sim * 0.8)

            if similarity > 0.1:
                similar_patterns.append({
                    "pattern_id": pattern_id,
                    "text": pattern_data["text"],
                    "similarity": similarity,
                    "metadata": pattern_data["metadata"]
                })

        similar_patterns.sort(key=lambda x: x["similarity"], reverse=True)
        similar_patterns = similar_patterns[:request.top_k]

        return {
            "query": request.query,
            "recalled_patterns": similar_patterns,
            "confidence": float(confidence),
            "recall_time_ms": recall_time,
            "mode": request.mode
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
      
@router.post("/hybrid", response_model=HybridResponse)
async def hybrid_query(request: LLMRequest):
    """
    Hybrid System 1 + System 2 processing
    - System 1 (SDM): Fast associative recall
    - System 2 (Ollama LLM): Reasoning and generation
    """
    start_time = time.time()
    system1_result = None
    system2_result = None

    logger.info("Pattern storage has %d patterns", len(_pattern_storage))
    if _pattern_storage:
        first = list(_pattern_storage.values())[0]
        logger.info("First pattern embedding: %s", "YES" if first.get("embedding") else "NO")

    # SYSTEM 1: Fast SDM recall
    if request.use_sdm:
        try:
            raw_embedding = await get_embedding(request.query)
            query_embedding = raw_embedding / (np.linalg.norm(raw_embedding) + 1e-9)
            query_vector = np.zeros_like(query_embedding, dtype=np.int8)
            mean, std = np.mean(query_embedding), np.std(query_embedding)
            query_vector[query_embedding >= mean + 0.5 * std] = 1
            query_vector[query_embedding <= mean - 0.5 * std] = -1

            memory = get_memory(request.mode)
            recalled_vector, confidence = memory.read(query_vector)

            relevant_patterns = []
            for pattern_id, pattern_data in _pattern_storage.items():
                stored_emb = pattern_data.get("embedding")
                if stored_emb:
                    query_sim = float(np.dot(np.array(stored_emb, dtype=np.float32), query_embedding))
                else:
                    stored_vec = np.array(pattern_data["vectors"][request.mode], dtype=np.int8)
                    query_sim = cosine_similarity(stored_vec, query_vector)

                stored_vec = np.array(pattern_data["vectors"][request.mode], dtype=np.int8)
                recalled_vec = recalled_vector.astype(np.int8)
                sdm_sim = cosine_similarity(stored_vec, recalled_vec)
                similarity = (sdm_sim * 0.2) + (query_sim * 0.8)

                relevant_patterns.append({
                    "text": pattern_data["text"],
                    "similarity": similarity
                })
            relevant_patterns.sort(key=lambda x: x["similarity"], reverse=True)

            logger.info("Top pattern similarity: %f", relevant_patterns[0]["similarity"] if relevant_patterns else 0)

            system1_result = {
                "confidence": float(confidence),
                "patterns": relevant_patterns[:3],
                "mode": request.mode
            }
        except Exception as e:
            logger.error("System 1 FAILED: %s", str(e), exc_info=True)
            system1_result = {"error": str(e)}

    # SYSTEM 2: LLM reasoning (only if requested)
    if request.use_llm:
        system2_result = await _call_ollama(request.query, system1_result, model=request.model or DEFAULT_MODEL)
        combined_answer = system2_result
    else:
        if system1_result and system1_result.get("patterns"):
            combined_answer = system1_result["patterns"][0]["text"]
        else:
            combined_answer = "No relevant patterns found in SDM."

    used_sdm = bool(system1_result and system1_result.get("patterns"))
    used_llm = request.use_llm

    processing_time = (time.time() - start_time) * 1000

    return HybridResponse(
        system1_result=system1_result,
        system2_result=system2_result if used_llm else None,
        combined_answer=combined_answer,
        processing_time_ms=processing_time,
        used_sdm=used_sdm,
        used_llm=used_llm
    )

@router.get("/patterns")
async def list_stored_patterns():
    """List all stored patterns"""
    return {
        "total_patterns": len(_pattern_storage),
        "patterns": [
            {
                "pattern_id": pid,
                "text": data["text"],
                "mode": data.get("mode", "unknown"),
                "metadata": data.get("metadata", {})
            }
            for pid, data in _pattern_storage.items()
        ]
    }
@router.delete("/clear")
async def clear_all_patterns():
    """Clear all stored patterns"""
    global _pattern_storage, _memory_instances
    _pattern_storage.clear()
    _memory_instances.clear()
    db_clear()
    _pattern_storage.clear()
    _memory_instances.clear()
    return {"success": True, "message": "All patterns and memory cleared"}


def _similarity_layout(vectors, method="mds", threshold=0.7):
    """Cosine similarity, average-linkage clusters and 2D coordinates for a (n, d) matrix."""
    n = len(vectors)
    norms = np.linalg.norm(vectors, axis=1)
    norms[norms == 0] = 1.0
    unit = vectors / norms[:, None]
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)

    if n >= 2:
        labels = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average",
            distance_threshold=threshold,
        ).fit_predict(dist)
    else:
        labels = np.zeros(n, dtype=int)

    if method == "pca" or n < 3:
        pca = PCA(n_components=min(2, n))
        coords = pca.fit_transform(vectors)
        quality = pca.explained_variance_ratio_.tolist()
    else:
        mds = MDS(n_components=2, dissimilarity="precomputed", random_state=0,
                  n_init=4, normalized_stress="auto")
        coords = mds.fit_transform(dist)
        quality = [float(mds.stress_)]
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((n, 1))])
    return sim, labels, coords, quality


@router.get("/patterns/embeddings")
async def get_pattern_embeddings(method: str = "mds", threshold: float = 0.7):
    """2D layout, cluster ids and pairwise cosine similarity of the stored patterns.

    method: "mds" (distances preserved, default) or "pca".
    threshold: cluster cut on cosine distance (1 - similarity); 0.7 merges groups whose
    average similarity is at least 0.3.
    """
    if len(_pattern_storage) < 2:
        return {"points": [], "message": "Need at least 2 patterns for visualization"}

    pattern_ids = list(_pattern_storage.keys())
    vectors = np.array([_pattern_storage[pid]["vectors"]["ternary"] for pid in pattern_ids],
                       dtype=np.float32)
    sim, labels, coords, quality = _similarity_layout(vectors, method, threshold)

    # relabel clusters by size (largest = 0), singletons share one "none" id (-1)
    counts = np.bincount(labels)
    order = np.argsort(-counts, kind="stable")
    remap = {int(c): (i if counts[c] > 1 else -1) for i, c in enumerate(order)}
    cluster = [remap[int(c)] for c in labels]
    # compact cluster ids to 0..k-1
    ids_used = sorted({c for c in cluster if c >= 0})
    compact = {c: i for i, c in enumerate(ids_used)}
    cluster = [compact.get(c, -1) for c in cluster]

    idx = sorted(range(len(pattern_ids)), key=lambda i: (cluster[i] < 0, cluster[i], i))
    return {
        "method": "pca" if (method == "pca" or len(pattern_ids) < 3) else "mds",
        "points": [
            {
                "pattern_id": pid,
                "text": _pattern_storage[pid]["text"],
                "mode": _pattern_storage[pid].get("mode", "unknown"),
                "x": float(coords[i][0]),
                "y": float(coords[i][1]),
                "cluster": cluster[i],
                "timestamp": _pattern_storage[pid].get("timestamp", 0),
            }
            for i, pid in enumerate(pattern_ids)
        ],
        "explained_variance": quality if (method == "pca" or len(pattern_ids) < 3) else [],
        "stress": quality[0] if not (method == "pca" or len(pattern_ids) < 3) else None,
        "similarity_order": [pattern_ids[i] for i in idx],
        "similarity": [[round(float(sim[i][j]), 3) for j in idx] for i in idx],
        "n_clusters": len(ids_used),
    }

@router.get("/patterns/activations")
async def get_pattern_activations():
    """Return memory activation data per pattern for heatmap visualization"""
    if not _pattern_storage:
        return {"heatmap": [], "message": "No patterns stored"}

    memory = get_memory("ternary")
    results = []

    for pid, data in _pattern_storage.items():
        vec = np.array(data["vectors"]["ternary"], dtype=np.int8)

        # get activated location indices
        activated = []
        for i, addr in enumerate(memory.addresses):
            nonzero_mask = addr != 0
            if not np.any(nonzero_mask):
                continue
            matches = np.sum(vec[nonzero_mask] == addr[nonzero_mask])
            total = np.sum(nonzero_mask)
            dist = total - matches
            if dist <= memory.access_radius:
                activated.append(i)

        results.append({
            "pattern_id": pid,
            "text": data["text"],
            "mode": data.get("mode", "unknown"),
            "activated_count": len(activated),
            "activated_locations": activated,   # was activated[:200]; at most num_locations ints per pattern
            "activation_rate": len(activated) / memory.num_locations
        })

    return {
        "heatmap": results,
        "num_locations": memory.num_locations,
        "vector_dim": memory.vector_dim
    }


@router.get("/models")
async def list_models():
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{OLLAMA_BASE_URL}/api/tags") as resp:
            data = await resp.json()
    return {
        "models": [
            {
                "name": m["name"],
                "size": m.get("size"),
                "modified": m.get("modified_at")
            }
            for m in data.get("models", [])
        ]
    }

@router.get("/debug/distances")
async def debug_distances():
    """Check actual distances between stored vectors and addresses"""
    if not _pattern_storage:
        return {"error": "No patterns stored"}
    
    memory = get_memory("ternary")
    pid = list(_pattern_storage.keys())[0]
    vec = np.array(_pattern_storage[pid]["vectors"]["ternary"], dtype=np.int8)
    
    distances = []
    for addr in memory.addresses[:100]:  # sample first 100
        nonzero_mask = addr != 0
        if not np.any(nonzero_mask):
            continue
        matches = np.sum(vec[nonzero_mask] == addr[nonzero_mask])
        total = np.sum(nonzero_mask)
        distances.append(int(total - matches))
    
    distances.sort()
    return {
        "min": min(distances),
        "max": max(distances),
        "median": int(np.median(distances)),
        "p10": int(np.percentile(distances, 10)),
        "p25": int(np.percentile(distances, 25)),
        "sample": distances[:20]
    }

@router.delete("/patterns/{pattern_id}")
async def delete_pattern(pattern_id: str):
    """Delete a single pattern"""
    if pattern_id not in _pattern_storage:
        raise HTTPException(status_code=404, detail="Pattern not found")
    del _pattern_storage[pattern_id]
    from backend.core.storage import delete_pattern as db_delete
    db_delete(pattern_id)
    return {"success": True, "pattern_id": pattern_id}
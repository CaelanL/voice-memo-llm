"""
Tools module for the Voice Memo Bot orchestrator.

Provides functions to query memos, summaries, and perform semantic search.
"""

import json
from pathlib import Path
from typing import Optional, Union

import numpy as np
from openai import OpenAI

# Paths
MODULE_DIR = Path(__file__).parent
MEMOS_FILE = MODULE_DIR / "memos.json"
SUMMARIES_FILE = MODULE_DIR / "summaries.json"
EMBEDDINGS_FILE = MODULE_DIR / "embeddings.json"

# Lazy-loaded data
_memos = None
_memos_by_id = None
_summaries = None
_embeddings = None
_client = None


def _load_memos():
    global _memos, _memos_by_id
    if _memos is None:
        with open(MEMOS_FILE, 'r') as f:
            _memos = json.load(f)
        _memos_by_id = {m["id"]: m for m in _memos}
    return _memos, _memos_by_id


def _load_summaries():
    global _summaries
    if _summaries is None:
        with open(SUMMARIES_FILE, 'r') as f:
            _summaries = json.load(f)
    return _summaries


def _load_embeddings():
    global _embeddings
    if _embeddings is None:
        with open(EMBEDDINGS_FILE, 'r') as f:
            _embeddings = json.load(f)
    return _embeddings


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


# =============================================================================
# FILTERING
# =============================================================================

def filter_memos(
    speaker: Optional[str] = None,
    month: Optional[str] = None,
    topic: Optional[str] = None,
    emotion: Optional[str] = None,
    min_importance: Optional[int] = None,
    person_mentioned: Optional[str] = None
) -> Union[list, dict]:
    """
    Filter memos by metadata criteria. Returns IDs and token estimate only.
    Use get_memos_by_ids to fetch full content.

    Args:
        speaker: "Austin" or "Caelan"
        month: "2023-09" format
        topic: One of: faith, friendship, ministry, relationships, etc.
        emotion: One of: excited, joyful, stressed, anxious, reflective, etc.
        min_importance: 1-5, returns memos >= this score
        person_mentioned: Name like "Nate", "Brooke", etc.

    Returns:
        Dict with memo_ids, count, and estimated_tokens. Or error dict if no filters.
    """
    # Require at least one filter to avoid returning entire corpus
    if not any([speaker, month, topic, emotion, min_importance, person_mentioned]):
        return {
            "error": "no_filters",
            "message": "Please provide at least one filter (speaker, month, topic, emotion, min_importance, or person_mentioned)"
        }

    memos, _ = _load_memos()

    results = []
    for memo in memos:
        # Speaker filter
        if speaker and memo["speaker"] != speaker:
            continue

        # Month filter
        if month and not memo["date"].startswith(month):
            continue

        # Topic filter
        if topic and topic not in memo["metadata"]["topics"]:
            continue

        # Emotion filter
        if emotion and emotion not in memo["metadata"]["emotions"]:
            continue

        # Importance filter
        if min_importance and memo["metadata"]["importance_score"] < min_importance:
            continue

        # Person mentioned filter
        if person_mentioned:
            people = [p["name"].lower() for p in memo["metadata"]["people_mentioned"]]
            if person_mentioned.lower() not in people:
                continue

        results.append(memo)

    # Return IDs and token estimate, not full memos
    memo_ids = [m["id"] for m in results]
    estimated_tokens = estimate_tokens(results)

    return {
        "memo_ids": memo_ids,
        "count": len(memo_ids),
        "estimated_tokens": estimated_tokens
    }


# =============================================================================
# CONTEXT RETRIEVAL
# =============================================================================

def get_memo_with_context(memo_id: str, window: int = 2) -> list:
    """
    Get a memo with surrounding context (prev/next memos).

    Args:
        memo_id: The memo ID to center on
        window: Number of memos before and after to include

    Returns:
        List of memos in chronological order (up to 2*window + 1 memos)
    """
    _, memos_by_id = _load_memos()

    if memo_id not in memos_by_id:
        return []

    result = []
    center = memos_by_id[memo_id]

    # Walk backwards
    prev_memos = []
    current = center
    for _ in range(window):
        if current["prev_memo"] and current["prev_memo"] in memos_by_id:
            current = memos_by_id[current["prev_memo"]]
            prev_memos.append(current)
        else:
            break

    # Walk forwards
    next_memos = []
    current = center
    for _ in range(window):
        if current["next_memo"] and current["next_memo"] in memos_by_id:
            current = memos_by_id[current["next_memo"]]
            next_memos.append(current)
        else:
            break

    # Combine in chronological order
    result = list(reversed(prev_memos)) + [center] + next_memos
    return result


def get_memos_by_ids(memo_ids: list) -> list:
    """Fetch full memo objects by ID list."""
    _, memos_by_id = _load_memos()
    return [memos_by_id[mid] for mid in memo_ids if mid in memos_by_id]


# =============================================================================
# SUMMARIES
# =============================================================================

def get_summary(
    speaker: str,
    level: str,
    key: Optional[str] = None
) -> Optional[str]:
    """
    Get a pre-computed summary.

    Args:
        speaker: "Austin" or "Caelan"
        level: "overall", "monthly", or "topic"
        key: Required for monthly (e.g., "2023-09") or topic (e.g., "faith")

    Returns:
        Summary text, or None if not found.
    """
    summaries = _load_summaries()

    if level == "overall":
        if speaker in summaries["overall"]:
            return summaries["overall"][speaker]["summary"]

    elif level == "monthly":
        if key and key in summaries["monthly"]:
            if speaker in summaries["monthly"][key]:
                return summaries["monthly"][key][speaker]["summary"]

    elif level == "topic":
        if key and key in summaries["topics"]:
            if speaker in summaries["topics"][key]:
                return summaries["topics"][key][speaker]["summary"]

    return None


def list_available_summaries() -> dict:
    """List all available summary keys."""
    summaries = _load_summaries()
    return {
        "monthly": list(summaries["monthly"].keys()),
        "topics": list(summaries["topics"].keys()),
        "overall": list(summaries["overall"].keys())
    }


# =============================================================================
# SEMANTIC SEARCH
# =============================================================================

def semantic_search(query: str, top_k: int = 10) -> dict:
    """
    Search memos by semantic similarity.

    Args:
        query: Natural language query
        top_k: Number of results to return

    Returns:
        Dict with memo_ids, scores, count, and estimated_tokens.
    """
    embeddings = _load_embeddings()
    client = _get_client()

    # Embed the query
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    query_vec = np.array(response.data[0].embedding)

    # Compare to all stored embeddings
    scores = []
    for memo_id, vec in embeddings.items():
        similarity = np.dot(query_vec, np.array(vec))
        scores.append((memo_id, float(similarity)))

    # Sort by similarity descending
    scores.sort(key=lambda x: -x[1])
    top_results = scores[:top_k]

    # Get memo objects for token estimation
    memo_ids = [r[0] for r in top_results]
    _, memos_by_id = _load_memos()
    memos = [memos_by_id[mid] for mid in memo_ids if mid in memos_by_id]

    return {
        "results": top_results,
        "memo_ids": memo_ids,
        "count": len(memo_ids),
        "estimated_tokens": estimate_tokens(memos)
    }


# =============================================================================
# UTILITY
# =============================================================================

def estimate_tokens(memos: list) -> int:
    """
    Estimate token count for a list of memos.

    Uses rough heuristic: 1 token ≈ 4 characters.
    Adds overhead per memo for formatting (e.g., "[Austin, 2023-09-15]:\n").
    """
    OVERHEAD_PER_MEMO = 50  # ~50 chars for speaker/date formatting per memo
    total_chars = sum(len(m["text"]) for m in memos)
    total_chars += len(memos) * OVERHEAD_PER_MEMO
    return total_chars // 4


def get_memo_stats() -> dict:
    """Get basic stats about the memo collection."""
    memos, _ = _load_memos()

    austin_memos = [m for m in memos if m["speaker"] == "Austin"]
    caelan_memos = [m for m in memos if m["speaker"] == "Caelan"]

    return {
        "total_memos": len(memos),
        "austin_memos": len(austin_memos),
        "caelan_memos": len(caelan_memos),
        "date_range": {
            "start": min(m["date"] for m in memos),
            "end": max(m["date"] for m in memos)
        },
        "total_words": sum(m["word_count"] for m in memos)
    }


# =============================================================================
# VOICE MIMICRY
# =============================================================================

def generate_as_austin(message: str) -> dict:
    """
    Generate text in Austin's voice using the fine-tuned mimicry model.

    This calls a local llama-server running the fine-tuned Mistral 7B model.
    The model learned Austin's speaking style from 310 voice memos.

    Args:
        message: What you'd say to Austin - just talk naturally as if
                 you're sending him a voice memo or asking him something.

    Returns:
        Dict with 'text' (the generated response) and 'note' (usage guidance).
    """
    import requests

    MIMICRY_URL = "http://127.0.0.1:8080/completion"

    try:
        response = requests.post(
            MIMICRY_URL,
            headers={"Content-Type": "application/json"},
            json={"prompt": f"[INST] {message} [/INST]"},
            timeout=120
        )
        response.raise_for_status()

        result = response.json()
        generated_text = result.get("content", "")

        return {
            "text": generated_text,
            "note": "This is Austin's voice/tone - a rough draft. May be rambly or reference things that didn't happen. Edit as needed to fit the user's actual question."
        }

    except requests.exceptions.ConnectionError:
        return {
            "error": "Mimicry model not running. Start llama-server on port 8080.",
            "text": None
        }
    except Exception as e:
        return {
            "error": str(e),
            "text": None
        }

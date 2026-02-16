"""
Tool definitions for OpenAI Responses API function calling.
Maps existing data-model tools to OpenAI's tool format.
"""

import sys
from pathlib import Path

# Add project root to path so we can import data-model
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_model.tools import (
    filter_memos,
    semantic_search,
    get_memos_by_ids,
    get_memo_with_context,
    get_summary,
    list_available_summaries,
    get_memo_stats,
    generate_as_austin,
)

# OpenAI Responses API tool definitions (flat schema)
TOOLS = [
    {
        "type": "function",
        "name": "filter_memos",
        "description": "Filter memos by metadata. Returns memo IDs, count, and estimated token count. Use get_memos_by_ids to fetch full content after checking token estimate.",
        "parameters": {
            "type": "object",
            "properties": {
                "speaker": {
                    "type": "string",
                    "enum": ["Austin", "Caelan"],
                    "description": "Filter by speaker"
                },
                "month": {
                    "type": "string",
                    "description": "Filter by month in YYYY-MM format (e.g., '2023-09')"
                },
                "topic": {
                    "type": "string",
                    "enum": ["faith", "friendship", "ministry", "relationships", "personal-struggles", "logistics", "advice", "family", "career", "school", "celebrations"],
                    "description": "Filter by topic"
                },
                "emotion": {
                    "type": "string",
                    "enum": ["excited", "joyful", "stressed", "anxious", "reflective", "frustrated", "grateful", "sad", "hopeful", "neutral"],
                    "description": "Filter by emotional tone"
                },
                "min_importance": {
                    "type": "integer",
                    "description": "Minimum importance score (1-5)"
                },
                "person_mentioned": {
                    "type": "string",
                    "description": "Name of person mentioned in memo (e.g., 'Nate')"
                }
            },
            "required": []
        }
    },
    {
        "type": "function",
        "name": "semantic_search",
        "description": "Search memos by semantic similarity. Use for fuzzy, emotional, or thematic queries that don't map to metadata filters (e.g., 'times Austin felt lost', 'existential moments'). Returns memo IDs, similarity scores, count, and estimated_tokens.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default 10)"
                }
            },
            "required": ["query"]
        }
    },
    {
        "type": "function",
        "name": "get_memos_by_ids",
        "description": "Fetch full memo content by ID list. Use after semantic_search to get actual memo text.",
        "parameters": {
            "type": "object",
            "properties": {
                "memo_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of memo IDs to fetch"
                }
            },
            "required": ["memo_ids"]
        }
    },
    {
        "type": "function",
        "name": "get_memo_with_context",
        "description": "Get a memo with surrounding memos for conversation context (prev/next threading). Use when you need to understand what they were responding to.",
        "parameters": {
            "type": "object",
            "properties": {
                "memo_id": {
                    "type": "string",
                    "description": "The memo ID to center on"
                },
                "window": {
                    "type": "integer",
                    "description": "Number of memos before and after to include (default 2)"
                }
            },
            "required": ["memo_id"]
        }
    },
    {
        "type": "function",
        "name": "get_summary",
        "description": "Get pre-computed summaries. Use for broad questions that would require too many tokens to answer from raw memos. Available levels: overall (per speaker), monthly (YYYY-MM), topic.",
        "parameters": {
            "type": "object",
            "properties": {
                "speaker": {
                    "type": "string",
                    "enum": ["Austin", "Caelan"],
                    "description": "Speaker to get summary for"
                },
                "level": {
                    "type": "string",
                    "enum": ["overall", "monthly", "topic"],
                    "description": "Summary granularity"
                },
                "key": {
                    "type": "string",
                    "description": "Required for monthly (YYYY-MM format, e.g., '2023-09') or topic (one of: faith, friendship, ministry, relationships, personal-struggles, logistics, advice, family, career, school, celebrations)"
                }
            },
            "required": ["speaker", "level"]
        }
    },
    {
        "type": "function",
        "name": "list_available_summaries",
        "description": "List all available summary keys. Use to discover what months and topics have summaries.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "type": "function",
        "name": "get_memo_stats",
        "description": "Get basic statistics about the memo collection (total count, per-speaker counts, date range, word count).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "type": "function",
        "name": "generate_as_austin",
        "description": """Generate text in Austin's voice using a fine-tuned local model.

USE THIS FOR: "What would Austin say about...", "How would Austin respond to...", capturing Austin's tone/voice/style.

NOT FOR: Factual recall (use semantic_search for that).

CRITICAL - HOW TO PROMPT:
- This is a small fine-tuned model, NOT a high-level LLM
- Prompt it like you're sending Austin a casual voice memo
- Keep it simple and conversational - ONE question or topic
- DO NOT ask for structured outputs, lists, options, or scripts
- DO NOT give complex multi-part instructions

GOOD prompts:
- "How would you apologize to a friend you hurt?"
- "I'm stressed about a job decision, what do you think?"
- "What would you say to encourage someone struggling?"

BAD prompts (will confuse the model):
- "Give me 4 options: 1) quick text, 2) longer message..."
- "Continue and finish with concrete scripts..."
- "Make them word-for-word and include faith but not preachy..."

OUTPUT: A rough draft in Austin's voice. May be rambly or reference things that didn't happen. Use it for inspiration, then YOU (the orchestrator) synthesize/edit it into a polished answer.

COST: Practically free (local). Use liberally.""",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "What you'd say to Austin - just talk naturally, no special formatting needed"
                }
            },
            "required": ["message"]
        }
    }
]

# Map function names to implementations
TOOL_FUNCTIONS = {
    "filter_memos": filter_memos,
    "semantic_search": semantic_search,
    "get_memos_by_ids": get_memos_by_ids,
    "get_memo_with_context": get_memo_with_context,
    "get_summary": get_summary,
    "list_available_summaries": list_available_summaries,
    "get_memo_stats": get_memo_stats,
    "generate_as_austin": generate_as_austin,
}

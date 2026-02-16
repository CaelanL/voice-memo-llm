"""
Quick test script for the orchestrator.
Prints tool calls and results without the full memo/summary text.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.orchestrator import run_orchestrator


def truncate_result(result, max_text=100):
    """Truncate large results for display."""
    if isinstance(result, dict):
        # Handle filter_memos result
        if "memo_ids" in result:
            return {
                "memo_ids": result["memo_ids"][:5] + ["..."] if len(result.get("memo_ids", [])) > 5 else result.get("memo_ids", []),
                "count": result.get("count"),
                "estimated_tokens": result.get("estimated_tokens")
            }
        # Handle error
        if "error" in result:
            return result
        # Generic dict
        return {k: truncate_result(v, max_text) for k, v in result.items()}

    elif isinstance(result, list):
        # List of memos
        if len(result) > 0 and isinstance(result[0], dict) and "text" in result[0]:
            return {
                "type": "memos",
                "count": len(result),
                "ids": [m.get("id") for m in result[:5]] + (["..."] if len(result) > 5 else [])
            }
        # List of tuples (semantic search)
        if len(result) > 0 and isinstance(result[0], tuple):
            return [{"id": r[0], "score": round(r[1], 3)} for r in result[:5]] + (["..."] if len(result) > 5 else [])
        # Other list
        return result[:5] + (["..."] if len(result) > 5 else [])

    elif isinstance(result, str):
        if len(result) > max_text:
            return result[:max_text] + "..."
        return result

    return result


async def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "Who is Austin?"

    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}\n")

    async def on_tool_call(name, args):
        print(f"🔧 TOOL CALL: {name}")
        print(f"   Args: {json.dumps(args, indent=2)}")
        print()

    async def on_tool_result(name, result, memo_count):
        truncated = truncate_result(result)
        print(f"✅ TOOL RESULT: {name}")
        print(f"   {json.dumps(truncated, indent=2, default=str)}")
        print()

    async def on_token(token):
        print(token, end="", flush=True)

    print("Starting orchestrator...\n")

    try:
        result = await run_orchestrator(
            query,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_token=on_token
        )
        print(f"\n\n{'='*60}")
        print("DONE")
        print(f"{'='*60}\n")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())

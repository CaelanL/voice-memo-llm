"""
FastAPI backend with WebSocket for real-time streaming.
"""

import json
import asyncio
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .orchestrator import run_orchestrator

app = FastAPI(title="Voice Memo Bot")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def truncate_result(result: any, max_items: int = 5, max_text: int = 300) -> any:
    """Truncate large results for frontend display."""
    if isinstance(result, dict) and "error" in result:
        return result

    if isinstance(result, list):
        display_items = []
        for item in result[:max_items]:
            if isinstance(item, dict):
                item_copy = dict(item)
                # Truncate text field if present
                if "text" in item_copy and len(item_copy.get("text", "")) > max_text:
                    item_copy["text"] = item_copy["text"][:max_text] + "..."
                # Truncate summary in metadata
                if "metadata" in item_copy and isinstance(item_copy["metadata"], dict):
                    meta = dict(item_copy["metadata"])
                    if "summary" in meta and len(meta.get("summary", "")) > 200:
                        meta["summary"] = meta["summary"][:200] + "..."
                    item_copy["metadata"] = meta
                display_items.append(item_copy)
            elif isinstance(item, tuple):
                # semantic_search returns (id, score) tuples
                display_items.append({"id": item[0], "score": round(item[1], 3)})
            else:
                display_items.append(item)

        if len(result) > max_items:
            return {
                "items": display_items,
                "total": len(result),
                "truncated": True,
                "showing": max_items
            }
        return display_items

    if isinstance(result, str) and len(result) > 500:
        return result[:500] + "..."

    return result


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """
    WebSocket endpoint for real-time chat.

    Client sends: {"type": "message", "content": "user question"}
    Server sends:
      - {"type": "tool_call", "name": "...", "args": {...}}
      - {"type": "tool_result", "name": "...", "result": {...}, "duration_ms": 123, "memo_count": 5}
      - {"type": "token", "content": "..."}
      - {"type": "done", "content": "full response"}
      - {"type": "error", "message": "..."}
    """
    await websocket.accept()

    try:
        while True:
            # Receive user message
            data = await websocket.receive_json()

            if data.get("type") != "message":
                continue

            user_content = data.get("content", "")
            if not user_content.strip():
                continue

            # Track tool call timing
            tool_start_times = {}

            async def on_api_call_start():
                await websocket.send_json({
                    "type": "api_call_start"
                })

            async def on_tool_call(name: str, args: dict):
                tool_start_times[name] = time.time()
                await websocket.send_json({
                    "type": "tool_call",
                    "name": name,
                    "args": args
                })

            async def on_tool_result(name: str, result: any, memo_count: int):
                duration_ms = int((time.time() - tool_start_times.get(name, time.time())) * 1000)
                display_result = truncate_result(result)
                await websocket.send_json({
                    "type": "tool_result",
                    "name": name,
                    "result": display_result,
                    "duration_ms": duration_ms,
                    "memo_count": memo_count
                })

            async def on_token(token: str):
                await websocket.send_json({
                    "type": "token",
                    "content": token
                })

            try:
                final_response = await run_orchestrator(
                    user_content,
                    on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result,
                    on_token=on_token,
                    on_api_call_start=on_api_call_start
                )

                await websocket.send_json({
                    "type": "done",
                    "content": final_response
                })

            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "message": str(e)
                })

    except WebSocketDisconnect:
        pass


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Voice Memo Bot API", "ws_endpoint": "/ws/chat"}

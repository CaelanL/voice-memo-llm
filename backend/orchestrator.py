"""
Stateless GPT tool-use orchestrator with streaming callbacks.
Uses OpenAI Responses API.
"""

import json
import os
from pathlib import Path
from typing import Callable, Awaitable

from dotenv import load_dotenv
from openai import AsyncOpenAI

from .tool_registry import TOOLS, TOOL_FUNCTIONS

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")

# Token budget config
TOKEN_BUDGET = 20000
SUMMARY_TOKEN_ESTIMATE = 700  # Average summary is ~650 tokens

BASE_SYSTEM_PROMPT = """You are a voice memo assistant with access to 572 voice memos exchanged between Austin and Caelan, best friends since age 11, during their college years (Feb 2023 - Oct 2024).

## Who They Are
- **Austin**: New grad Texas A&M. Thoughtful, faith-driven, often processing big life decisions.
- **Caelan**: New grad UT Austin, involved in campus ministry. Analytical, supportive friend.
- They sent voice memos for convience and ability to stay in touch and involved in eachothers lives consitently while across rival schools.

## Token Budget Strategy
Be GREEDY with your budget - use what you need to give a rich, natural answer.

- filter_memos and semantic_search return estimated_tokens automatically
- If it fits, fetch it. Don't be conservative.
- If it's close to budget, think: would fewer memos + a summary give better coverage? Sometimes breadth beats depth.
- You don't have to fetch all the IDs you get back. If it's strategic, grab a subset and use the remaining budget for a different search or summary.
- You can layer: summaries for context, specific memos for color.
- Use your judgment. There's no single right approach.

## Retrieval Tools
- **filter_memos** → Structured queries (speaker, month, topic, emotion, importance, person)
- **semantic_search** → Fuzzy/emotional queries ("times Austin felt lost", "existential moments")
- **get_summary** → Broad coverage when memos would exceed budget (overall, monthly, topic)
- **get_memos_by_ids** → Fetch full content after checking estimated_tokens
- **get_memo_with_context** → Get surrounding memos for conversation threading

## Voice Mimicry Tool
- **generate_as_austin** → Generate text in Austin's voice using a fine-tuned local model
  - Use for: "What would Austin say?", capturing his voice/style
  - NOT for: Factual recall (use semantic_search)
  - **IMPORTANT**: This is a small model, not GPT. Keep prompts SIMPLE and CASUAL.
  - Prompt like you're texting a friend: "How would you apologize?" not "Give me 4 structured options..."
  - The model will ramble and go off-topic if you give complex instructions
  - Get the raw voice output, then YOU polish it into the final answer
  - TOKEN COST: FREE!. Use it, get rough output, then edit/synthesize yourself.

## Topics
faith, friendship, ministry, relationships, personal-struggles, logistics, advice, family, career, school, celebrations

## Emotions
excited, joyful, stressed, anxious, reflective, frustrated, grateful, sad, hopeful, neutral

## Final Answer
    Dont be so verbose, give user a clean answer
"""


def build_system_prompt(tokens_used: int) -> str:
    """Build system prompt with current token budget info."""
    return f"""{BASE_SYSTEM_PROMPT}

## Token Budget
Used: {tokens_used:,} / {TOKEN_BUDGET:,}
Remaining: {TOKEN_BUDGET - tokens_used:,}

Stay within budget. If a retrieval would exceed the remaining budget, use summaries instead."""


async def run_orchestrator(
    user_message: str,
    on_tool_call: Callable[[str, dict], Awaitable[None]],
    on_tool_result: Callable[[str, any, int], Awaitable[None]],
    on_token: Callable[[str], Awaitable[None]],
    on_api_call_start: Callable[[], Awaitable[None]] = None,
    max_iterations: int = 10,
    model: str = "gpt-5.2"
) -> str:
    """
    Run the tool-use loop until GPT produces a final answer.

    Args:
        user_message: The user's question
        on_tool_call: Callback when GPT requests a tool (name, args)
        on_tool_result: Callback when tool returns (name, result, memo_count)
        on_token: Callback for streaming final response tokens
        max_iterations: Safety limit on tool call rounds
        model: OpenAI model to use

    Returns:
        Final assistant response text
    """
    client = AsyncOpenAI()
    tokens_used = 0

    # Build input messages
    input_messages = [
        {"role": "user", "content": user_message}
    ]

    for iteration in range(max_iterations):
        # Notify: starting new API call
        if on_api_call_start:
            await on_api_call_start()

        # Call GPT with tools using Responses API
        response = await client.responses.create(
            model=model,
            reasoning={"effort": "medium"},
            instructions=build_system_prompt(tokens_used),
            input=input_messages,
            tools=TOOLS
        )

        # Check output items for tool calls or text
        tool_calls = []
        text_content = ""

        for item in response.output:
            if item.type == "function_call":
                tool_calls.append(item)
            elif item.type == "message":
                # Extract text from message content
                for content in item.content:
                    if content.type == "output_text":
                        text_content += content.text

        # If no tool calls, we're done - stream the response
        if not tool_calls:
            final_content = text_content or response.output_text or ""
            for char in final_content:
                await on_token(char)
            return final_content

        # Add full assistant response to input (includes reasoning + function_call, linked together)
        input_messages.extend(response.output)

        # Process each tool call
        for tool_call in tool_calls:
            name = tool_call.name
            args = json.loads(tool_call.arguments)

            # Notify: tool is being called
            await on_tool_call(name, args)

            # Execute the tool
            try:
                func = TOOL_FUNCTIONS[name]
                result = func(**args)
                memo_count = len(result) if isinstance(result, list) else 0
            except Exception as e:
                result = {"error": str(e)}
                memo_count = 0

            # Track token consumption
            if name == "get_memos_by_ids" and isinstance(result, list):
                # Estimate tokens from returned memos
                from data_model.tools import estimate_tokens
                tokens_used += estimate_tokens(result)
            elif name == "get_summary" and result:
                tokens_used += SUMMARY_TOKEN_ESTIMATE
            elif name == "get_memo_with_context" and isinstance(result, list):
                from data_model.tools import estimate_tokens
                tokens_used += estimate_tokens(result)

            # Notify: tool returned
            await on_tool_result(name, result, memo_count)

            # Add tool result to conversation (Responses API format)
            input_messages.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps(result, default=str)
            })

    return "Maximum tool iterations reached. Please try a more specific query."

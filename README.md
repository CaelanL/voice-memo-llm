# voice-memo-llm

I had 572 voice memos exchanged with my best friend over 20 months — about half a million words of us talking about life, faith, struggles, career, everything. I wanted to see what AI could actually do with that kind of data. Not just search it, but genuinely *understand* it.

This project was how I learned RAG, tool calling, LLM fine-tuning, and agent orchestration. The goal was simple: build something I could ask anything about our conversations, and get back an answer that felt like it actually knew us.

## The Data

Each voice memo started as a raw transcript — just a wall of text with a speaker name and timestamp. Not very useful on its own.

I built a pipeline that enriches each memo through GPT, extracting structured metadata:

- A 1-2 sentence **summary**
- **Topics** it relates to (faith, career, friendship, personal struggles, etc.)
- **Emotions** detected (hopeful, anxious, grateful, etc.)
- **People mentioned** with context
- An **importance score** (1-5)
- Any **questions asked**

Then I layered summaries on top of that:

- **Level 1:** Per-memo summaries (the metadata above)
- **Level 2:** Monthly summaries and topical summaries, per speaker — synthesized narratives of what someone was going through that month, or how they think about a given topic across all their memos
- **Level 3:** Overall character portraits — a comprehensive description of each person drawn from all their monthly summaries

Every memo also links to the previous and next one in a doubly-linked list, so the system can pull up surrounding conversation context.

The full pipeline is in [`setup/scripts/`](setup/scripts/).

See [`data_model/SCHEMA.md`](data_model/SCHEMA.md) for the exact data format.

## Training an LLM

Going into this project, I assumed fine-tuning was something you'd do for everything — like that's just how you make AI work on your data. Turns out most use cases (or atleast this use case) are better served by RAG and good prompting. But there was one thing fine-tuning could be interesting for: **voice mimicry**. I wanted the bot to be able to respond *as* my friend — not GPT's interpretation of him, but something that actually sounds like him.

I used GPT to generate 1,176 training pairs from his voice memos. The critical constraint: the model's responses had to be **90%+ verbatim** from his actual words. No paraphrasing, no cleaning up his language. The goal was to capture how he actually talks — his phrases, his filler words, his sentence structure. The process of figuring out how to synthesize good training data from raw voice memos was one of the more interesting parts of this project.

I fine-tuned **Mistral 7B** using QLoRA via Unsloth, quantized to GGUF q4_k_m so it runs locally on a MacBook. The model sits behind a `llama-server` and the orchestrator can call it as one of its tools.

It's a small model with limited training data, so the results are what you'd expect — if you ask it something close to what he's talked about before, it sounds genuinely like him. If you ask it something completely random, you get some pretty funny outputs. But that was the point — go through the full process of generating training data, fine-tuning, quantizing, and hosting a model, and see what it can actually do.

### The full training path

1. **Generate training data** — `setup/scripts/generate_training_data.py` sends each memo to GPT, which creates 2-4 instruction/response pairs per memo. The prompts for this are in `setup/scripts/prompts/training_data_prompt.txt`.
2. **Convert format** — `setup/scripts/convert_to_sharegpt.py` converts from OpenAI's chat format to ShareGPT format for compatibility with fine-tuning tools.
3. **Fine-tune** — I used [Unsloth](https://github.com/unslothai/unsloth) on Google Colab (free tier) to QLoRA fine-tune Mistral 7B on the training data.
4. **Quantize** — Exported to GGUF q4_k_m format so it's small enough to run on a MacBook (~4-5GB).
5. **Host locally** — Run with `llama-server` (from [llama.cpp](https://github.com/ggerganov/llama.cpp)), which exposes a local HTTP endpoint the orchestrator calls.

The mimicry tool is optional — the rest of the bot works fine without it. If `llama-server` isn't running, the tool just returns a "model not available" message.

## The Tools

The bot has 8 tools it can use to answer questions:

| Tool | What it does |
|---|---|
| `filter_memos` | Filter by speaker, month, topic, emotion, importance |
| `semantic_search` | Natural language similarity search via embeddings |
| `get_memos_by_ids` | Fetch full memo content by ID |
| `get_memo_with_context` | Get a memo plus surrounding conversation |
| `get_summary` | Pre-computed summaries (overall, monthly, or by topic) |
| `list_available_summaries` | See what summaries are available |
| `get_memo_stats` | High-level stats about the collection |
| `generate_as_austin` | Respond in my friend's voice via the fine-tuned model |

The key design decision was around **token budget**. The orchestrator has a 20K token budget per question. Tools like `filter_memos` and `semantic_search` don't return full memo content — they return IDs and token estimates first. The orchestrator sees how many tokens the results would cost and decides whether to fetch full content or fall back to cheaper pre-computed summaries. It's the difference between "give me everything from September" (maybe 47K tokens of raw memos) and "just give me the monthly summary for September" (700 tokens).

The system prompt also tells the orchestrator to be *greedy* with its budget — use what you need, but be strategic. It can layer approaches: grab a monthly summary for broad context, then fetch a few specific memos for color.

## The Orchestrator

This is what ties it all together. I built an agentic loop that manages state, tracks token usage, and routes between tools — using OpenAI's API and some state (context) management

1. You ask a question
2. The orchestrator sends it to the LLM with the available tool definitions
3. The LLM requests tool calls — the orchestrator executes them, tracks token spend, and feeds results back
4. This loops up to 10 times — calling different tools, building up context, narrowing in
5. Once it has enough information, the final answer streams back token by token

It's not a fixed pipeline. Different questions trigger completely different tool sequences. "What does Austin think about faith?" might go straight to summaries. "What was going on in September 2023?" might filter, check token counts, then fetch a handful of specific memos. "Say something encouraging like Austin would" calls the fine-tuned model.

This definitly helped me understand "agents" a bit better, goign through the process of how one might work. Simpler than I thought: API call with a for loop, and appending conversation + some availible tools 

## The Frontend

Wanted to be able to just visually see the tool call process, and descision making.

A React app with two panels — chat on the left, and a tool trace timeline on the right that shows exactly what the orchestrator is doing in real time (which tools it's calling, what it found, how long each step took). There's also a scramble mode that garbles the displayed text for demos where you don't want the actual conversation content visible.

## Setup

### Prerequisites
- Python 3.10+
- Node.js 18+
- OpenAI API key
- Optional: `llama-server` for the voice mimicry tool

### Running it
```bash
# Backend
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env    # add your API key
python -m uvicorn backend.main:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

### Data
This repo doesn't include conversation data — it's private. See [`data_model/SCHEMA.md`](data_model/SCHEMA.md) for the expected format. To use your own data, place transcripts in `setup/voice_memo_data.json` and run the pipeline scripts in `setup/scripts/`.

## License

MIT

# Data Schema

The app expects three JSON files in `data_model/`. These are excluded from the repo for privacy — here's the shape of each so you can create your own.

## memos.json

An array of voice memo objects, sorted by timestamp. Each memo links to the previous/next in a doubly-linked list.

```json
[
  {
    "id": "msg_0000",
    "speaker": "Alice",
    "timestamp": "2023-02-19T16:46:46",
    "text": "Full transcript of the voice memo...",
    "word_count": 1177,
    "date": "2023-02-19",
    "time_of_day": "afternoon",
    "day_of_week": "Sunday",
    "metadata": {
      "summary": "Alice talks about her week and reflects on...",
      "topics": ["faith", "friendship", "career"],
      "emotions": ["grateful", "hopeful", "reflective"],
      "people_mentioned": [
        { "name": "Bob", "context": "Mentioned as a coworker" }
      ],
      "importance_score": 4,
      "questions_asked": ["How did your interview go?"]
    },
    "prev_memo": null,
    "next_memo": "msg_0001"
  }
]
```

### Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | Sequential ID (`msg_0000`, `msg_0001`, ...) |
| `speaker` | string | Who sent this memo |
| `timestamp` | string | ISO 8601 datetime |
| `text` | string | Full transcript |
| `word_count` | int | Word count of text |
| `date` | string | YYYY-MM-DD |
| `time_of_day` | string | `morning`, `noon`, `afternoon`, `evening`, `midnight` |
| `day_of_week` | string | `Monday` through `Sunday` |
| `metadata.summary` | string | 1-2 sentence AI-generated summary |
| `metadata.topics` | string[] | From: `faith`, `career`, `relationships`, `friendship`, `family`, `personal-struggles`, `celebrations`, `advice`, `logistics`, `school`, `ministry` |
| `metadata.emotions` | string[] | From: `excited`, `joyful`, `stressed`, `anxious`, `reflective`, `frustrated`, `grateful`, `sad`, `hopeful`, `neutral` |
| `metadata.people_mentioned` | object[] | `{name, context}` pairs |
| `metadata.importance_score` | int | 1-5 scale |
| `metadata.questions_asked` | string[] | Questions extracted from the memo |
| `prev_memo` | string/null | ID of previous memo in sequence |
| `next_memo` | string/null | ID of next memo in sequence |

## summaries.json

Pre-computed summaries at three levels of granularity, keyed by speaker.

```json
{
  "monthly": {
    "2023-09": {
      "Alice": { "summary": "Narrative of Alice's September...", "memo_count": 15 },
      "Bob": { "summary": "Narrative of Bob's September...", "memo_count": 12 }
    }
  },
  "topics": {
    "faith": {
      "Alice": { "summary": "Alice's perspective on faith over time...", "memo_count": 80 },
      "Bob": { "summary": "Bob's perspective on faith...", "memo_count": 95 }
    }
  },
  "overall": {
    "Alice": { "summary": "Comprehensive portrait of Alice...", "monthly_count": 15 },
    "Bob": { "summary": "Comprehensive portrait of Bob...", "monthly_count": 17 }
  }
}
```

## embeddings.json

A dictionary mapping memo IDs to embedding vectors (1536 dimensions, from `text-embedding-3-small`). These are generated from each memo's `metadata.summary`.

```json
{
  "msg_0000": [0.00122, -0.00830, 0.01456, ...],
  "msg_0001": [-0.00341, 0.02109, -0.00567, ...]
}
```

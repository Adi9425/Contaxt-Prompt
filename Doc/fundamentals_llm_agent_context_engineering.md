# LLM Agent & Context Engineering Fundamentals
## How Your Agent Actually Works at the Wire Level

> **Read this first.** Every optimization in the roadmap assumes you understand these concepts. This doc explains what happens when you call an LLM, where tokens come from, and why the "obvious" places to save tokens are usually the wrong ones.

---

## Table of Contents

1. [What Is a Token?](#1-what-is-a-token)
2. [Anatomy of One LLM Call](#2-anatomy-of-one-llm-call)
3. [Tool Calling: What Actually Gets Sent](#3-tool-calling-what-actually-gets-sent)
4. [Raw Tokens vs Billed Tokens](#4-raw-tokens-vs-billed-tokens)
5. [The Fixed Overhead Problem](#5-the-fixed-overhead-problem)
6. [How RAG Actually Works](#6-how-rag-actually-works)
7. [Memory & Context Windows](#7-memory--context-windows)
8. [Prompt Caching Mechanics](#8-prompt-caching-mechanics)
9. [Why Intuition About Cost Is Usually Wrong](#9-why-intuition-about-cost-is-usually-wrong)
10. [Glossary](#10-glossary)

---

## 1. What Is a Token?

A **token** is the unit of text that an LLM processes. It is not a word, not a character, but something in between.

### Rough Rules of Thumb

| Text | Approximate Tokens |
|------|-------------------|
| 1 word (English) | ~1.3 tokens |
| 1 sentence | ~10-20 tokens |
| 1 paragraph | ~50-100 tokens |
| This entire document | ~3,000-4,000 tokens |

### How Tokenization Works (Simplified)

The model uses a **tokenizer** (e.g., `cl100k_base` for GPT-4/Claude) that splits text into subword pieces:

```
"Tokenization" → ["Token", "ization"]
"hello world"  → ["hello", " world"]  (note: space is attached)
"12345"        → ["123", "45"]        (numbers split unpredictably)
"JSON"         → ["J", "SON"]         (uncommon words split)
```

**Why this matters:** You cannot count tokens by counting words. A 100-word prompt might be 130 tokens or 200 tokens depending on vocabulary. Always measure with the actual tokenizer.

### JSON Is Expensive

JSON syntax characters (`{`, `}`, `"`, `:`, `,`) are all separate tokens. This is why structured output costs more than free text:

```python
# Free text: ~5 tokens
"capture a note about the meeting"

# Same content in JSON: ~15 tokens
{"action": "capture", "content": "meeting note"}
```

---

## 2. Anatomy of One LLM Call

When your agent calls the LLM, this is what actually travels over the wire:

```
┌─────────────────────────────────────────────────────────────┐
│  REQUEST (what YOU send to the API)                         │
├─────────────────────────────────────────────────────────────┤
│  1. System prompt                                           │
│     → Instructions, persona, rules, examples                │
│     → Usually 200-500 tokens                                │
│                                                             │
│  2. User message(s)                                         │
│     → What the user typed                                   │
│     → Usually 5-50 tokens                                   │
│                                                             │
│  3. Tool definitions (if using structured output)           │
│     → JSON Schema describing expected output                │
│     → Usually 100-300 tokens                                │
│                                                             │
│  4. Tool-use scaffolding (added by provider)                │
│     → Hidden instructions about how to use tools            │
│     → Usually ~100 tokens, you do not write this            │
│                                                             │
│  5. Previous conversation turns (if any)                    │
│     → Earlier messages in the session                       │
│     → Grows unbounded if you do not cap it                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  RESPONSE (what the API sends back)                         │
├─────────────────────────────────────────────────────────────┤
│  1. Output tokens                                           │
│     → The model's generated text/JSON                       │
│     → Usually 20-200 tokens                                 │
│     → You pay for every single one                          │
└─────────────────────────────────────────────────────────────┘
```

### The Critical Insight

For a short user message ("submit timesheet by friday"):

| Component | Tokens | % of Total |
|-----------|--------|------------|
| System prompt | ~250 | 35% |
| Tool schema | ~120 | 17% |
| Tool scaffolding | ~100 | 14% |
| User message | ~5 | 1% |
| Output | ~30 | 4% |
| **Total** | **~505** | **100%** |

**The user's actual message is 1% of the total cost.** The other 99% is fixed overhead you pay on every single call, regardless of what the user said.

This is why optimization intuition is wrong: people try to compress the 1% (user message) when they should be eliminating duplicate payments of the 99% (fixed overhead).

---

## 3. Tool Calling: What Actually Gets Sent

When you use Pydantic + tool-calling (which your agent does), the provider receives something like this:

### Example: Anthropic API Request

```json
{
  "model": "claude-sonnet-4-20250514",
  "max_tokens": 1024,
  "system": "You are a note-taking assistant...",           // ← System prompt
  "messages": [
    {
      "role": "user",
      "content": "Submit timesheet by friday"               // ← User message
    }
  ],
  "tools": [
    {
      "name": "IntentResult",
      "description": "Respond with a IntentResult object",
      "input_schema": {                                     // ← JSON Schema
        "properties": {
          "action": {
            "enum": ["capture", "query", "update", "unknown"],
            "type": "string"
          },
          "confidence": {
            "type": "number"
          }
        },
        "required": ["action", "confidence"],
        "type": "object"
      }
    }
  ],
  "tool_choice": {
    "type": "tool",
    "name": "IntentResult"
  }
}
```

### What the Provider Adds (You Do Not See This)

Anthropic (and OpenAI) injects hidden "scaffolding" text that explains to the model how tool-calling works:

```
You are a helpful assistant with access to tools.
When you need to use a tool, respond with a tool call in this format:
<tool_call>
{"name": "tool_name", "arguments": {...}}
</tool_call>
...
```

This scaffolding is **~100 tokens** and is billed on every tool-calling request. You do not write it, but you pay for it. There is no way to remove it — it is the cost of using tools.

### Why Tool Calling Is Worth the Tax

Without tool calling, the model outputs free text:

```
The user wants to capture a note about submitting a timesheet by Friday.
I think the action is "capture" with high confidence.
```

You would then need to **parse this text** with regex or another LLM call to extract structured data. Tool calling guarantees valid JSON that maps directly to your Pydantic model — no parsing, no hallucinated fields, no malformed JSON.

The "structured-output tax" is the premium you pay for reliability. Phase 1 of the roadmap minimizes this tax without removing the reliability.

---

## 4. Raw Tokens vs Billed Tokens

This distinction is the single most common source of confusion in LLM cost optimization.

### Raw Tokens

**Definition:** The actual number of tokens that pass through the model and get attended over.

- Every token in your prompt is a raw token
- Every token in the response is a raw token
- Cached tokens are STILL raw tokens — they still occupy context window slots
- If you have a 1000-token prompt, the model attends to all 1000 tokens

### Billed Tokens

**Definition:** What you pay for. The provider's billing meter.

| Scenario | Raw Tokens | Billed Tokens | Why? |
|----------|-----------|---------------|------|
| Normal request | 1000 in, 100 out | 1000 in, 100 out | Standard rate |
| Cache read | 1000 in, 100 out | 100 in, 100 out | Cache hit = ~0.1x rate |
| Cache write | 1000 in, 100 out | 1100 in, 100 out | Small write premium |
| Shorter prompt | 800 in, 100 out | 800 in, 100 out | Fewer tokens = less cost |
| Fewer calls | 1000 in, 100 out (1 call) | 1000 in, 100 out | Same per-call, but fewer calls total |

### The Implications

| Technique | Affects Raw? | Affects Billed? | Type |
|-----------|-------------|-----------------|------|
| Shorter prompts | Yes | Yes | Raw reduction |
| Fewer LLM calls | Yes | Yes | Raw reduction |
| Prompt caching | No | Yes | Billing optimization |
| Cheaper model | No | Yes | Cost optimization |
| Schema minimization | Yes | Yes | Raw reduction |
| Call consolidation | Yes | Yes | Raw reduction |

**Phase 1-3, 5, 7** reduce **raw** tokens (and therefore also billed).  
**Phase 4 (caching)** reduces **billed** tokens only (raw stays same).  
**Phase 6 (model right-sizing)** reduces **cost per token** (not token count).

The 90% target in the roadmap is a **billed-token-equivalent** target, reached by stacking both kinds.

---

## 5. The Fixed Overhead Problem

### What Is Fixed Overhead?

Components that are **identical on every call** for a given flow:

1. **System prompt** — "You are a note-taking assistant..." (same text every time)
2. **Tool schema** — The JSON Schema for `IntentResult` (same structure every time)
3. **Tool scaffolding** — Provider's hidden instructions (same every time)

Components that are **variable** (change per call):

1. **User message** — Different every time
2. **Output** — Different every time
3. **Retrieved context** — Different based on query

### The Math

For a capture flow (2 calls: classify + extract):

```
Call 1: classify_intent
  Fixed: 250 (system) + 100 (schema) + 100 (scaffold) = 450 tokens
  Variable: 5 (user) + 30 (output) = 35 tokens
  Total: 485 tokens (93% fixed)

Call 2: capture.extract
  Fixed: 300 (system) + 150 (schema) + 100 (scaffold) = 550 tokens
  Variable: 5 (user) + 70 (output) = 75 tokens
  Total: 625 tokens (88% fixed)

Combined: 1110 tokens (90% fixed overhead)
```

### Why This Reframes the Problem

If you compress the user's 5-word message by 50%, you save **2.5 tokens**.

If you eliminate one entire call (merge classify + extract), you save **one full payment of 550 tokens of fixed overhead**.

**Which lever is bigger?** The second one — by 200x.

This is why the roadmap prioritizes:
1. **Schema minimization** (shrink fixed overhead)
2. **Prompt ablation** (shrink fixed overhead)
3. **Call consolidation** (eliminate entire fixed overhead payments)
4. **Caching** (discount fixed overhead)

And why it explicitly tells you NOT to waste time on user-message compression.

---

## 6. How RAG Actually Works

RAG (Retrieval-Augmented Generation) in your agent means: **retrieve relevant notes, inject them into the prompt, ask the LLM to answer using only those notes.**

### The Flow

```
User asks: "What meetings do I have this week?"

         ↓

┌─────────────────┐
│  Embedding      │  Convert query to vector
│  (text → vec)   │  Same model used when notes were stored
└────────┬────────┘
         ↓

┌─────────────────┐
│  Vector Search  │  Find notes with similar vectors
│  (top-k)        │  Usually k=5-10
└────────┬────────┘
         ↓

┌─────────────────┐
│  Context Builder│  Format retrieved notes into prompt text
│                 │  "Here are relevant notes: [note1], [note2]..."
└────────┬────────┘
         ↓

┌─────────────────┐
│  LLM Call       │  System prompt + user query + retrieved notes
│  (Synthesis)    │  Model answers using only provided context
└─────────────────┘
```

### Where Tokens Are Spent in RAG

| Stage | Token Cost | Optimization |
|-------|-----------|--------------|
| Embedding query | ~0.1% of total | Negligible |
| Vector search | 0 tokens (math) | N/A |
| Retrieved notes injected | 20-40% of prompt | **Phase 3** — cap top-k, similarity floor |
| Synthesis LLM call | Full call overhead | **Phase 4** — cache system prompt |

### The Retrieval Budget

Every note you inject costs tokens. If you retrieve 10 notes and each is 100 tokens, that is 1000 tokens in the prompt — more than the system prompt itself.

**Phase 3 (RAG Context Minimization)** is about finding the minimum context the model needs:
- **Top-k cap:** Never inject more than N notes, even if 50 match
- **Similarity floor:** Discard matches below a relevance threshold
- **Recency bias:** Prefer newer notes for time-sensitive queries

The goal is not "find all matching notes." The goal is "find the smallest set of notes that still lets the model answer correctly."

---

## 7. Memory & Context Windows

### What Is a Context Window?

The maximum number of tokens the model can "see" in a single request:

| Model | Context Window | Max Output |
|-------|---------------|------------|
| Claude 3.5 Sonnet | 200K tokens | 8K tokens |
| GPT-4o | 128K tokens | 16K tokens |
| Claude 3 Haiku | 200K tokens | 4K tokens |

**Important:** The context window includes EVERYTHING — system prompt, user messages, tool schemas, retrieved context, and conversation history. If you exceed it, the provider truncates from the beginning (oldest messages) or throws an error.

### The Memory Hierarchy

Your agent has three types of memory, each with different rules:

```
┌─────────────────────────────────────────────────────────────┐
│  WORKING MEMORY (this call only)                            │
│  → The current user message                                 │
│  → Unbounded (it IS the task)                               │
│  → Never stored, never replayed                             │
├─────────────────────────────────────────────────────────────┤
│  SHORT-TERM / SESSION MEMORY                                │
│  → Last 3-5 conversation turns                              │
│  → Stored as compact summaries, not raw text                │
│  → TTL: a few hours                                         │
│  → Replay cost: multiplied by every subsequent message       │
├─────────────────────────────────────────────────────────────┤
│  LONG-TERM MEMORY (notes DB)                                │
│  → All your notes, stored in Postgres/vector DB             │
│  → Retrieved via RAG (Phase 3 constraints)                  │
│  → Never dumped whole into prompt                           │
│  → Explicit user action to delete/archive                   │
└─────────────────────────────────────────────────────────────┘
```

### Why Session Memory Is Dangerous

If you store raw conversation text and replay it into every classify call:

```
Message 1: "Add note: buy milk"           → stored, replayed in msg 2, 3, 4, 5...
Message 2: "What notes do I have?"        → stored, replayed in msg 3, 4, 5...
Message 3: "Update note 123"              → stored, replayed in msg 4, 5...
Message 4: "Delete note 456"              → stored, replayed in msg 5...
Message 5: "Search for milk"              → current
```

By message 5, your prompt contains 4 previous turns = **growing unbounded**. After 20 messages, you might be paying 500+ tokens just for history.

**Phase 7 (Memory Hierarchy)** fixes this by:
- Storing compact summaries (`action`, `summary`, `entry_id`) instead of raw text
- Hard-capping the number of turns (e.g., max 5)
- Enforcing the cap in the **write path** (when storing), not at render time

---

## 8. Prompt Caching Mechanics

### How It Works (Anthropic Example)

Prompt caching lets you mark a **stable prefix** of your request as reusable:

```python
# BEFORE (no caching): Every call pays full price
Call 1: 500 tokens → billed 500
Call 2: 500 tokens → billed 500
Call 3: 500 tokens → billed 500
Total: 1500 billed tokens

# AFTER (caching): First call writes cache, rest read it
Call 1: 500 tokens → billed 500 + 50 write premium = 550
Call 2: 500 tokens → 450 cached @ 0.1x + 50 new = 95 billed
Call 3: 500 tokens → 450 cached @ 0.1x + 50 new = 95 billed
Total: 740 billed tokens (51% savings after 3 calls)
```

### The Cache Boundary

To use caching, you must split your prompt into:

```
┌─────────────────────────────────────────────────────────────┐
│  CACHEABLE PREFIX (must be IDENTICAL across calls)          │
│  → System prompt                                            │
│  → Tool schemas                                             │
│  → Examples (if static)                                     │
│  → Marked with: cache_control: {"type": "ephemeral"}        │
├─────────────────────────────────────────────────────────────┤
│  NON-CACHEABLE SUFFIX (can vary per call)                   │
│  → User message                                             │
│  → Current date/time                                        │
│  → Retrieved RAG context                                    │
│  → Session history                                          │
└─────────────────────────────────────────────────────────────┘
```

### Why Order Matters

You must do **Phase 1 (schema minimization)** and **Phase 2 (prompt ablation)** BEFORE Phase 4 (caching). If you cache a verbose schema and then minimize it later, you:
1. Bust the cache (the prefix changed)
2. Pay the write premium again
3. Waste the optimization

Cache the **already-optimized** prefix. That is why the roadmap order is deliberate.

### Cache TTL

Anthropic caches expire after **~5 minutes** of inactivity, refreshed on each hit. For a personal bot used in bursts (several messages per sitting), this is perfect. For a bot that gets one message per hour, caching provides minimal benefit.

---

## 9. Why Intuition About Cost Is Usually Wrong

### Wrong Intuition #1: "The user's message is the expensive part"

**Reality:** The user's message is typically 1-5% of total input tokens. The system prompt + schema + scaffolding is 90%+.

**Fix:** Optimize fixed overhead, not user content.

### Wrong Intuition #2: "I should use a cheaper model everywhere"

**Reality:** Cheaper models (Haiku vs Sonnet) cost less per token but may fail on complex tasks, requiring retries or producing wrong answers that cost more to fix.

**Fix:** Use the right model for the right task (Phase 6). Route simple tasks to cheap models, hard tasks to strong models.

### Wrong Intuition #3: "Caching reduces my token count"

**Reality:** Caching reduces your **bill**, not your **raw token count**. The model still processes all tokens. Your Langfuse dashboard will show the same `input_tokens` — only the invoice changes.

**Fix:** Track both metrics. Use caching for billed savings, prompt minimization for raw savings.

### Wrong Intuition #4: "More context always helps the model answer better"

**Reality:** There is a "knee of the curve" where additional context stops improving quality and just adds noise. Models are surprisingly good at answering from 3-5 relevant notes vs. 20 mediocre matches.

**Fix:** Cap retrieved context aggressively (Phase 3). Test with needle-in-haystack evals.

### Wrong Intuition #5: "I will optimize after I finish building"

**Reality:** Retrofitting optimization is 10x harder than building it in from the start. You will have broken assumptions, missing instrumentation, and no baseline to compare against.

**Fix:** Phase 0 (instrumentation) and Phase 8 (evals) are the FIRST things you build, not the last.

---

## 10. Glossary

| Term | Definition |
|------|------------|
| **Token** | The unit of text an LLM processes. Roughly 0.75 words for English. |
| **Raw token** | A token that actually passes through the model and gets attended over. |
| **Billed token** | A token you pay for. Cache reads are billed at a discount. |
| **Context window** | The maximum tokens a model can process in one request (e.g., 200K). |
| **System prompt** | Instructions given to the model before the user message. Fixed per flow. |
| **Tool schema** | JSON Schema describing the expected structured output. |
| **Tool scaffolding** | Hidden instructions injected by the provider about how to use tools. |
| **Fixed overhead** | Components identical on every call (system prompt, schema, scaffolding). |
| **Structured-output tax** | Extra token overhead from JSON Schema metadata vs. free text. |
| **RAG** | Retrieval-Augmented Generation: retrieve relevant docs, inject into prompt. |
| **Embedding** | Converting text to a vector (list of numbers) for semantic search. |
| **Top-k** | The maximum number of retrieved items to inject into the prompt. |
| **Similarity floor** | Minimum relevance score below which retrieved items are discarded. |
| **Cache boundary** | The split between static (cacheable) and dynamic (non-cacheable) prompt content. |
| **Cache TTL** | Time-to-live: how long a cached prefix remains valid before expiring. |
| **Model cascading** | Trying a cheap model first, escalating to a strong model on low confidence. |
| **Discriminated union** | A schema where a `Literal` field determines which other fields are relevant. |
| **Ablation study** | Removing one component at a time to measure its impact on accuracy. |
| **Load-bearing** | A prompt element that, when removed, causes measurable accuracy degradation. |
| **Knee of the curve** | The point where adding more context stops improving answer quality. |

---

*Understanding these fundamentals is prerequisite to every optimization phase. If something in the roadmap does not make sense, return to this doc and find the concept.*

# Module 6 — Working with LLM APIs (OpenAI, Claude, Mistral)

> This is *"Build and integrate Large Language Models (LLMs) like GPT-4, Claude, or Mistral into real-world travel solutions."* Everything in Modules 1-5 (async Python, REST/HTTP, softmax/temperature, transformers) was building toward this module being straightforward instead of magic.

---

## 6.1 A safe way to practice this without spending money or needing a key yet

Real LLM API calls cost money per request and need a real API key. To let you actually *run* every pattern in this module — not just read about it — this module uses a tiny local mock server that mimics the exact response shapes of the OpenAI and Anthropic APIs. Every practical below is genuinely tested against it. Swapping to a real provider later is a one-line change: replace the mock URL with the real one and add your real API key — every parsing pattern below stays identical, because it's built against the same response shapes the real APIs use.

---

## 6.2 Authentication — different per provider, same principle as Module 1

| Provider | Auth header | Notes |
|---|---|---|
| OpenAI | `Authorization: Bearer sk-...` | Standard bearer token, same pattern as Module 1 |
| Anthropic | `x-api-key: sk-ant-...` + `anthropic-version: 2023-06-01` | Custom header name, plus a required API-version header |
| Mistral | `Authorization: Bearer ...` | Bearer token, OpenAI-compatible in most SDKs |

Same rule from Module 1 applies without exception: never hardcode these in source code.
```python
import os
openai_key = os.environ.get("OPENAI_API_KEY")
anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
```

---

## 6.3 Basic request/response — and why the two providers' shapes genuinely differ

This is a real, common trap: OpenAI and Anthropic structure their responses differently, and code that only handles one will silently break on the other.

**Tested practical** (against the mock server):
```python
import requests

# --- OpenAI-style ---
response = requests.post(
    "http://localhost:8901/v1/chat/completions",   # real: https://api.openai.com/v1/chat/completions
    headers={"Authorization": "Bearer sk-fake-key-for-testing"},
    json={
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "What's the cheapest flight to Goa?"}],
    },
)
data = response.json()
reply = data["choices"][0]["message"]["content"]
usage = data["usage"]  # {"prompt_tokens", "completion_tokens", "total_tokens"}

# --- Anthropic-style ---
response = requests.post(
    "http://localhost:8901/v1/messages",   # real: https://api.anthropic.com/v1/messages
    headers={"x-api-key": "fake-key-for-testing", "anthropic-version": "2023-06-01"},
    json={
        "model": "claude-sonnet",
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "What's the cheapest flight to Goa?"}],
    },
)
data = response.json()
reply = data["content"][0]["text"]           # note: a LIST of content blocks, not a single string
usage = data["usage"]                        # {"input_tokens", "output_tokens"} — different key names entirely
```

**Actual output:**
```
=== OpenAI-style request/response ===
Status: 200
Reply: The cheapest flight matching 'What's the cheapest flight to Goa?' is IndiGo at ₹4500.
Tokens used: {'prompt_tokens': 24, 'completion_tokens': 18, 'total_tokens': 42}

=== Anthropic-style request/response ===
Status: 200
Reply: Based on your query 'What's the cheapest flight to Goa?', I'd recommend booking early for the best fare.
Tokens used: {'input_tokens': 22, 'output_tokens': 20}
```

Notice: OpenAI's reply is `data["choices"][0]["message"]["content"]` (a string); Anthropic's is `data["content"][0]["text"]` (indexing into a *list* of content blocks, since Anthropic's format supports multiple content blocks per message, e.g. text + tool use together). The token usage field names don't even match (`prompt_tokens` vs `input_tokens`). Code written against one provider's shape will throw a `KeyError` against the other — this is exactly why the JD lists multiple providers matters practically, not just as a buzzword list.

---

## 6.4 Building a unified wrapper across providers

Rather than scattering provider-specific parsing logic through your app, wrap each provider behind one consistent interface — this is the same idea LangChain (Module 9) implements at a much larger scale, but you can build a lightweight version yourself.

**Tested practical:**
```python
def ask_openai(prompt, model="gpt-4"):
    resp = requests.post(OPENAI_URL, headers=openai_headers, json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
    })
    resp.raise_for_status()
    data = resp.json()
    return {
        "text": data["choices"][0]["message"]["content"],
        "input_tokens": data["usage"]["prompt_tokens"],
        "output_tokens": data["usage"]["completion_tokens"],
        "provider": "openai",
    }

def ask_anthropic(prompt, model="claude-sonnet"):
    resp = requests.post(ANTHROPIC_URL, headers=anthropic_headers, json={
        "model": model, "max_tokens": 200, "messages": [{"role": "user", "content": prompt}],
    })
    resp.raise_for_status()
    data = resp.json()
    return {
        "text": data["content"][0]["text"],
        "input_tokens": data["usage"]["input_tokens"],
        "output_tokens": data["usage"]["output_tokens"],
        "provider": "anthropic",
    }

def ask_llm(prompt, provider="openai"):
    """One function, any provider — the rest of your app never sees the difference."""
    return {"openai": ask_openai, "anthropic": ask_anthropic}[provider](prompt)
```

**Actual output:**
```
[openai] The cheapest flight matching 'cheapest flight to Goa?' is IndiGo at ₹4500.
  tokens: 24 in / 18 out

[anthropic] Based on your query 'cheapest flight to Goa?', I'd recommend booking early for the best fare.
  tokens: 22 in / 20 out
```

**Real-world application:** this is exactly the pattern you'd use to A/B test providers, fall back to a second provider if the first is down, or route cheap/simple queries to a smaller model and complex ones to a larger one — all without touching the rest of your application code.

---

## 6.5 Streaming — why it matters and how to consume it

Waiting for an entire response to generate before showing anything feels slow, even if total time is the same — showing tokens as they arrive (like ChatGPT's typing effect) dramatically improves *perceived* latency. Both providers support this via **Server-Sent Events (SSE)**: a stream of `data: {...}\n\n` chunks over a single long-lived HTTP connection, ending with a sentinel (`data: [DONE]` for OpenAI).

**Tested practical:**
```python
with requests.post(STREAM_URL, stream=True, json={...}) as resp:
    full_text = ""
    for line in resp.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8")
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        delta = chunk["choices"][0]["delta"].get("content", "")
        full_text += delta
        print(delta, end="", flush=True)   # this is the "typing effect"
```

**Actual output** (printed incrementally, chunk by chunk, as it streamed in — not all at once):
```
The cheapest flight is IndiGo at ₹4500.

Full assembled text: 'The cheapest flight is IndiGo at ₹4500.'
```

**Real-world application for your capstone:** your travel assistant's React frontend (Module 12) should render tokens as they stream in from your FastAPI backend, not wait for the full response — this is standard practice for any chat-style GenAI product.

---

## 6.6 Handling rate limits and errors — retry with exponential backoff

Module 1 introduced `429 Too Many Requests`. In practice, LLM APIs return this constantly under real load, and the correct response is **not** to fail immediately — it's to wait and retry, waiting progressively longer each time (exponential backoff) so you don't hammer an already-overloaded endpoint.

**Tested practical**, against an endpoint engineered to fail twice then succeed:
```python
import time

def call_with_retry(url, max_retries=4, base_delay=0.2):
    for attempt in range(max_retries):
        resp = requests.post(url, json={})
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            wait = base_delay * (2 ** attempt)   # 0.2s, 0.4s, 0.8s, 1.6s...
            print(f"  attempt {attempt+1}: got 429, backing off {wait:.1f}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()   # any other error (e.g. 500) fails immediately, doesn't get silently retried
    raise RuntimeError("Max retries exceeded")
```

**Actual output:**
```
Calling a rate-limited endpoint with retry + exponential backoff:
  attempt 1: got 429, backing off 0.2s before retrying
  attempt 2: got 429, backing off 0.4s before retrying

Final result: {'choices': [{'message': {'content': 'Success after retrying.'}}]}
```

The function correctly recovered from two consecutive rate-limit failures without ever raising an error to its caller. **Note the design choice**: only `429` triggers a retry-with-backoff; other errors (`500`, `401`, etc.) fail immediately via `raise_for_status()` — retrying a `401 Unauthorized` forever because your API key is wrong would just waste time and mask the real problem.

---

## 6.7 Function / tool calling — letting the model trigger real code

 The model doesn't execute anything itself — it returns a structured request ("please call this function with these arguments"), and **your code** decides whether and how to actually run it.

**Tested practical:**
```python
def search_flights(origin, destination, date):
    fake_db = {("DEL", "GOI"): 4500}
    return {"origin": origin, "destination": destination, "date": date, "price_inr": fake_db.get((origin, destination))}

AVAILABLE_TOOLS = {"search_flights": search_flights}

response = requests.post(TOOL_CALL_URL, json={...})
message = response.json()["choices"][0]["message"]

if message.get("tool_calls"):
    for call in message["tool_calls"]:
        fn_name = call["function"]["name"]
        fn_args = json.loads(call["function"]["arguments"])  # arguments arrive as a JSON STRING, not a dict
        if fn_name in AVAILABLE_TOOLS:
            result = AVAILABLE_TOOLS[fn_name](**fn_args)
```

**Actual output:**
```
Model wants to call: search_flights({'origin': 'DEL', 'destination': 'GOI', 'date': '2026-08-10'})
Tool result: {'origin': 'DEL', 'destination': 'GOI', 'date': '2026-08-10', 'price_inr': 4500}
```

**Two things worth internalizing:** `arguments` arrives as a JSON *string* that you must parse yourself (a common bug source if forgotten), and checking `fn_name in AVAILABLE_TOOLS` before calling it is a real security boundary — never dynamically execute a function name the model gives you without checking it against an explicit allowlist first.

---

## 6.8 Validating the model's output before trusting it

An LLM can "hallucinate" malformed structured output just as easily as it can hallucinate facts — always validate before acting on it, the same principle as Module 1's Pydantic request validation, just applied to the *model's* output instead of a user's HTTP request.

**Tested practical (dependency-free version, to show the concept clearly):**
```python
class ValidationError(Exception):
    pass

def validate_flight_search_args(args: dict) -> dict:
    required_fields = {"origin": str, "destination": str, "date": str}
    for field, expected_type in required_fields.items():
        if field not in args:
            raise ValidationError(f"Missing required field: '{field}'")
        if not isinstance(args[field], expected_type):
            raise ValidationError(f"Field '{field}' should be {expected_type.__name__}")
    if len(args["origin"]) != 3 or len(args["destination"]) != 3:
        raise ValidationError("Airport codes must be exactly 3 letters")
    return args
```

**Actual output:**
```
Valid input: {'origin': 'DEL', 'destination': 'GOI', 'date': '2026-08-10'}
Caught bad LLM output before it reached the real API: Airport codes must be exactly 3 letters
Caught bad LLM output before it reached the real API: Missing required field: 'date'
```

In a real FastAPI backend (Module 1), you'd express this exact same validation far more concisely with a Pydantic model instead of hand-written checks:
```python
from pydantic import BaseModel, field_validator

class FlightSearchArgs(BaseModel):
    origin: str
    destination: str
    date: str

    @field_validator("origin", "destination")
    @classmethod
    def check_airport_code(cls, v):
        if len(v) != 3:
            raise ValueError("Airport codes must be exactly 3 letters")
        return v

# Usage: FlightSearchArgs(**fn_args) raises a clear ValidationError on bad input automatically
```
Same idea, less code — this is exactly why Module 1 invested time in Pydantic.

---

## 6.9 Cost management — this is a real, ongoing engineering concern

LLM APIs bill by tokens (Module 4/5), separately for input and output, at different rates. At any real scale, unmonitored cost is a genuine production risk — this is a real, ongoing part of the job, not a one-time calculation.

**Tested practical** (illustrative rates — always check the provider's current pricing page, since these change over time):
```python
PRICING_PER_MILLION_TOKENS = {
    "gpt-4":         {"input": 2.50, "output": 10.00},
    "claude-sonnet": {"input": 3.00, "output": 15.00},
}

def estimate_cost_usd(model, input_tokens, output_tokens):
    rates = PRICING_PER_MILLION_TOKENS[model]
    return (input_tokens / 1_000_000) * rates["input"] + (output_tokens / 1_000_000) * rates["output"]

# A travel assistant handling 10,000 questions/day, ~200 input + 150 output tokens each
questions_per_day = 10_000
for model in PRICING_PER_MILLION_TOKENS:
    daily_cost = estimate_cost_usd(model, questions_per_day * 200, questions_per_day * 150)
    print(f"{model}: ${daily_cost:,.2f}/day -> ${daily_cost * 30:,.2f}/month")
```

**Actual output:**
```
gpt-4           | $   20.00/day | $    600.00/month
claude-sonnet   | $   28.50/day | $    855.00/month
```

**Real-world application:** this is exactly the kind of number you'd bring to a design discussion about which model to use for which feature — a smaller/cheaper model for high-volume simple lookups (Module 6's cost table above), reserving the larger, pricier model for genuinely complex reasoning, is a very standard cost-control pattern (sometimes called **model routing**).

---

## 6.10 From mock to real: what actually changes

Once you have a real API key:
1. Replace the mock URL (`http://localhost:8901/...`) with the real endpoint (`https://api.openai.com/v1/chat/completions`, `https://api.anthropic.com/v1/messages`, or Mistral's equivalent).
2. Replace the fake key with `os.environ.get("OPENAI_API_KEY")` (or the relevant provider's env var), loaded from a real key you generate in that provider's developer console.
3. Everything else — parsing, streaming, retry logic, tool calling, validation — is identical to what you just tested, because it's built against the real, documented response shapes.

**Try it yourself:** get a free/trial API key from one provider, swap the URL and key in the unified wrapper from Section 6.4, and confirm you get a real response back. That's the entire gap between "learned the pattern" and "actually integrated an LLM."

---

## 6.11 Self-check

1. Why would code written only against OpenAI's response shape throw an error if pointed at Anthropic's API without modification?
2. What specific problem does exponential backoff solve that immediate, fixed-interval retrying doesn't?
3. Why must `tool_calls[].function.arguments` be parsed with `json.loads()` before use?
4. Why should you validate an LLM's structured output the same way you'd validate a user's API request, rather than trusting it directly?
5. Give one concrete reason a production system might route different requests to a smaller vs. larger model.
6. What's the one-line change needed to point the wrapper you built at a real provider instead of the mock server?

---

### Next
**"next module"** for (Prompt Engineering — zero/few-shot, chain-of-thought, and how to actually evaluate whether a prompt is good).

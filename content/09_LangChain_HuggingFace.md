# Module 9 — LangChain & Hugging Face

> This module builds **working, tested, minimal versions of LangChain's core abstractions from scratch** — proving the concepts are genuinely understood, not just imported — and then maps that understanding directly onto the real libraries' actual vocabulary, so you're not starting from zero when you `pip install langchain` for real. The Hugging Face section does the same for the `pipeline()` abstraction.

---

## 9.1 The honest framing: you already built all of this

Look back at what you've done: Module 6 built a provider-agnostic LLM wrapper. Module 7 built prompt templates. Module 8 built a retriever, hybrid search, and re-ranking. **LangChain is a library that formalizes exactly these patterns** — a standard `Runnable` interface, a `PromptTemplate` class, `Retriever` classes, memory classes, agent loops — so you don't rewrite them from scratch on every project, and so they compose cleanly with dozens of pre-built integrations (vector stores, providers, tools) other people have already written. **This module's job is to map vocabulary you don't know yet onto concepts you already do.**

---

## 9.2 Building "LangChain-lite" — tested, from scratch

### The core idea: everything is a `Runnable`

LangChain's modern interface (LCEL — LangChain Expression Language) represents every step — a prompt template, a model call, an output parser, a retriever — as an object with one method, `.invoke()`, and lets you compose them with the `|` (pipe) operator, similar in spirit to Unix pipes.

**Tested practical** — implementing this exact pattern from scratch:
```python
class Runnable:
    def invoke(self, input_data):
        raise NotImplementedError

    def __or__(self, other):
        """Overloading `|` let's write `step1 | step2 | step3`."""
        return RunnableSequence([self, other])

class RunnableSequence(Runnable):
    def __init__(self, steps):
        self.steps = steps

    def invoke(self, input_data):
        result = input_data
        for step in self.steps:
            result = step.invoke(result)
        return result

    def __or__(self, other):
        return RunnableSequence(self.steps + [other])
```

Then a `PromptTemplate`, a `SimpleRetriever` (wrapping Module 8's search), a `MockLLM` (standing in for Module 6's real provider call), and a `StrOutputParser`, each implementing just `.invoke()`:

```python
retriever = SimpleRetriever(documents, fake_search)
prompt = PromptTemplate("Answer using this context:\n{context}\n\nQuestion: {question}")
llm = MockLLM()
parser = StrOutputParser()

chain = retriever | prompt | llm | parser
result = chain.invoke("How much baggage can I bring?")
```

**Actual output:**
```
Chain result: Your baggage allowance is 20kg check-in and 7kg cabin.

Chain is built from 4 composed steps, run with one .invoke() call.
```

Four independently-testable steps, composed with `|`, run as one pipeline with one `.invoke()` call. **This is not an approximation of what LangChain does — it's the same core mechanism**, with real LangChain's actual `Runnable` classes adding far more built-in integrations, streaming support, async variants, and error handling on top of this identical foundation.

### Memory — tested

```python
class ConversationMemory:
    def __init__(self):
        self.turns = []

    def add(self, role, content):
        self.turns.append({"role": role, "content": content})

    def as_prompt_history(self):
        return "\n".join(f"{t['role']}: {t['content']}" for t in self.turns)
```

**Actual output:**
```
=== Memory ===
user: How much baggage can I bring?
assistant: 20kg check-in, 7kg cabin.
user: And what about pets?
```

This is exactly what LangChain's memory classes do: accumulate conversation turns and format them back into context for the next call, so a follow-up question like "and what about pets?" can be understood as continuing the baggage topic rather than a standalone query.

### A minimal agent loop — tested, reusing Module 6's tool-calling pattern

```python
def run_agent(max_steps=3):
    prior_result = None
    for step in range(max_steps):
        decision = fake_agent_llm(step, prior_result)
        if decision["action"] == "tool_call":
            tool_fn = TOOLS[decision["tool"]]
            prior_result = tool_fn(**decision["args"])
        elif decision["action"] == "final_answer":
            return decision["text"]
    return "Agent did not reach a final answer within max_steps."
```

**Actual output:**
```
Agent step 0: {'action': 'tool_call', 'tool': 'search_flights', 'args': {'origin': 'DEL', 'destination': 'GOI'}}
  -> executed tool, result = 4500

Agent step 1: {'action': 'final_answer', 'text': 'The cheapest DEL to GOI flight is ₹4500.'}

Final answer: The cheapest DEL to GOI flight is ₹4500.
```

This loop — decide, act, observe the result, decide again, until a final answer — is the exact shape of LangChain's (and every other framework's) agent executor. Module 10 goes deeper on this pattern; this module just proves you can build the minimal version yourself.

---

## 9.3 Mapping "LangChain-lite" onto real LangChain syntax

Here's what the exact same chain looks like in real LangChain (accurate to the documented API, though not executed in this offline environment — verify against current docs when you have a real install, since library APIs do evolve):

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever

llm = ChatOpenAI(model="gpt-4")
prompt = ChatPromptTemplate.from_template(
    "Answer using this context:\n{context}\n\nQuestion: {question}"
)
parser = StrOutputParser()

# your_retriever would wrap a real vector store (Module 8: FAISS, Chroma, Pinecone)
chain = your_retriever | prompt | llm | parser
result = chain.invoke("How much baggage can I bring?")
```

Notice the shape is **identical** to what you built and tested above — `retriever | prompt | llm | parser`, one `.invoke()` call. The only difference is real LangChain's pieces are pre-built, tested, and integrate with dozens of real providers/vector stores/tools out of the box. You're not learning a new mental model here, just new class names for a pattern you already built and verified yourself.

**Why this matters for the interview specifically:** if asked "have you used LangChain," you can honestly say you understand its core abstractions well enough to have rebuilt them from scratch — which is a stronger, more credible answer than only knowing import statements.

---

## 9.4 Hugging Face — the ecosystem, and the `pipeline()` abstraction

### What Hugging Face actually is

Three related things travel under this name:
- **The Hub**: a public repository of pretrained models, datasets, and demo apps ("Spaces") — think "GitHub for ML models."
- **`transformers`**: the Python library for loading and running those models (the actual transformer architectures from Module 5, implemented and pretrained).
- **`datasets`**: a library for loading and processing training/eval datasets efficiently, including ones too large to fit in memory at once.

### The `pipeline()` abstraction, at the pattern level — tested

Hugging Face's `pipeline(task_name)` hides preprocessing, model inference, and postprocessing behind one callable. This module implements the identical pattern with a rule-based stand-in (no internet access to download real model weights here), so the *abstraction shape* is genuinely tested:

```python
def pipeline(task):
    """Mimics transformers.pipeline(task) — hides
    preprocess -> model -> postprocess behind one interface."""
    if task == "sentiment-analysis":
        def run(text):
            return postprocess(rule_based_sentiment_model(preprocess(text)))
        return run
    raise ValueError(f"Unknown task: {task}")

classifier = pipeline("sentiment-analysis")
```

**Actual output**, on real airline-review-style text:
```
POSITIVE (0.90)  The flight was smooth and check-in was easy, great experience!
NEGATIVE (0.90)  My flight got delayed and then cancelled, worst experience ever.
NEUTRAL  (0.50)  The flight departed at 10am.
```

The real `transformers.pipeline("sentiment-analysis")` follows this **exact same shape** — you'd call it identically:
```python
from transformers import pipeline
classifier = pipeline("sentiment-analysis")
classifier("My flight got delayed and then cancelled, worst experience ever.")
# [{'label': 'NEGATIVE', 'score': 0.9987}]
```
— just with a real, downloaded, fine-tuned transformer model doing the classification instead of keyword rules. **The interface design — hide the model behind a task name — is the actual thing worth understanding**, since it's what makes trying a new task or swapping models an one-line change.

### Tokenizers: this is Module 4's BPE, at real scale

When you call `AutoTokenizer.from_pretrained("gpt2")`, you're loading a vocabulary built **exactly the way Module 4's from-scratch BPE implementation built one** — just trained on a massive real corpus instead of five toy words, producing tens of thousands of learned subword merges instead of eight. Nothing conceptually new here — this is a direct, literal callback, not an analogy.

### `AutoModel` / `AutoTokenizer` — more control than `pipeline()`

For cases needing more than a pipeline's simple input-in-output-out shape (e.g., using a model's embeddings directly, as Module 8's "swap TF-IDF for a real neural embedding" upgrade would require):
```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

inputs = tokenizer("cheapest flight to Goa", return_tensors="pt")
outputs = model(**inputs)
embedding = outputs.last_hidden_state.mean(dim=1)  # a real dense embedding vector
```
This is the literal "swap the embedding function" moment Module 8 promised — replace `vectorizer.transform([query])` with this, and the rest of Module 8's retrieval code (search, ranking, hybrid fusion, evaluation) is unchanged.

---

## 9.5 When to reach for the library vs. build it yourself

Honest engineering judgment, not dogma:

**Use LangChain/Hugging Face when:**
- You need integrations with many providers/vector stores/tools and don't want to write and maintain adapters for each.
- The task is a well-covered standard pattern (RAG, agents, common NLP tasks) where the library's tested edge-case handling saves real time
- You're prototyping quickly and want to iterate on the *application logic*, not infrastructure

**Consider building it yourself (or using a thinner layer) when:**
- Your use case is simple enough that the library's abstraction overhead makes debugging *harder*, not easier (a real, common complaint about heavier frameworks)
- You need tight control over exact prompt construction or retrieval logic for correctness/cost reasons
- You're in an interview and asked to explain what's actually happening — which is exactly why this module had you build it from scratch first.

---

## 9.6 Self-check

1. What does LCEL's `|` operator actually do, mechanically? (You implemented it — explain it without looking back.)
2. Why is being able to say "I've rebuilt LangChain's core abstractions from scratch" a stronger interview answer than only knowing its import statements?
3. What specifically does `transformers.pipeline()` hide from the caller, and why is that useful?
4. In what sense is a Hugging Face tokenizer's vocabulary "the same thing" as Module 4's from-scratch BPE output?
5. Give one concrete scenario where building your own thin wrapper (like Module 6's `ask_llm()`) would be preferable to pulling in the full LangChain library.

---

### Next
Module 10 (Agentic AI — tool calling formalized further, multi-step reasoning loops, and the real risks of giving a model autonomy).

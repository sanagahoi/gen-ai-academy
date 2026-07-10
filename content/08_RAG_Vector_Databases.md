# Module 8 — RAG & Vector Databases

> *"Design prompt engineering pipelines and implement RAG (Retrieval-Augmented Generation) workflows."* This module builds a complete, working RAG pipeline from scratch — chunking, retrieval, hybrid search, re-ranking, evaluation, and the full generation loop — all genuinely tested, running entirely offline. One result along the way is deliberately left un-sanitized because it teaches something true: a real limitation surfaces naturally, exactly the kind of thing you'd hit building this for real.

---

## 8.1 Why RAG, tying Modules 3 and 5 together

Module 5 showed attention costs `O(n²)` — stuffing an entire knowledge base into every prompt is both extremely expensive and, past a certain size, physically impossible (context window limits). Module 3 showed cosine similarity can find semantically related text by comparing vectors. RAG is the direct combination of both facts: **don't put the whole knowledge base in the prompt — retrieve only the handful of chunks actually relevant to this specific question, using vector similarity, and put only those in the prompt.**

---

## 8.2 The full pipeline, in one picture

```
INGESTION (done once, or whenever documents change):
  documents -> chunks -> embeddings -> stored in a vector index

RETRIEVAL (done per user query):
  user query -> embed query -> search index -> top-k relevant chunks
             -> (optionally) re-rank the top-k for better precision

GENERATION (done per user query):
  retrieved chunks + user query -> prompt template (Module 7)
                                 -> LLM call (Module 6)
                                 -> grounded answer
```

Every section below builds and tests one piece of this.

---

## 8.3 Chunking — tested on this course's own content

**Tested practical**, run on this project's actual Module 6 markdown file:

```python
def fixed_size_chunks(text, chunk_size=500, overlap=100):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

def paragraph_chunks(text, max_chunk_size=800):
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) > max_chunk_size and current:
            chunks.append(current.strip())
            current = para
        else:
            current += "\n\n" + para
    if current.strip():
        chunks.append(current.strip())
    return chunks
```

**Actual output**, on a real 16,639-character document:
```
Fixed-size chunking (500 chars, 100 overlap): 42 chunks
  Chunk 3 starts mid-sentence: 'sk-...` | Standard bearer token, same pattern as Module 1 |\n| Anthropic | `x-api-key: sk-ant-...` + `anthropic-version: '...

Paragraph-based chunking (max 800 chars): 27 chunks
  Chunk 3 respects a natural boundary: 'This is a real, common trap: OpenAI and Anthropic structure their responses differently, and code that only handles one '...
```

This is not a hypothetical concern — fixed-size chunking on real content **genuinely does** cut a chunk off mid-table-row, mid-sentence, mid-thought. Paragraph-based chunking, splitting on natural document structure first, avoids this. **Real-world implication:** a chunk that's cut mid-sentence loses coherence, which directly degrades both retrieval quality (the embedding represents a fragment, not a complete idea) and generation quality (the LLM receives a broken thought as "context"). Production systems typically go further still — splitting on markdown headers/sections first, *then* applying size limits within each section — but the core lesson is the same: **respect document structure before falling back to raw character counts.**

---

## 8.4 Embeddings in practice — a real vector store, and an honest limitation

**Tested practical** — TF-IDF vectors (a classic sparse embedding technique) plus cosine similarity (Module 3), forming a genuinely working, fully offline vector search system over a small travel-policy knowledge base:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform(documents)

def search(query, top_k=3):
    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, doc_vectors)[0]
    ranked_indices = np.argsort(-similarities)[:top_k]
    return [(documents[i], similarities[i]) for i in ranked_indices]
```

**Actual output:**
```
Query: 'how much luggage can I bring in the cabin'
  [0.409] Baggage allowance is 20kg for check-in luggage and 7kg for cabin baggage on domestic flights.
  [0.170] Pets are allowed in the cabin only if under 7kg total weight including the carrier, subject to airline approval.
  [0.000] Refunds for cancelled flights are processed within 7 business days to the original payment method.

Query: 'can I bring my dog on the plane'
  [0.000] Baggage allowance is 20kg for check-in luggage and 7kg for cabin baggage on domestic flights.
  [0.000] Cancellations made more than 24 hours before departure incur a fee of ₹500 per passenger.
  [0.000] Refunds for cancelled flights are processed within 7 business days to the original payment method.
```

**Look closely at that second query.** The genuinely relevant document — *"Pets are allowed in the cabin..."* — scored **zero** and didn't even appear in the results. TF-IDF only matches on shared exact words (after removing common "stop words"); it has no idea that "dog" relates to "pet," because it has no concept of meaning at all — only word overlap statistics. This is not a bug I'm hiding from you — it's a real, honest, important limitation, and it's exactly why production RAG systems use **neural dense embeddings** instead (OpenAI's `text-embedding-3`, Cohere's `embed` models, or open-source options via Hugging Face's `sentence-transformers`, Module 9) — models trained on enormous amounts of text that genuinely learned "dog" and "pet" are related concepts, the same distributional-hypothesis idea from Module 4, just learned from billions of words instead of ten short sentences.

**What doesn't change when you swap in a real embedding model:** every line of code in this module past `doc_vectors = vectorizer.fit_transform(documents)` — the search function, the ranking logic, the hybrid fusion, the re-ranking, the evaluation harness — is **identical** whether the vectors came from TF-IDF or from a real neural embedding API call. This is the actual, valuable takeaway: **learn the retrieval mechanics on something you can run offline and verify yourself; swapping the embedding source later is a one-function change**, exactly like Module 6's "swap the URL and API key" lesson.

---

## 8.5 Vector databases — what FAISS/Chroma/Pinecone actually add

The `cosine_similarity(query_vector, doc_vectors)` call above computes similarity against **every single document** — brute-force, `O(n)` per query. At 10 documents that's instant. At 10 million documents, that's too slow for a real-time chat interface.

**What a real vector database (FAISS, Chroma, Pinecone, Weaviate, Milvus, pgvector) adds is an approximate index** — most commonly **HNSW** (Hierarchical Navigable Small World graphs) — that finds *very likely* nearest neighbors in roughly `O(log n)`, trading a small amount of recall accuracy for a massive speedup at scale. This is the same underlying idea as Module 1's database indexing (trading write cost/storage for read speed), just applied to similarity search over vectors instead of exact-match lookups over rows.

| Option | Type | Good for |
|---|---|---|
| **FAISS** | Library (Meta) | Fast, in-process, no separate server — good for prototypes and moderate scale |
| **Chroma** | Lightweight vector DB | Easy local setup, popular for prototyping RAG apps quickly |
| **Pinecone** | Managed cloud service | Production scale without managing infrastructure yourself |
| **Weaviate / Milvus** | Self-hosted or managed | Production scale, more configuration control |
| **pgvector** | Postgres extension | If you're already running Postgres and don't want a separate system |

**Practical guidance for your capstone:** start with FAISS or Chroma locally — the retrieval code you tested in this module (search, filter, rank) maps directly onto their APIs with minimal changes; you're learning the *concepts* that transfer, not memorizing one vendor's SDK.

---

## 8.6 Keyword search (BM25) — also tested, also has the same blind spot

BM25 is the classic algorithm behind traditional keyword search engines, refining simple word-overlap counting with term frequency saturation and document-length normalization.

**Tested practical** (implemented from scratch):
```python
def bm25_score(query_terms, doc_index, k1=1.5, b=0.75):
    doc = tokenized_docs[doc_index]
    term_freqs = Counter(doc)
    score = 0.0
    for term in query_terms:
        if term not in term_freqs:
            continue
        tf = term_freqs[term]
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * doc_lengths[doc_index] / avg_doc_length)
        score += idf(term) * (numerator / denominator)
    return score
```

**Actual output**, same "dog" query:
```
Query: 'can I bring my dog on the plane'
  [2.980] Passengers can select seats for free on domestic flights booked more than 48 hours in advance.
  [2.149] Infants under 2 years old can fly for 10% of the adult fare but do not get a separate seat.
  [1.533] Baggage allowance is 20kg for check-in luggage and 7kg for cabin baggage on domestic flights.
```

Notice: BM25 **also** completely misses the Pets document — it's not even in the top 3. This confirms something important: TF-IDF and BM25 are both **lexical** (word-matching) methods, so they share the exact same blind spot for synonyms — combining two lexical methods together would not fix this. **Real hybrid search fuses a lexical method with a neural (semantic) method specifically because they have genuinely different, complementary blind spots** — lexical is strong on exact terms/codes/rare words a neural model might blur together, semantic is strong on synonyms/paraphrasing a lexical method can't see at all.

---

## 8.7 Fusing rankings: Reciprocal Rank Fusion (RRF)

Different retrieval methods produce scores on incompatible scales (a BM25 score of 3.9 isn't comparable to a cosine similarity of 0.4) — RRF sidesteps this by using only each method's **rank**, not its raw score:

```python
def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = defaultdict(float)
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list):
            scores[doc_id] += 1 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
```

**Tested practical**, fusing two rankings that disagreed on the #1 result:
```
Fused ranking (Reciprocal Rank Fusion):
  doc 0: RRF score = 0.0325
  doc 4: RRF score = 0.0325
  doc 8: RRF score = 0.0159
  doc 5: RRF score = 0.0159
```

Docs 0 and 4 (which each ranked highly in *at least one* of the two input rankings) rose to the top of the fused ranking, even though the two methods disagreed on which was #1. **This fusion mechanism is real and directly reusable** — in production you'd feed it a BM25 ranking and a real neural-embedding ranking (rather than this module's two lexical rankings, used here to keep the demo fully testable offline) to get the genuine complementary-blind-spots benefit described in Section 8.6.

---

## 8.8 Re-ranking: a cheap first pass, then an expensive precise pass

**Tested practical** — a two-stage pattern: cheap word-overlap over the *whole* corpus narrows to a small candidate set, then a more expensive bigram (word-pair) overlap scorer re-ranks only those candidates:

```python
def cheap_initial_retrieval(query, top_k=4):
    # runs over ALL documents — must be cheap
    ...

def expensive_rerank(query, candidate_ids, top_k=2):
    # runs only over the small candidate set — can afford to be pricier/more precise
    ...
```

**Actual output:**
```
Stage 1 (cheap, over all 5 docs) candidates: [0, 3, 1, 2]
Stage 2 (expensive, only over 4 candidates) re-ranked:
  [1] Baggage allowance is 20kg for check-in luggage and 7kg for cabin baggage on domestic flights.
  [0] Pets are allowed in the cabin only if under 7kg total weight including the carrier, subject to airline approval.
```

**Honesty note:** in production, stage 2 is typically a trained **cross-encoder** model (which scores a query-document *pair* jointly, far more accurately than comparing separately-computed embeddings, but too slow to run over an entire corpus) — this module's bigram-overlap scorer is a simplified, dependency-free stand-in illustrating the *two-stage pattern* (cheap-and-broad, then expensive-and-narrow), not a production-grade re-ranker itself. The pattern — not this specific scoring function — is what to carry forward.

---

## 8.9 Evaluating retrieval quality

**Tested practical** — precision@k and recall@k against a small hand-labeled eval set (the RAG-retrieval equivalent of Module 7's prompt evaluation harness):

```python
def precision_at_k(retrieved_ids, relevant_ids, k):
    return len(set(retrieved_ids[:k]) & relevant_ids) / k

def recall_at_k(retrieved_ids, relevant_ids, k):
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)
```

**Actual output** (k=3, one relevant document per query):
```
Query                                         | P@3    | R@3   
baggage weight limit for cabin                |   0.33 |   1.00
cancellation fee before departure             |   0.33 |   1.00
how long for refund after cancelling          |   0.33 |   1.00
visa requirements for international travel    |   0.33 |   1.00
check-in closing time                         |   0.33 |   1.00

Mean P@3: 0.333   Mean R@3: 1.000
```

Recall is perfect (the single relevant document is always somewhere in the top 3), but precision is only 0.33 — because we retrieved 3 chunks per query when only 1 was actually relevant, 2 of every 3 retrieved chunks are "noise." **This is a real, common tension**: retrieving more (higher k) tends to improve recall (less likely to miss the answer) but hurts precision (more irrelevant context reaching the LLM, which costs more tokens and can dilute answer quality) — tuning `k` is a genuine, measurable design decision, not a guess, once you have an eval set like this one.

---

## 8.10 The full pipeline, end to end — tested

**Tested practical** — retrieval (this module) feeding a grounded prompt (Module 7) into an LLM call (Module 6's mock server, standing in for a real provider):

```python
def retrieve(query, top_k=2):
    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, doc_vectors)[0]
    top_indices = np.argsort(-similarities)[:top_k]
    return [documents[i] for i in top_indices]

def build_prompt(retrieved_chunks, user_question):
    context = "\n".join(f"- {chunk}" for chunk in retrieved_chunks)
    return f"{SYSTEM_PROMPT}\n\n<context>\n{context}\n</context>\n\n<user_question>\n{user_question}\n</user_question>"

retrieved_chunks = retrieve("How much baggage can I bring?")
prompt = build_prompt(retrieved_chunks, "How much baggage can I bring?")
answer = call_llm(prompt)  # Module 6's pattern
```

**Actual output:**
```
Retrieved chunks:
  - Baggage allowance is 20kg for check-in luggage and 7kg for cabin baggage on domestic flights.
  - Cancellations made more than 24 hours before departure incur a fee of ₹500 per passenger.

Final grounded answer: Your check-in baggage allowance is 20kg, with 7kg allowed in the cabin.
```

This is a genuinely complete, working RAG pipeline — every stage tested, wired together, producing an answer grounded in retrieved content rather than the model's unconstrained parametric memory. **This is the literal backbone of your capstone's travel-FAQ feature.**

---

## 8.11 Production considerations worth knowing going in

- **Empty/low-relevance retrieval**: set a similarity threshold; if nothing clears it, don't pass weak context to the LLM — let it say "I don't have that information" (Module 7's prompt already does this), rather than silently answering from ungrounded parametric memory.
- **Freshness**: re-index incrementally when documents change, rather than reprocessing the whole knowledge base on every update.
- **Access control**: if different users should see different documents (internal vs. public FAQs), retrieval must filter by permission *before* ranking, not after — otherwise a low-ranked-but-still-visible chunk from a document a user shouldn't see could leak into context.
- **Chunk size tuning**: use an eval set like Section 8.9's to actually measure the effect of different chunk sizes on your real data, rather than guessing.

---

## 8.12 Self-check

1. Why did the TF-IDF search score 0.000 for the "dog" query even though the Pets document was clearly relevant to a human reader?
2. Why would combining TF-IDF and BM25 together *not* fix that problem, while combining BM25 with a neural embedding model would help?
3. Explain, using Module 5's `O(n²)` attention cost, why RAG is a genuine engineering necessity for a large knowledge base, not just a nice-to-have.
4. Why does a two-stage retrieve-then-rerank pipeline apply the expensive scorer only to the top-k candidates instead of the whole corpus?
5. In the precision@k / recall@k results, why was recall perfect while precision was only 0.33 — and what design choice controls that tradeoff?
6. What specifically stays the same, and what specifically changes, when you swap this module's TF-IDF vectors for a real neural embedding API?

---

### Next
Module 9 (LangChain & Hugging Face — the tooling that formalizes everything built from scratch in this module).

# Module 5 — Transformers & LLM Internals

> Models — GPT-4, Claude, Mistral — is a transformer. Module 4 ended with two unsolved RNN problems: gradients vanish over long sequences, and processing can't be parallelized. This module is, quite literally, the architecture that fixes both — worked through with real numbers, not just diagrams.

---

## 5.1 The core idea: self-attention

Instead of processing tokens one at a time through a chain (RNN-style), self-attention lets **every token directly look at every other token in the sequence, all at once**, and decide how much to "pay attention" to each one when building its own representation. No sequential dependency, no chain — every token's calculation can run in parallel on a GPU.

---

## 5.2 Query, Key, Value — worked through with real numbers

Every token produces three vectors, each via its own learned weight matrix:
- **Query (Q)**: "what am I looking for from other tokens?"
- **Key (K)**: "what do I contain, that other tokens might be looking for?"
- **Value (V)**: "what do I actually contribute, if someone attends to me?"

The attention score between two tokens is the dot product of one token's Query with another's Key — high dot product means "this Key matches what that Query is looking for."

**Tested practical — full attention computation, by hand, on 4 toy tokens:**

```python
import numpy as np
np.random.seed(7)

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

tokens = ["cheap", "flight", "to", "Goa"]
X = np.array([
    [0.9, 0.1, 0.0],
    [0.8, 0.4, 0.1],
    [0.1, 0.0, 0.8],
    [0.6, 0.2, 0.3],
])

d_model, d_k = X.shape[1], 3
# Learned in a real model; fixed here for a reproducible example
W_q = np.random.randn(d_model, d_k) * 0.5
W_k = np.random.randn(d_model, d_k) * 0.5
W_v = np.random.randn(d_model, d_k) * 0.5

Q, K, V = X @ W_q, X @ W_k, X @ W_v

scores = Q @ K.T
scaled_scores = scores / np.sqrt(d_k)
attention_weights = softmax(scaled_scores, axis=-1)

for i, tok in enumerate(tokens):
    row = attention_weights[i]
    print(f"{tok:8} attends to -> " + ", ".join(f"{t}:{w:.2f}" for t, w in zip(tokens, row)))

output = attention_weights @ V
print("\nOutput representation (weighted blend of Values):")
print(np.round(output, 3))
```

**Actual output:**
```
cheap    attends to -> cheap:0.29, flight:0.28, to:0.18, Goa:0.25
flight   attends to -> cheap:0.29, flight:0.29, to:0.18, Goa:0.25
to       attends to -> cheap:0.27, flight:0.26, to:0.22, Goa:0.25
Goa      attends to -> cheap:0.28, flight:0.28, to:0.19, Goa:0.25

Output representation (weighted blend of Values):
[[ 0.098 -0.715  0.681]
 [ 0.099 -0.715  0.686]
 [ 0.094 -0.712  0.646]
 [ 0.097 -0.714  0.672]]
```

Each row of attention weights sums to 1 (it's a probability distribution — the same softmax from Module 3). Each token's final output is a **weighted average of every token's Value vector**, weighted by how relevant each was — this is the entire self-attention mechanism, and it's just a handful of matrix multiplications plus one softmax, computable for all tokens simultaneously.

### Why scaling by `√d_k` is not optional

Dot products between vectors tend to grow larger as their dimensionality grows (you're summing more terms). Left unscaled, this pushes softmax into a near-one-hot output, killing gradient signal for every option except the top one.

**Tested practical — proving this:**
```python
d_k = 64
raw_scores = np.array([q @ k1, q @ k2, q @ k3])  # dot products in a 64-dim space
print("Softmax WITHOUT scaling:", softmax(raw_scores))
print("Softmax WITH scaling:   ", softmax(raw_scores / np.sqrt(d_k)))
```
**Actual output:**
```
Raw dot-product scores (d_k=64): [ 0.95  0.57 12.36]
Softmax WITHOUT scaling: [0. 0. 1.]
Softmax WITH scaling:    [0.1634 0.1559 0.6807]
```

Without scaling, softmax collapses to `[0, 0, 1]` — the model would learn almost nothing from two of the three options, since their gradient contribution is effectively zero. With scaling, all three retain a meaningful, learnable weight. This single division is why the mechanism is called **scaled** dot-product attention, and it's a direct, practical consequence of Module 3's softmax mechanics.

---

## 5.3 Multi-head attention

Instead of computing attention once, the transformer computes it **multiple times in parallel with different learned Q/K/V projections** ("heads"), then concatenates the results. Each head is free to specialize — one might learn to track grammatical relationships, another might track topical similarity, another positional patterns. This is analogous to looking at the same sentence through several different lenses simultaneously, then combining what each lens noticed.

---

## 5.4 Positional encoding — attention has no built-in sense of order

Self-attention computes relationships purely from content (Q, K, V) — nothing about *where* a token sits in the sequence. Left alone, attention is **permutation-invariant**: it cannot on its own distinguish "Delhi to Goa" from "Goa to Delhi," since the same set of pairwise relationships would be computed either way, just relabeled. The fix: add a **positional encoding** vector to each token's embedding before attention, injecting position information directly into the content.

**Tested practical — sinusoidal positional encoding:**
```python
def sinusoidal_positional_encoding(seq_len, d_model):
    position = np.arange(seq_len)[:, None]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe
```

**Actual output** confirms two properties worth knowing: every position gets a unique pattern, and **nearby positions are more similar to each other than distant ones**:
```
similarity(pos 0, pos 1) = 0.8838
similarity(pos 0, pos 5) = 0.7900
```

This second property matters — it means the encoding captures *relative* distance, not just "a unique ID per slot," which helps the model generalize to relationships like "the word right before me" regardless of absolute position in the sequence. (Many modern LLMs use a refinement called RoPE — Rotary Position Embedding — which encodes relative position even more directly into the attention computation itself; the sinusoidal version above is the original, most-teachable form of the same idea.)

---

## 5.5 The full transformer block — and how it *also* fixes the vanishing gradient problem

A transformer block isn't just attention — it's:
```
x  ->  self-attention  ->  add x back in (residual connection)  ->  layer norm
   ->  feed-forward network  ->  add previous result back in (residual)  ->  layer norm
```

**Residual connections** (adding a layer's *input* back to its *output*, `output = x + Layer(x)`) are the transformer's answer to Module 4's vanishing gradient problem, solved differently than LSTM gating: during backpropagation, the `+x` term guarantees the gradient has a direct, unobstructed path backward through every block, regardless of how deep the network is — it doesn't have to survive being multiplied by many small derivatives in sequence, because there's always a "shortcut" path alongside the main computation. This is a large part of why transformer-based models can be stacked far deeper than RNNs ever practically could.

**Layer normalization** rescales activations to a stable range at each step, keeping training numerically stable across very deep stacks of these blocks — dozens of layers in a small model, over a hundred in the largest ones.

---

## 5.6 Architecture variants — and which one matters for this role

| Variant | How it attends | Used for | Examples |
|---|---|---|---|
| **Encoder-only** | Bidirectional — every token sees every other token, including ones *after* it | Classification, embeddings, search relevance | BERT |
| **Decoder-only** | Causal (masked) — a token can only see itself and tokens *before* it | Free-form text generation | **GPT-4, Claude, Mistral** |
| **Encoder-decoder** | Encoder is bidirectional over the input; decoder is causal over the output, and also attends back to the encoder's output | Translation, summarization (distinct input/output sequences) | T5, original Transformer |

**Every model you'll integrate is decoder-only.** This matters practically: it's *why* these models generate text one token at a time, left to right, and can't "go back and revise" earlier tokens mid-generation the way a human editor would — a real, practical limitation worth understanding when you're designing prompts or output formats.

### Causal masking, concretely

A decoder-only model must not let a token "cheat" by attending to tokens that come after it (the ones it's supposed to be predicting). This is enforced with a mask that zeroes out (sets to `-infinity` before softmax) any attention score pointing to a future position.

**Tested practical:**
```python
seq_len = 5
raw_scores = np.random.randn(seq_len, seq_len)
mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9   # -inf above the diagonal
masked_scores = raw_scores + mask
attention_weights = softmax(masked_scores, axis=-1)
```

**Actual output** (rows = query position, columns = key position):
```
[[1.    0.    0.    0.    0.   ]
 [0.924 0.076 0.    0.    0.   ]
 [0.167 0.448 0.385 0.    0.   ]
 [0.048 0.307 0.623 0.021 0.   ]
 [0.082 0.093 0.091 0.143 0.591]]
```

Every entry above the diagonal is exactly zero — position 0 can only attend to itself; position 4 (the last) can attend to all 5 positions, since everything before it is fair game. This triangular pattern is the literal mechanism behind "the model can't see the future" during generation.

---

## 5.7 How text generation actually works: the autoregressive loop

Putting Module 3 (softmax → probability distribution) and this module's causal masking together: a decoder-only LLM generates text by repeating one loop — **predict a probability distribution over the next token, pick one (sample or greedily take the max), append it to the sequence, and repeat**, feeding the growing sequence back in each time.

**Tested practical** (using hand-written toy probability tables to isolate and show *just the loop*, not a full trained model):
```python
sequence = ["<START>"]
for step in range(6):
    current = sequence[-1]
    probs = fake_next_token_probs[current]
    next_token = max(probs, key=probs.get)  # greedy decoding
    sequence.append(next_token)
    if next_token == "<END>":
        break
```
**Actual output:**
```
step 1: after '<START>' -> generated 'the' (p=0.70)
step 2: after 'the' -> generated 'cheapest' (p=0.80)
step 3: after 'cheapest' -> generated 'flight' (p=0.90)
step 4: after 'flight' -> generated 'to' (p=0.90)
step 5: after 'to' -> generated 'Goa' (p=0.90)
step 6: after 'Goa' -> generated '<END>' (p=0.92)

Final generated sequence: the cheapest flight to Goa <END>
```

This "greedy decoding" (always pick the single highest-probability token) is one strategy; Module 3's temperature-scaled *sampling* (pick randomly, weighted by probability) is another — and this is exactly why the API parameters you'll use in Module 6 (`temperature`, `top_p`) control *how this exact loop picks the next token at each step*, not some separate, unrelated setting.

---

## 5.8 Why context windows are limited: the quadratic cost of attention

Self-attention computes a score for **every pair** of tokens — for a sequence of length `n`, that's `n × n = n²` scores, compared to an RNN's `n` sequential steps.

**Tested practical:**
```
Sequence length | RNN steps (sequential) | Attention pair scores
              10 |                     10 |                    100
             100 |                    100 |                 10,000
           1,000 |                  1,000 |              1,000,000
          10,000 |                 10,000 |            100,000,000
         100,000 |                100,000 |         10,000,000,000
```

At 100,000 tokens, attention requires **10 billion** pairwise scores. This quadratic growth is the direct, mathematical reason context windows are limited and expensive to extend, and it's a large part of *why RAG exists at all* (Module 8): rather than stuffing an entire knowledge base into the context window and paying the quadratic cost on mostly-irrelevant text, you retrieve only the handful of relevant chunks and pay the quadratic cost on a much smaller, relevant sequence instead.

---

## 5.9 Tying the whole architecture together

1. Text → tokens (Module 4's BPE) → token embeddings (Module 4) + positional encoding (this module)
2. Stack of transformer blocks: multi-head self-attention (with causal masking, for decoder-only models) → residual + layer norm → feed-forward → residual + layer norm
3. Final layer produces logits over the vocabulary → softmax (Module 3) → probability distribution
4. Sample or greedily pick the next token → append → repeat (this module's autoregressive loop)

Every concept from Modules 3-5 is a piece of this one pipeline. This is what's actually running, at enormous scale, behind every GPT-4/Claude/Mistral API call you'll make starting next module.

---

## 5.10 Self-check

1. Walk through why scaling attention scores by `√d_k` prevents softmax from saturating — connect it back to Module 3's softmax mechanics.
2. Why can't self-attention alone tell the difference between "Delhi to Goa" and "Goa to Delhi"?
3. Explain, in one sentence, how a residual connection (`output = x + Layer(x)`) addresses the vanishing gradient problem differently than LSTM gates do.
4. Why must GPT-4/Claude/Mistral generate text one token at a time, left to right, rather than all at once? (Hint: which architecture variant are they, and what does that imply?)
5. Why does attention's `O(n²)` cost make RAG a practical *necessity* for large knowledge bases rather than just an optimization?
6. In the autoregressive generation practical, what would change if we used temperature-scaled sampling instead of always picking the greedy maximum?

---

### Next
Module 6 (Working with LLM APIs — OpenAI, Claude, Mistral).

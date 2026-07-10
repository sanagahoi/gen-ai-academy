# Module 4 — Deep Learning & NLP Fundamentals

> Module 3 gave you the three primitives (vectors, probability, gradients). This module uses them to answer a specific question: how do you build a network that understands *sequences* — where order matters and length varies — rather than just fixed-size inputs like a car's mileage and age? The answer this module builds toward (RNNs, then their breaking point) is exactly the motivation for the transformer architecture in Module 5. You're not learning RNNs to use them — you're learning them to understand *why transformers had to be invented*, which is a question interviewers genuinely ask.

---

## 4.1 From a single neuron to a network

Module 3's tiny 2-layer network (`x → w1,b1 → sigmoid → w2,b2 → sigmoid → loss`) *is* a neural network — real ones just stack more layers and more neurons per layer. Each layer is: multiply by weights, add a bias, apply a non-linear **activation function**.

**Why the non-linearity matters:** stacking purely linear layers collapses mathematically into a single linear layer, no matter how many you stack (a linear function of a linear function is still linear) — you'd gain nothing from depth. The activation function is what lets a deep network represent genuinely complex, curved decision boundaries instead of just a straight line.

**Sigmoid vs. ReLU:** Module 3 used sigmoid (squashes to 0-1, useful for a final probability-like output). For hidden layers, modern networks almost always use **ReLU** (`f(z) = max(0, z)`) instead, because sigmoid's derivative gets tiny for large positive or negative inputs (look back at Module 3's chain rule — a derivative near zero anywhere in the chain kills the gradient for every layer before it). ReLU's derivative is a clean 1 for any positive input, which keeps gradients flowing through deep networks far better. This exact issue — small derivatives compounding through many layers — is the seed of the bigger problem this module is building toward.

---

## 4.2 Why a plain feedforward network can't handle language

Car Price Predictor takes a **fixed-size** input (age, mileage, a few other features) and produces one output — a plain feedforward network fits that perfectly. Language doesn't fit this shape at all:

- **Variable length**: "Book a flight" and "Please find me the cheapest available flight to Goa departing next Tuesday morning" are wildly different lengths, but a feedforward network needs a fixed-size input.
- **Order matters**: "dog bites man" and "man bites dog" contain identical words but opposite meanings — a network that just looked at "which words are present" (ignoring order) couldn't tell them apart.

You need an architecture built around *processing a sequence, one element at a time, while remembering what came before*. That's exactly what an RNN is.

---

## 4.3 Recurrent Neural Networks (RNNs)

### 4.3.1 The core idea: a hidden state carried through time

An RNN processes a sequence one token at a time, maintaining a **hidden state** — a vector summarizing everything seen so far — and updating it at every step:

```
h_t = tanh(W_xh @ x_t + W_hh @ h_(t-1) + b_h)
```

`x_t` is the input at time step `t` (e.g., the current word), `h_(t-1)` is the hidden state carried over from the previous step, and `h_t` is the new hidden state. The same weights (`W_xh`, `W_hh`) are reused at every time step — this weight-sharing across time is what lets an RNN handle sequences of any length with a fixed number of parameters.

**Tested practical** — a tiny RNN processing a 5-word toy sequence:

```python
import numpy as np
np.random.seed(0)

hidden_size, input_size = 4, 3
W_xh = np.random.randn(hidden_size, input_size) * 0.5
W_hh = np.random.randn(hidden_size, hidden_size) * 0.5
b_h = np.zeros(hidden_size)

def rnn_step(x_t, h_prev):
    return np.tanh(W_xh @ x_t + W_hh @ h_prev + b_h)

# Toy input vectors loosely standing in for "cheapest flight to Goa tomorrow"
sequence = [
    np.array([0.9, 0.1, 0.0]),   # "cheapest"
    np.array([0.8, 0.3, 0.0]),   # "flight"
    np.array([0.1, 0.0, 0.9]),   # "to"
    np.array([0.7, 0.2, 0.1]),   # "Goa"
    np.array([0.2, 0.6, 0.3]),   # "tomorrow"
]

h = np.zeros(hidden_size)
for t, x_t in enumerate(sequence):
    h = rnn_step(x_t, h)
    print(f"step {t+1}: hidden state = {np.round(h, 3)}")
```

**Actual output:**
```
step 1: hidden state = [0.672 0.801 0.397 0.19 ]
step 2: hidden state = [ 0.83   0.918 -0.136  0.342]
step 3: hidden state = [ 0.729  0.031 -0.737  0.723]
step 4: hidden state = [ 0.737  0.778 -0.832  0.74 ]
step 5: hidden state = [ 0.61   0.579 -0.858  0.45 ]
```

Notice the hidden state keeps changing at every step, carrying forward a running summary — by step 5, it reflects the influence of all five words, not just "tomorrow" alone. This is exactly what lets an RNN-based model do things like sentiment analysis or next-word prediction on real sentences: the final hidden state is a compressed summary of the whole sequence, which can then be fed into an output layer.

### 4.3.2 What RNNs were actually used for

Before transformers, RNN variants (especially LSTMs) powered machine translation, speech recognition, and early chatbots. **Real-world relevance to this role:** you likely won't build an RNN in production in 2026, but understanding them is what lets you explain, in an interview, *why* the field moved to transformers — which is a much more compelling answer than just "transformers are better."

---

## 4.4 The vanishing gradient problem — RNNs' fatal flaw for long sequences

### 4.4.1 Why it happens

Training an RNN requires backpropagating the gradient *through every time step* — this is called **backpropagation through time (BPTT)**, and it's the same chain rule from Module 3, just applied repeatedly across dozens or hundreds of steps instead of two layers. Each step multiplies in another local derivative (from the `tanh` activation). Since `tanh`'s derivative is at most 1.0 and typically well below that, **multiplying many such derivatives together shrinks the gradient exponentially toward zero** as the sequence gets longer.

**Tested practical — proving this numerically:**

```python
import numpy as np

def tanh_derivative(z):
    t = np.tanh(z)
    return 1 - t**2

np.random.seed(1)
typical_z_values = np.random.uniform(-1.5, 1.5, 200)
typical_derivative = np.mean(tanh_derivative(typical_z_values))
print(f"Average tanh derivative for typical activations: {typical_derivative:.4f}\n")

for T in [1, 5, 10, 20, 50, 100]:
    gradient_magnitude = typical_derivative ** T
    print(f"Sequence length {T:>4} -> gradient magnitude: {gradient_magnitude:.10f}")
```

**Actual output:**
```
Average tanh derivative for typical activations: 0.5687

Sequence length    1 -> gradient magnitude: 0.5687136584
Sequence length    5 -> gradient magnitude: 0.0594933320
Sequence length   10 -> gradient magnitude: 0.0035394565
Sequence length   20 -> gradient magnitude: 0.0000125278
Sequence length   50 -> gradient magnitude: 0.0000000000
Sequence length  100 -> gradient magnitude: 0.0000000000
```

By 20 time steps, the gradient signal is already 100,000 times smaller than at step 1; by 50 steps it's numerically indistinguishable from zero. **What this means in practice:** the network effectively can't learn dependencies between words that are far apart in a long sequence — the error signal from a mistake made at word 50 simply never meaningfully reaches the weights responsible for word 1. **Real-world application:** imagine an RNN reading a long travel-policy document to answer "what's the refund window mentioned in paragraph one?" after processing 40 more paragraphs — by the time it reaches the end, the gradient (and, correspondingly, its ability to *use* that early information at training time) has vanished. This is precisely the kind of long-document task RAG (Module 8) and transformers were built to handle well.

### 4.4.2 LSTMs and GRUs — a partial fix

LSTMs (Long Short-Term Memory) and GRUs (Gated Recurrent Units) add **gates** — learned mechanisms that decide what to keep, forget, or update in the hidden state at each step — specifically to fight vanishing gradients by giving the gradient a more direct path backward. They meaningfully extended how long a sequence RNN-family models could handle, and were state-of-the-art for years. But they only *mitigated* the problem, and left a second, entirely separate problem untouched:

### 4.4.3 The problem gating can't fix: RNNs can't be parallelized

Computing `h_t` requires `h_(t-1)`, which requires `h_(t-2)`, and so on — **you cannot compute step 10 before step 9 finishes.** On modern GPUs, which are built for massively parallel computation, this sequential dependency is a serious bottleneck: you can't throw more hardware at an RNN to process a sequence faster, because the steps are fundamentally chained one after another. Training on the huge datasets modern LLMs use would be impractically slow with this constraint. **This — not just the vanishing gradient — is the real reason transformers replaced RNNs**: the attention mechanism (Module 5) processes an entire sequence's relationships in parallel, no step-by-step chain required.

---

## 4.5 Tokenization: turning text into something a model can process

### 4.5.1 Why not just use whole words?

A whole-word vocabulary has two problems: it's huge (hundreds of thousands of words across a language, more with proper nouns/typos/domain terms), and it completely fails on any word not seen during training (a brand-new travel destination name, a typo, a made-up product name). **Subword tokenization** solves both: build a vocabulary of common *chunks* of characters, so any word — even one never seen before — can be represented as a sequence of known pieces.

### 4.5.2 Byte-Pair Encoding (BPE), built from scratch

BPE builds its vocabulary bottom-up: start with individual characters, then repeatedly merge the *most frequent adjacent pair* into a new single symbol, building up larger units for common patterns while leaving rare patterns as smaller pieces.

**Tested practical** — the classic worked example, run end to end:

```python
from collections import Counter

def get_pair_counts(corpus_words):
    pairs = Counter()
    for word, freq in corpus_words.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs

def merge_pair(pair, corpus_words):
    bigram = " ".join(pair)
    replacement = "".join(pair)
    return {word.replace(bigram, replacement): freq for word, freq in corpus_words.items()}

# Word -> frequency, each pre-split into characters ("</w>" marks word end)
corpus = {
    "l o w e r </w>": 2,
    "l o w e s t </w>": 2,
    "n e w e s t </w>": 3,
    "w i d e s t </w>": 1,
    "n e w </w>": 4,
}

for i in range(8):
    pairs = get_pair_counts(corpus)
    if not pairs:
        break
    best_pair = max(pairs, key=pairs.get)
    corpus = merge_pair(best_pair, corpus)
    print(f"Merge {i+1}: {best_pair} -> '{''.join(best_pair)}'  (occurred {pairs[best_pair]}x)")
```

**Actual output:**
```
Merge 1: ('w', 'e') -> 'we'  (occurred 7x)
Merge 2: ('n', 'e') -> 'ne'  (occurred 7x)
Merge 3: ('s', 't') -> 'st'  (occurred 6x)
Merge 4: ('st', '</w>') -> 'st</w>'  (occurred 6x)
Merge 5: ('we', 'st</w>') -> 'west</w>'  (occurred 5x)
Merge 6: ('l', 'o') -> 'lo'  (occurred 4x)
Merge 7: ('ne', 'w') -> 'new'  (occurred 4x)
Merge 8: ('new', '</w>') -> 'new</w>'  (occurred 4x)
```

Notice `"new"` and `"west"` emerge naturally as single merged units purely because they're frequent in this corpus — nobody told the algorithm these are "real" word-parts; it discovered them from frequency alone. This is exactly the algorithm (with a far larger real corpus) behind GPT-style tokenizers: common words often become a single token, while rare or unfamiliar words get split into smaller familiar pieces — which is why LLMs can process a word they've genuinely never seen before without breaking.

---

## 4.6 Word embeddings: from one-hot to dense, meaningful vectors

### 4.6.1 One-hot encoding — the naive approach, and why it fails

Represent each word in your vocabulary as a vector of all zeros except a single 1 at that word's position. Problems: the vector length equals your entire vocabulary size (huge, wasteful), and **every word is equally "different" from every other word** — the one-hot vectors for "flight" and "airfare" are just as mathematically unrelated as "flight" and "banana," which throws away exactly the information you'd want a model to use.

### 4.6.2 Dense embeddings — the fix

Instead, represent each word as a short, dense vector (a few hundred numbers, not vocabulary-sized) *learned* such that words used in similar contexts end up with similar vectors — this is called the **distributional hypothesis** ("a word is characterized by the company it keeps"). This is precisely what Module 3's cosine-similarity practical was measuring — those toy embeddings for "cheapest flight to Goa" scoring highly similar to "best beach resorts in Goa" is exactly the property real trained embeddings have, just learned automatically from data rather than hand-picked.

**Real-world application, tying directly to your capstone:** when your travel assistant's RAG pipeline (Module 8) embeds a user's question and every FAQ document, it's relying entirely on this property — that semantically related text ends up close together in vector space — to find the right document to ground the LLM's answer in.

---

## 4.7 Where this leaves us, heading into Module 5

You now know: neural networks need non-linearities to be useful, RNNs were the first real attempt at handling sequences but suffer from vanishing gradients *and* an unavoidable sequential bottleneck, subword tokenization is how text becomes model input, and dense embeddings are how meaning gets represented as geometry. Module 5 introduces the **transformer** — the architecture that solves RNNs' two core problems at once: self-attention lets every token look at every other token *in parallel* (no sequential chain), and because there's no repeated multiplication of small derivatives across time steps, the vanishing gradient problem is far less severe. Every LLM you'll integrate (GPT-4, Claude, Mistral) is a transformer, for exactly these reasons.

---

## 4.8 Self-check

1. Why does stacking purely linear layers gain you nothing, no matter how many layers you add?
2. In your own words, why can't an RNN's time steps be computed in parallel, and why does that matter on real hardware?
3. Explain why a derivative that's "usually less than 1" becomes catastrophic specifically when multiplied across *many* steps, using the numbers from the vanishing-gradient practical.
4. Why does BPE tokenization handle a word the model has never seen before, when a whole-word vocabulary can't?
5. What specific property of dense word embeddings makes RAG's retrieval step (Module 8) work at all?
6. Name the two separate problems transformers solve relative to RNNs — they are not the same problem, and interviewers may ask for both.

---

### Next
**"next"** for Module 5 (Transformers & LLM internals — self-attention, worked through in detail).

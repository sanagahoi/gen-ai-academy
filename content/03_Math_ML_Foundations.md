# Module 3 — Math & ML Foundations for GenAI

> This module makes you someone who can look at "temperature," "embedding," "gradient descent," or "loss didn't converge" and actually know what's happening underneath, instead of treating the model as a magic box. Every LLM concept in Modules 5 onward (attention, fine-tuning, embeddings, RAG) is built directly on the three ideas in this module: vectors, probability, and gradients.

---

## 3.1 Why an "applied" GenAI engineer still needs this

You won't be deriving backpropagation by hand. But you will be asked things like "why did lowering the temperature make the chatbot more repetitive," "why are these two documents scoring as similar when they shouldn't be," or "why isn't the fine-tuning loss going down" — and every one of those questions has a one-sentence answer *if* you know the underlying math concept, and is a total mystery if you don't. This module gives you those concepts, each tied to something you'll actually touch later in the course.

---

## 3.2 Linear algebra: vectors, and why "similarity" is a geometry problem

### 3.2.1 What a vector actually is, here

Forget abstract math-class vectors for a second. In GenAI, a vector is just **a list of numbers representing something**, where each number captures some aspect of the thing. An embedding (Module 5 onward) is a vector — e.g., a piece of text turned into a list of a few hundred or a few thousand numbers, positioned in space such that texts with similar *meaning* end up as vectors pointing in similar *directions*.

### 3.2.2 Dot product and vector norm — the two operations everything else is built from

**Dot product**: multiply corresponding numbers in two vectors and sum them.
```
a = [a1, a2, a3], b = [b1, b2, b3]
a · b = a1*b1 + a2*b2 + a3*b3
```

**Norm (length/magnitude)** of a vector:
```
||a|| = sqrt(a1² + a2² + a3²)
```

### 3.2.3 Cosine similarity — the single most important formula for RAG (Module 8)

```
cosine_similarity(a, b) = (a · b) / (||a|| * ||b||)
```

This measures the **angle** between two vectors, ignoring their length — a value of 1 means they point in exactly the same direction (maximally similar), 0 means they're unrelated (perpendicular), -1 means opposite. This is *the* metric behind "semantic search" in RAG: embed a user's question, embed every document chunk, and cosine similarity tells you which chunks point in the "most similar meaning" direction.

**Tested practical:**
```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Toy "embeddings" — 3 made-up dimensions capturing
# [is_travel_related, is_food_related, is_tech_related].
# Real embeddings have hundreds of dimensions with no human-readable
# meaning per dimension, but the geometry works identically.
embeddings = {
    "cheapest flight to Goa":      np.array([0.9, 0.05, 0.05]),
    "best beach resorts in Goa":   np.array([0.8, 0.1, 0.05]),
    "how to cook goan fish curry": np.array([0.1, 0.9, 0.0]),
    "python for loop tutorial":    np.array([0.0, 0.05, 0.95]),
}

query = np.array([0.85, 0.1, 0.05])  # "goa travel deals"

for doc, vec in embeddings.items():
    print(f"{doc:35} | {cosine_similarity(query, vec):.4f}")
```

**Actual output:**
```
cheapest flight to Goa              | 0.9981
best beach resorts in Goa           | 1.0000
how to cook goan fish curry         | 0.2254
python for loop tutorial            | 0.0644
```

Notice both actual Goa-travel documents score near 1.0 while the food and Python documents score far lower — **this exact ranking mechanism is what a vector database does at retrieval time in RAG**, just over thousands or millions of real embeddings instead of 4 toy ones, and using a real trained embedding model instead of hand-picked numbers. When Module 8 says "retrieve the top-k most similar chunks," this calculation, at scale, is literally what's happening.

### 3.2.4 Matrices, briefly

A matrix is a grid of numbers — you can think of a batch of vectors stacked together as a matrix (e.g., embeddings for 1,000 documents = a 1000-row matrix). Matrix multiplication is how a neural network layer processes a whole batch of inputs at once instead of one at a time — it's the operation your GPU is actually optimized to accelerate. You don't need to hand-compute matrix multiplication for this role; you need to know that "a neural network layer" is, mechanically, a matrix multiplication followed by adding a bias and applying a non-linear function — which is exactly what Section 3.5 walks through.

---

## 3.3 Probability: why an LLM is fundamentally a probability machine

### 3.3.1 The core idea

At every step, an LLM does not "know" the next word — it computes a **probability distribution over its entire vocabulary** (every possible next token) and then samples from it. "Generating text" is really "repeatedly sampling from a probability distribution, one token at a time." This reframing explains a lot of LLM behavior that otherwise seems mysterious — including hallucination (a fluent-sounding but wrong continuation can still have high probability) and why the same prompt can give different answers (you're sampling, not looking up a fact).

### 3.3.2 Softmax — turning raw scores into a valid probability distribution

A model's raw output for "what's the next token" is a list of scores called **logits** — arbitrary numbers, can be negative, don't sum to 1. Softmax converts logits into a proper probability distribution (all values between 0 and 1, summing to exactly 1):

```
softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)
```

### 3.3.3 Temperature — dividing the logits before softmax

```
softmax(z_i / T) 
```

Lower `T` sharpens the distribution (the highest-scoring option dominates even more); higher `T` flattens it (options become more evenly likely). This is precisely the "temperature" parameter you set when calling the OpenAI/Anthropic/Mistral API in Module 6 — now you'll know exactly what it's doing mathematically, not just "lower = more focused" as a rule of thumb.

**Tested practical** — the next-word scores after "The cheapest flight to Goa departs on...":
```python
import numpy as np

def softmax(logits, temperature=1.0):
    scaled = np.array(logits) / temperature
    scaled = scaled - np.max(scaled)  # numerical stability trick — doesn't change the result
    exp_vals = np.exp(scaled)
    return exp_vals / np.sum(exp_vals)

next_word_logits = {"Monday": 2.1, "Tuesday": 1.8, "Wednesday": 0.4, "Friday": 3.0}
words = list(next_word_logits.keys())
logits = list(next_word_logits.values())

for temp in [0.2, 1.0, 2.0]:
    probs = softmax(logits, temperature=temp)
    print(f"\nTemperature = {temp}")
    for word, p in sorted(zip(words, probs), key=lambda x: -x[1]):
        print(f"  {word:10} {p:.4f}")
```

**Actual output:**
```
Temperature = 0.2
  Friday     0.9866
  Monday     0.0110
  Tuesday    0.0024
  Wednesday  0.0000

Temperature = 1.0
  Friday     0.5612
  Monday     0.2281
  Tuesday    0.1690
  Wednesday  0.0417

Temperature = 2.0
  Friday     0.4067
  Monday     0.2593
  Tuesday    0.2232
  Wednesday  0.1108
```

At `T=0.2`, "Friday" nearly always wins (98.7%) — this is why low temperature makes an LLM's output feel deterministic and repetitive. At `T=2.0`, all four options are much closer to equally likely — higher temperature, more variety, but also more risk of a weird/low-quality token getting picked. **Real-world application:** for your travel assistant, you'd want *low* temperature for factual answers (baggage policy, prices) where you want the most likely, consistent answer, but might allow *higher* temperature for creative tasks like generating varied itinerary suggestions.

### 3.3.4 Cross-entropy loss — what a model is actually trained to minimize

When training, the model's predicted probability distribution is compared against the true next token (which has probability 1 for the correct token, 0 for everything else) using **cross-entropy loss**:
```
loss = -log(predicted_probability_of_the_correct_token)
```
If the model assigns high probability to the correct token, `-log(high number close to 1)` is close to 0 (low loss, good). If it assigns low probability to the correct answer, `-log(small number)` is a large positive number (high loss, bad). This is the single number that gradient descent (next section) is working to minimize, across billions of training examples.

---

## 3.4 Calculus: gradients, and how a model actually learns

### 3.4.1 The derivative, as "which way to nudge this number"

A derivative tells you how much a function's output changes if you nudge one input slightly. For training a model, we care about one specific derivative repeatedly: **how does the loss change if I nudge this particular weight slightly?** If nudging a weight up increases the loss, we should nudge it down instead (and vice versa) — that's the entire idea behind gradient descent.

### 3.4.2 Gradient descent, concretely

```
new_weight = old_weight - learning_rate * (derivative of loss with respect to that weight)
```
Repeat this for every weight, many times (each full pass over the training data is called an **epoch**), and the loss goes down. `learning_rate` controls how big each nudge is — too high and training overshoots and can diverge; too low and training takes forever to converge.

**Tested practical — gradient descent from scratch, fitting a linear model to synthetic car-price data:**

```python
import numpy as np
np.random.seed(42)

# Synthetic data: price as a linear function of car age, plus noise
n = 200
age = np.random.uniform(0, 10, n)
true_w, true_b = -80000, 1200000
noise = np.random.normal(0, 40000, n)
price = true_w * age + true_b + noise

# Normalize age for stable gradient descent — a real, common practical step
age_mean, age_std = age.mean(), age.std()
age_norm = (age - age_mean) / age_std

def predict(w, b, x):
    return w * x + b

def mse_loss(w, b, x, y):
    return np.mean((predict(w, b, x) - y) ** 2)

def gradients(w, b, x, y):
    error = predict(w, b, x) - y
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    return dw, db

w, b = 0.0, 0.0
learning_rate = 0.1
for epoch in range(500):
    dw, db = gradients(w, b, age_norm, price)
    w -= learning_rate * dw
    b -= learning_rate * db
    if epoch % 100 == 0:
        print(f"epoch {epoch:4d} | loss = {mse_loss(w, b, age_norm, price):,.0f} | w = {w:.1f} | b = {b:,.1f}")

w_real_units = w / age_std   # undo the normalization to interpret the result
print(f"\nLearned: price changes by ~₹{w_real_units:,.0f} per year of age")
print(f"True value used to generate the data: ₹{true_w:,.0f} per year of age")
```

**Actual output:**
```
epoch    0 | loss = 462,829,441,292 | w = -47248.2 | b = 163,098.3
epoch  100 | loss = 1,494,121,921 | w = -236241.2 | b = 815,491.6
epoch  200 | loss = 1,494,121,921 | w = -236241.2 | b = 815,491.6
...
Learned: price changes by ~₹-80,312 per year of age
True value used to generate the data: ₹-80,000 per year of age
```

Two things worth noticing: **(1)** the loss drops sharply and then plateaus — that's convergence, gradient descent has found the minimum and further epochs don't help; **(2)** the learned value (₹-80,312/year) lands almost exactly on the true underlying value (₹-80,000/year) that generated the data — proof this simple, from-scratch gradient descent loop actually recovers the real relationship, with no library (`sklearn`, etc.) doing the work for you. This is the same core loop — predict, compute loss, compute gradient, nudge weights — that trains everything from Car Price Predictor's regression model up to a multi-billion-parameter LLM; only the size and the specific loss function change.

### 3.4.3 The chain rule — how gradients flow backward through multiple layers (backpropagation)

A neural network stacks multiple operations (layer 1 → activation → layer 2 → activation → ... → loss). The chain rule lets you compute the gradient of the loss with respect to an *early* layer's weights by multiplying together the local derivatives of each step in between — this multiplying-derivatives-along-a-path process is exactly what **backpropagation** means.

**Tested practical — a tiny 2-layer network, computing gradients by hand via the chain rule, then verifying against numerical gradient checking (a real technique used to catch bugs in gradient computation):**

```python
import numpy as np

def sigmoid(z): return 1 / (1 + np.exp(-z))
def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

# x -> (w1,b1) -> sigmoid -> a1 -> (w2,b2) -> sigmoid -> output -> loss
x, target = 2.0, 1.0
w1, b1, w2, b2 = 0.5, 0.1, -0.3, 0.2

def forward(w1, b1, w2, b2):
    z1 = w1 * x + b1
    a1 = sigmoid(z1)
    z2 = w2 * a1 + b2
    output = sigmoid(z2)
    loss = (output - target) ** 2
    return loss, (z1, a1, z2, output)

loss, (z1, a1, z2, output) = forward(w1, b1, w2, b2)

# Chain rule, one link at a time:
d_loss_d_output = 2 * (output - target)          # loss = (output - target)^2
d_output_d_z2 = sigmoid_derivative(z2)            # output = sigmoid(z2)
d_z2_d_w2, d_z2_d_a1 = a1, w2                     # z2 = w2*a1 + b2
d_a1_d_z1 = sigmoid_derivative(z1)                # a1 = sigmoid(z1)
d_z1_d_w1 = x                                     # z1 = w1*x + b1

# Multiply the local derivatives along the path back to each weight
d_loss_d_w2 = d_loss_d_output * d_output_d_z2 * d_z2_d_w2
d_loss_d_w1 = d_loss_d_output * d_output_d_z2 * d_z2_d_a1 * d_a1_d_z1 * d_z1_d_w1

print(f"Manual:    d_loss/d_w2 = {d_loss_d_w2:.6f}, d_loss/d_w1 = {d_loss_d_w1:.6f}")

# Sanity check against numerical (finite-difference) gradients
eps = 1e-6
loss_plus, _  = forward(w1, b1, w2 + eps, b2)
loss_minus, _ = forward(w1, b1, w2 - eps, b2)
numerical_dw2 = (loss_plus - loss_minus) / (2 * eps)
print(f"Numerical: d_loss/d_w2 = {numerical_dw2:.6f}")
```

**Actual output:**
```
Manual:    d_loss/d_w2 = -0.189887, d_loss/d_w1 = 0.028453
Numerical: d_loss/d_w2 = -0.189887
```

The hand-computed chain-rule gradient and the independently-computed numerical gradient match to six decimal places. This is the actual technique ("gradient checking") used to verify a backpropagation implementation is bug-free before trusting it to train a real model — and now you've both derived it by hand and confirmed it's correct, rather than taking "backprop just works" on faith.

---

## 3.5 Putting it together: how a neural network actually trains, end to end

1. **Forward pass**: input flows through layers (matrix multiply + bias + non-linear activation, repeated), producing an output.
2. **Loss**: compare the output to the true target using a loss function (MSE for regression like your Car Price Predictor, cross-entropy for classification like your Loan Eligibility Checker, and also cross-entropy for what an LLM predicts at each token).
3. **Backward pass**: use the chain rule to compute how much each weight in the network contributed to the loss.
4. **Update**: nudge every weight slightly in the direction that reduces the loss (gradient descent).
5. **Repeat** across many batches of data, many epochs, until the loss stops meaningfully improving.

This exact five-step loop is at a scale of billions of parameters and trillions of tokens — when GPT-4, Claude, or Mistral were trained. **You will not train an LLM from scratch in this role** (that's a different, far more resource-intensive job), but understanding this loop is what lets you reason intelligently about fine-tuning (Module 8-9 territory) instead of treating it as a black box.

---

## 3.6 Self-check

1. Why does cosine similarity ignore vector length, and why is that the right choice for comparing text embeddings?
2. If you set an LLM API's temperature very low, what is that doing mathematically to the model's output probability distribution?
3. Walk through, in your own words, why cross-entropy loss produces a huge number when the model confidently predicts the *wrong* token.
4. In the gradient descent practical, why did we normalize `age` before training, and what do you think would happen if we skipped that step? (Try removing the normalization and re-running it — see for yourself.)
5. In the backprop practical, explain in one sentence why `d_loss_d_w1` requires more terms multiplied together than `d_loss_d_w2` does.
6. Why is "numerical gradient checking" a useful sanity check to run when debugging a neural network you're building from scratch?

---

### Next
**"next "** for Module 4 (Deep Learning & NLP fundamentals — neural nets, RNNs, and why transformers replaced them).

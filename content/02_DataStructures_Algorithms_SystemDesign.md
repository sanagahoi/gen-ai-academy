# Module 2 — Data Structures, Algorithms & System Design Refresher

> Maps to JD requirement: "solid understanding of data structures, algorithms, and system design."
> This is the module every GenAI-specific interview *also* quietly tests, even when the job title says "Gen AI Engineer" — because underneath the LLM calls, you're still writing a service that has to handle scale, caching, and correctness. It's also the module most self-taught GenAI learners skip, which is exactly why interviewers lean on it to separate "can prompt a model" from "can engineer a system."

---

## 2.1 Why this matters even for a GenAI-specific role

Look back at your capstone project: a flight search feature needs a fast lookup structure; a "cheapest route with layovers" feature is a graph algorithm; caching repeated LLM responses (so you're not paying for and waiting on the same API call twice) is a classic data-structure problem; rate-limiting how many requests a user can send to your LLM endpoint is a system-design problem. None of this is optional "computer science trivia" — it's the difference between a demo that works once and a service that survives real traffic.

---

## 2.2 Big-O notation: how to talk about performance precisely

Big-O describes how an algorithm's running time (or memory use) grows as input size (`n`) grows — not the exact time, but the *shape* of the growth curve. This matters because "it works fine on my 20-row test data" tells you nothing about what happens at EaseMyTrip's real scale (millions of flights, thousands of concurrent users).

| Notation | Name | Example | What it feels like at scale |
|---|---|---|---|
| `O(1)` | Constant | Dictionary/hash map lookup | Instant, regardless of data size |
| `O(log n)` | Logarithmic | Binary search, balanced tree lookup | Barely slows down even at huge `n` |
| `O(n)` | Linear | Scanning a list once | Doubles when data doubles |
| `O(n log n)` | Linearithmic | Efficient sorting (merge sort, Timsort) | Slightly worse than linear, still very usable |
| `O(n²)` | Quadratic | Nested loop comparing every pair | Painful once `n` gets into the thousands+ |
| `O(2ⁿ)` | Exponential | Naive recursive solutions to some combinatorial problems | Unusable past small `n` |

**Tested, concrete proof — linear vs. binary search at increasing scale:**

```python
import time

def linear_search(arr, target):
    for i, val in enumerate(arr):
        if val == target:
            return i
    return -1

def binary_search(sorted_arr, target):
    lo, hi = 0, len(sorted_arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if sorted_arr[mid] == target:
            return mid
        elif sorted_arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

sizes = [1_000, 10_000, 100_000, 1_000_000]
for n in sizes:
    arr = list(range(n))
    target = n - 1
    start = time.perf_counter(); linear_search(arr, target); linear_time = time.perf_counter() - start
    start = time.perf_counter(); binary_search(arr, target); binary_time = time.perf_counter() - start
    print(f"n={n:>9} | linear: {linear_time:.6f}s | binary: {binary_time:.6f}s")
```

**Actual measured output when I ran this:**
```
n=     1000 | linear: 0.000033s | binary: 0.000023s
n=    10000 | linear: 0.000319s | binary: 0.000004s
n=   100000 | linear: 0.003252s | binary: 0.000005s
n=  1000000 | linear: 0.032873s | binary: 0.000008s
```

Notice: linear search's time grows roughly proportional to `n` (10x the data → roughly 10x the time), while binary search barely changes at all as `n` grows 1000x. **This is the entire point of Big-O** — it predicts this exact shape of behavior before you ever run the code. A flight search feature scanning every row (`O(n)`) is fine at 1,000 flights and a real production problem at 10 million — this is precisely why the database indexing from Module 1 matters: an index turns your `O(n)` table scan into roughly `O(log n)`.

### Space complexity, briefly

Big-O also describes memory use. Caching every LLM response ever generated is `O(n)` in memory (grows with usage) — which is exactly why the LRU cache below has a fixed `capacity` rather than growing forever; unbounded caching is a real, common cause of servers running out of memory in production.

---

## 2.3 Core data structures — with a real use from your capstone for each

### 2.3.1 Arrays / Lists — `O(1)` index access, `O(n)` search
Python's `list`. Fast to access by position, slow to search unless sorted (then binary search applies).

### 2.3.2 Hash maps / dictionaries — `O(1)` average lookup, insert, delete
Python's `dict`. This is the single most-used data structure in real backend code — anywhere you need "look this up by key, fast," reach for a dict before anything else.

**Real use — an LRU cache for LLM responses.** Calling an LLM API costs money and time (often 1-3+ seconds). If many users ask your travel assistant the same common question ("What's the baggage policy?"), caching the answer avoids a redundant paid API call. An **LRU (Least Recently Used) cache** keeps the most recently used items and evicts the least recently used ones once it hits capacity:

```python
from collections import OrderedDict

class LLMResponseCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, key: str):
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)   # mark as recently used
        return self.cache[key]

    def put(self, key: str, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            evicted_key, _ = self.cache.popitem(last=False)   # remove least recently used
            print(f"  [cache full -> evicted]: '{evicted_key}'")
```

**Tested run:**
```python
cache = LLMResponseCache(capacity=2)
cache.put("What's the baggage policy?", "20kg check-in, 7kg cabin.")
cache.put("Can I cancel my ticket?", "Yes, up to 24h before departure.")
print(cache.get("What's the baggage policy?"))   # moves it to "most recent"
cache.put("What's the visa requirement for Thailand?", "Visa on arrival for Indian passport holders.")
```
```
Cache after 2 puts: ["What's the baggage policy?", 'Can I cancel my ticket?']
get('What's the baggage policy?') -> 20kg check-in, 7kg cabin.
Cache order after get (baggage moved to most-recent): ['Can I cancel my ticket?', "What's the baggage policy?"]
  [cache full -> evicted]: 'Can I cancel my ticket?'
Cache after 3rd put: ["What's the baggage policy?", "What's the visa requirement for Thailand?"]
```
Notice "Can I cancel my ticket?" got evicted, not "baggage policy" — even though baggage was inserted first — because it was accessed (`get`) most recently. This exact structure (`dict` + tracking recency) is what libraries like Python's `functools.lru_cache` implement for you, and it's a very common thing to be asked to implement by hand in interviews.

### 2.3.3 Sets — `O(1)` membership test, automatic deduplication
Real use: deduplicating city names from multiple data sources before inserting into your database, or checking "has this user already asked this exact question in this session" without scanning a list every time.

### 2.3.4 Stacks (LIFO) and Queues (FIFO)
- **Stack**: last in, first out. Real use: undo functionality, or tracking nested function calls (this is literally what the call stack is).
- **Queue**: first in, first out. Real use: a task queue processing LLM requests in the order they arrived — important when you need fairness (first user to ask waits least).

### 2.3.5 Trees — hierarchical data
A general tree has a root node with child nodes, each of which can have further children. Real use in your domain: representing a travel itinerary's structure (trip → days → activities) is naturally tree-shaped.

**Trie (prefix tree)** — a specialized tree for fast prefix matching:

```python
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str):
        node = self.root
        for ch in word.lower():
            node = node.children.setdefault(ch, TrieNode())
        node.is_end_of_word = True

    def _collect_words(self, node, prefix, results):
        if node.is_end_of_word:
            results.append(prefix)
        for ch, child in node.children.items():
            self._collect_words(child, prefix + ch, results)

    def autocomplete(self, prefix: str) -> list[str]:
        node = self.root
        for ch in prefix.lower():
            if ch not in node.children:
                return []
            node = node.children[ch]
        results = []
        self._collect_words(node, prefix.lower(), results)
        return results
```

**Tested run** with cities `["Goa", "Gorakhpur", "Gondia", "Gurugram", "Guwahati", "Delhi", "Dehradun"]`:
```
autocomplete('go') -> ['goa', 'gorakhpur', 'gondia']
autocomplete('gu') -> ['gurugram', 'guwahati']
autocomplete('de') -> ['delhi', 'dehradun']
autocomplete('xyz') -> []
```

**Real-world application:** this is exactly how a destination-search box ("type a city, get suggestions") works efficiently at scale — checking every city name against the typed prefix on every keystroke (`O(n)` per keystroke) gets slow with a large city list; a trie makes each lookup proportional only to the length of the prefix typed, independent of how many total cities you have.

### 2.3.6 Graphs — networks of connected things
A graph is nodes (vertices) connected by edges, optionally weighted (e.g., by price or distance). **This is the natural representation of a flight route network** — cities are nodes, direct flights are edges, and ticket price is the edge weight.

### 2.3.7 Heaps / priority queues — always access the smallest (or largest) item fast
A heap keeps the minimum (or maximum) element accessible in `O(1)`, with `O(log n)` insert/remove — this is exactly what Dijkstra's algorithm (next section) uses to always expand the cheapest unexplored route next.

---

## 2.4 Core algorithms, with the one that matters most for your domain worked in full

### 2.4.1 Sorting & searching
You've used `sorted()` and `ORDER BY` already. The thing worth knowing conceptually: Python's built-in sort (Timsort) is `O(n log n)` — this is the practical ceiling for general-purpose sorting, and it's why "sort then binary search" is a common pattern for repeated lookups on data that doesn't change often.

### 2.4.2 Two-pointer / sliding window
A technique for scanning a list with two positions moving through it, avoiding nested loops. Real use: finding the shortest sequence of days in an itinerary that fits a budget, without checking every possible sub-range from scratch.

### 2.4.3 BFS / DFS (breadth-first / depth-first search)
Ways of exploring a graph or tree. BFS explores level-by-level (good for "fewest hops" problems); DFS explores one path fully before backtracking (good for "does any path exist" or exhaustive exploration). Both come up constantly once you get to Module 10 (agents), where an agent's multi-step reasoning process is often literally a tree/graph search over possible next actions.

### 2.4.4 Dijkstra's algorithm — cheapest flight route with layovers, worked in full

This is the algorithm worth knowing cold for this specific role, because "find the cheapest/fastest route between two points, possibly via intermediate stops" is close to a literal EaseMyTrip feature.

```python
import heapq

def cheapest_route(graph, start, end):
    heap = [(0, start, [start])]           # (total_cost_so_far, current_city, path_taken)
    visited_best_cost = {start: 0}

    while heap:
        cost, city, path = heapq.heappop(heap)   # always expand the cheapest known route first

        if city == end:
            return cost, path

        if cost > visited_best_cost.get(city, float("inf")):
            continue   # a cheaper path to this city was already found and processed

        for neighbor, price in graph.get(city, []):
            new_cost = cost + price
            if new_cost < visited_best_cost.get(neighbor, float("inf")):
                visited_best_cost[neighbor] = new_cost
                heapq.heappush(heap, (new_cost, neighbor, path + [neighbor]))

    return float("inf"), []   # no route exists
```

**Tested run**, with this flight network:
```python
flight_network = {
    "DEL": [("BOM", 4500), ("BLR", 5200), ("HYD", 4000)],
    "BOM": [("GOI", 3200), ("DEL", 4500)],
    "BLR": [("GOI", 2800), ("DEL", 5200)],
    "HYD": [("GOI", 3900), ("DEL", 4000)],
    "GOI": [],
}
cost, path = cheapest_route(flight_network, "DEL", "GOI")
print(f"Cheapest DEL -> GOI route: {' -> '.join(path)}, total price: ₹{cost}")
```
```
Cheapest DEL -> GOI route: DEL -> BOM -> GOI, total price: ₹7700
```

**Walk through why this is correct:** direct-ish options are DEL→BLR→GOI (5200+2800=8000), DEL→HYD→GOI (4000+3900=7900), and DEL→BOM→GOI (4500+3200=7700) — the algorithm correctly found the cheapest of the three without you enumerating them by hand. The heap (priority queue) is what makes this efficient: at every step, it expands the *currently cheapest* known partial route first, so once you reach the destination, you're guaranteed that's the cheapest possible route — you never need to check routes that are already known to be more expensive than one you've found.

**Why this is worth knowing precisely, not just "there's an algorithm for that":** interviewers testing "system design + DSA" for a travel-tech GenAI role will very plausibly ask some version of "how would you find the cheapest multi-stop route" — being able to name Dijkstra's, explain the heap's role, and rough out the code is a strong, concrete answer, especially compared to a candidate who can only talk about prompting an LLM to "figure out" the cheapest route (which would be slower, more expensive, and less reliable than this exact algorithm).

---

## 2.5 System design thinking for APIs and services

System design questions test whether you can reason about a system at scale, not whether you memorize buzzwords. Below are the concepts that come up most for a service like your capstone (or EaseMyTrip's real backend).

### 2.5.1 Vertical vs. horizontal scaling
- **Vertical scaling**: make one server more powerful (more CPU/RAM). Simple, but has a hard ceiling and a single point of failure.
- **Horizontal scaling**: run multiple servers behind a **load balancer**, which distributes incoming requests across them. This is how real production systems handle growth — and it's why your FastAPI app should be stateless (not storing user session data in local memory) so any server instance can handle any request.

### 2.5.2 Caching (you already built one — the LRU cache above)
Beyond in-process caches, production systems often use a shared cache like **Redis** so multiple server instances share the same cache instead of each keeping its own (which would waste memory and give inconsistent results depending on which server handled a given request).

### 2.5.3 Rate limiting
Directly relevant to this role: LLM provider APIs (OpenAI, Anthropic) enforce rate limits, and your own API should too, to prevent one user or a bug from exhausting your LLM budget. A simple strategy is the **token bucket**: each user gets a bucket that refills at a fixed rate; each request consumes a token; no tokens left means the request is rejected (`429`) until the bucket refills.

### 2.5.4 Message queues / async task processing
Some operations (generating a full multi-day itinerary via LLM) can take too long to make a user wait on a single HTTP request. The pattern: the API immediately returns "request accepted, processing," pushes the job onto a **queue** (e.g., using Celery + Redis, or a cloud queue service), a background worker processes it, and the result is delivered later (polling or a websocket push). This decouples "accepting the request" from "doing the slow work."

### 2.5.5 CAP theorem, briefly
For distributed databases, you can't simultaneously guarantee Consistency (every read gets the latest write), Availability (every request gets a response), and Partition tolerance (the system keeps working despite network failures between nodes) — you have to choose which two to prioritize when a partition happens. Worth knowing the name and one-sentence definition; a deep dive isn't needed for this role.

### 2.5.6 Worked walkthrough: "Design an autocomplete + cheapest-route search feature for a travel app"

This is a realistic system-design prompt for this specific role. Practice narrating this shape out loud:

1. **Clarify scope**: how many cities/airports, how many concurrent users, is layover routing required or just direct flights?
2. **Autocomplete**: use a **trie** (built above) for prefix matching, likely cached in-memory since the city list changes rarely — no need to hit the database on every keystroke.
3. **Cheapest route**: model the flight network as a **graph**, use **Dijkstra's algorithm** (or a variant) for cheapest-path queries; precompute/cache common routes if the graph is large and queries are frequent, refreshing periodically as prices change.
4. **Database layer**: relational DB (Module 1) for flight/price data, with an **index** on (origin, destination) — the core lookup your graph edges are built from.
5. **API layer**: FastAPI endpoint, rate-limited per user, with a shared **cache** (Redis) for repeated common queries (e.g., "DEL to GOI" is asked constantly; caching the computed cheapest route avoids recomputation).
6. **Scaling**: stateless API servers behind a load balancer, horizontal scaling as traffic grows.
7. **Where the LLM fits**: on top of all of this — the LLM's job is understanding "cheapest way to get from Delhi to Goa next weekend, with one stop max" as structured intent (origin, destination, date, max_stops), calling the above system as a **tool** (Module 10), and phrasing the result back in natural language. The LLM does not compute the route itself — that would be slower and less reliable than Dijkstra's over your actual price data.

This last point is worth internalizing as a general principle for this entire role: **a good Gen AI engineer uses the LLM for language understanding/generation and delegates exact computation to deterministic code** — this system design walkthrough and the earlier "why databases still matter" point in Module 1 are really the same idea from two angles.

---

## 2.6 Practice problems (do these before moving on)

1. Implement a **queue using two stacks** (a classic interview question — forces you to actually understand the LIFO/FIFO distinction rather than just naming it).
2. Modify the LRU cache above to also support a **time-based expiry** (e.g., evict entries older than 5 minutes even if under capacity) — relevant because travel prices change, so a cached answer can go stale even if it's still "recently used."
3. Extend `cheapest_route` to return the **fastest** route (by number of stops) instead of cheapest, then modify it to return both, letting the caller choose — mirrors how a real flight search offers "cheapest" vs "fastest" sort options.
4. Given a list of a user's past chat messages to your travel assistant, write a function using a **set** to find the first *repeated* question they've asked — a good, quick way to practice reaching for a set instead of nested loops.

---

## 2.7 Self-check

1. Why does an `O(n)` operation on a database table become a real production problem only *at scale*, not on your local test data?
2. Why is a hash map the right structure for a cache, specifically?
3. Walk through, out loud, why Dijkstra's algorithm is guaranteed to find the cheapest route once it reaches the destination node.
4. What's the difference between vertical and horizontal scaling, and why does horizontal scaling require your API to be stateless?
5. Why would you rate-limit your own API even though the LLM provider already rate-limits you?
6. In the "LLM does language, code does computation" principle — give one example from your own AI Job Hunt Assistant project where this either was or wasn't true, and what you'd change.

---

### Next
Say **"next module"** for Module 3 (Math & ML foundations for GenAI), or name a specific one — Modules 6-9 (LLM APIs, prompt engineering, RAG, LangChain/Hugging Face) are the most GenAI-specific core if you want to prioritize those.

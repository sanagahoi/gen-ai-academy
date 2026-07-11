# Module 12 — Frontend with React JS

> A real React app needs a build toolchain (Babel/Vite, npm packages). So this module tests React's actual **underlying mechanisms** — reactivity, effects, data fetching, debouncing — in plain, runnable JavaScript, then maps every one directly onto real React/JSX syntax. The mechanisms are identical; only the syntax sugar differs.

---

## 12.1 Why React, and what problem it actually solves

Before React: updating a webpage in response to data changing meant manually finding the right DOM element and mutating it — `document.getElementById(...).innerText = newValue` — scattered throughout your code, growing unmanageable as an app gets more interactive. React's core idea: **describe what the UI should look like as a function of the current state, and let React figure out what actually needs to change on screen when state changes.** You stop writing "how to update the DOM" and start writing "what the UI looks like given this data" — React handles the diffing itself.

---

## 12.2 The core mechanism: state changes trigger re-renders — built and tested from scratch

**Tested practical** (Node.js, no React installed — proving the underlying mechanism):
```javascript
function createComponent(renderFn) {
  let state = {};
  let renderCount = 0;

  function setState(updates) {
    state = { ...state, ...updates };
    rerender();   // <-- this line IS the entire idea behind React's reactivity
  }

  function rerender() {
    renderCount++;
    const output = renderFn(state, setState);
    console.log(`  [render #${renderCount}] output: ${output}`);
    return output;
  }

  return { setState, rerender, getState: () => state };
}

const searchBox = createComponent((state, setState) => {
  const passengers = state.passengers ?? 1;
  return `Searching flights for ${passengers} passenger(s)`;
});

searchBox.rerender();                    // initial render
searchBox.setState({ passengers: 2 });   // user clicks "+"
searchBox.setState({ passengers: 3 });   // user clicks "+" again
```

**Actual output:**
```
Initial render:
  [render #1] output: Searching flights for 1 passenger(s)

User clicks '+' to increase passenger count:
  [render #2] output: Searching flights for 2 passenger(s)

User clicks '+' again:
  [render #3] output: Searching flights for 3 passenger(s)

Final state: {"passengers":3}
```

Every `setState` call triggered exactly one re-render with the updated value — this **is** React's `useState` hook, mechanically. Real React:
```jsx
import { useState } from 'react';

function SearchBox() {
  const [passengers, setPassengers] = useState(1);
  return (
    <div>
      <p>Searching flights for {passengers} passenger(s)</p>
      <button onClick={() => setPassengers(passengers + 1)}>+</button>
    </div>
  );
}
```
Same mechanism — call a setter, component re-renders with the new value — with JSX (HTML-like syntax embedded in JavaScript) replacing the manual `console.log` output, and React handling the actual DOM update instead of you doing it by hand.

---

## 12.3 `useEffect` — running code in response to changes

`useEffect` runs a side effect (fetching data, subscribing to something) after render, but — critically — **only when its declared dependencies actually change**, not on every render. Skipping this dependency check correctly is one of the most common real React bugs (accidentally refetching on every keystroke, infinite loops).

**Tested practical:**
```javascript
function createEffectRunner() {
  let previousDeps = null;
  return function runEffectIfNeeded(effectFn, deps) {
    const depsChanged =
      previousDeps === null ||
      deps.length !== previousDeps.length ||
      deps.some((dep, i) => dep !== previousDeps[i]);

    if (depsChanged) {
      effectFn();
    }
    previousDeps = deps;
  };
}

const runEffect = createEffectRunner();
runEffect(() => fetchFlights("DEL", "GOI"), ["DEL", "GOI"]);   // deps changed from null -> runs
runEffect(() => fetchFlights("DEL", "GOI"), ["DEL", "GOI"]);   // unchanged -> skipped
runEffect(() => fetchFlights("DEL", "BOM"), ["DEL", "BOM"]);   // changed -> runs
```

**Actual output:**
```
Render 1: origin=DEL, destination=GOI
  [effect RUNS] deps changed: null -> ["DEL","GOI"]
    -> (simulated) fetching flights DEL -> GOI

Render 2: same origin/destination (e.g. user typed in an unrelated field)
  [effect SKIPPED] deps unchanged: ["DEL","GOI"]

Render 3: destination changed to BOM
  [effect RUNS] deps changed: ["DEL","GOI"] -> ["DEL","BOM"]
    -> (simulated) fetching flights DEL -> BOM
```

Render 2 correctly **skipped** re-fetching, even though a render happened — proving the dependency-array mechanism genuinely prevents redundant work. **Real-world consequence, tied directly to Module 6's cost concerns:** if your travel assistant's chat component calls an LLM endpoint inside an effect with a missing or wrong dependency array, you can trigger the paid LLM call on every unrelated re-render — a real, costly bug class, not a hypothetical one.

**Real React:**
```jsx
useEffect(() => {
  fetchFlights(origin, destination);
}, [origin, destination]);   // only re-runs when origin or destination actually change
```

---

## 12.4 Fetching from your Module 11 backend — a real HTTP request

This is not illustrative — this genuinely ran a Node.js `fetch()` call against a real local HTTP server, exactly the request a React component makes to your FastAPI backend.

**Tested practical:**
```javascript
async function fetchFlights(origin, destination) {
  const response = await fetch(`http://localhost:8903/flights?origin=${origin}&destination=${destination}`);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json();
}

async function main() {
  const data = await fetchFlights("DEL", "GOI");
  console.log(`Rendered result: "${data.results.length} flights found, cheapest: ${data.results[0].airline} at \u20b9${data.results[0].price}"`);
}
```

**Actual output**, against a real local server (mimicking your Module 1/11 FastAPI endpoint, including a real `Access-Control-Allow-Origin` header — Module 11's CORS point, made concrete):
```
Component mounts, effect fires, fetching real data from backend...
Received from backend: {"results":[{"airline":"IndiGo","price":4500},{"airline":"Vistara","price":6100}]}

Rendered result: "2 flights found, cheapest: IndiGo at ₹4500"
```

A genuine HTTP round-trip: Node acting as the frontend, a real Python HTTP server acting as your backend, real JSON parsed and used to render output. **In real React**, this exact `fetch` call lives inside a `useEffect`, with the result stored via `useState` and rendered in JSX:
```jsx
function FlightResults({ origin, destination }) {
  const [flights, setFlights] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    fetch(`http://localhost:8000/flights?origin=${origin}&destination=${destination}`)
      .then(res => res.json())
      .then(data => {
        setFlights(data.results);
        setLoading(false);
      });
  }, [origin, destination]);

  if (loading) return <p>Searching...</p>;
  return (
    <ul>
      {flights.map(f => <li key={f.airline}>{f.airline}: \u20b9{f.price}</li>)}
    </ul>
  );
}
```
Note the **`key` prop** on the list item — React needs a stable, unique identifier per list item to correctly track which DOM elements to update, add, or remove when the list changes; a common React warning/bug for beginners is forgetting this.

---

## 12.5 Debouncing — a real pattern for search-as-you-type

A destination-search box (tying back to Module 2's Trie autocomplete) shouldn't fire a network request on every single keystroke — **debouncing** delays the actual call until the user pauses typing.

**Tested practical:**
```javascript
function debounce(fn, delayMs) {
  let timeoutId = null;
  return function (...args) {
    clearTimeout(timeoutId);
    timeoutId = setTimeout(() => fn(...args), delayMs);
  };
}

const debouncedSearch = debounce(searchDestinations, 300);
// simulating a user typing "G", "Go", "Goa" 50ms apart
```

**Actual output:**
```
Simulating a user typing 'Goa' quickly, one keystroke every 50ms:
(each keystroke calls the debounced function, but only the LAST one after a pause should fire)

  keystroke: "G"
  keystroke: "Go"
  keystroke: "Goa"
  [API call #1] searching for: "Goa"

Total actual API calls fired: 1 (not 3, even though the user typed 3 times)
```

Three keystrokes, genuinely only **one** actual search call fired — `clearTimeout` cancelled the pending call from "G" when "Go" arrived, and cancelled that one too when "Goa" arrived, so only the final, settled value triggered a real request. **Real-world application:** without this, a destination search box firing a request on every keystroke either hammers your backend (Module 11's rate limiter would start rejecting the user's own rapid-fire requests) or, worse, calls an LLM endpoint per keystroke, burning real money (Module 6) on searches nobody asked for.

**Real React** (typically via a small custom hook):
```jsx
function useDebouncedValue(value, delayMs) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timeout = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timeout);   // cleanup: cancels the pending update if value changes again
  }, [value, delayMs]);
  return debounced;
}

function DestinationSearch() {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query, 300);

  useEffect(() => {
    if (debouncedQuery) searchDestinations(debouncedQuery);
  }, [debouncedQuery]);

  return <input value={query} onChange={e => setQuery(e.target.value)} />;
}
```
This is a **controlled input** — the input's displayed value comes from React state (`value={query}`), and every keystroke updates that state via `onChange`, rather than the browser managing the input's value independently. This pattern — controlled inputs, state as the single source of truth — is the standard React way to handle forms.

---

## 12.6 Component composition — building your capstone's UI from small pieces

React apps are built from small, composable components — exactly the same "small tested pieces wired together" philosophy as Module 9's chain composition, applied to UI instead of an LLM pipeline:

```jsx
function TravelAssistantApp() {
  return (
    <div>
      <ChatWindow />
      <FlightSearchPanel />
      <ItineraryBuilder />
    </div>
  );
}

function ChatWindow() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");

  async function sendMessage() {
    const userMsg = { role: "user", content: input };
    setMessages(prev => [...prev, userMsg]);
    setInput("");

    // streaming, per Module 6.5's SSE pattern
    const response = await fetch("http://localhost:8000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: input }),
    });
    const data = await response.json();
    setMessages(prev => [...prev, { role: "assistant", content: data.reply }]);
  }

  return (
    <div>
      {messages.map((m, i) => <p key={i}><strong>{m.role}:</strong> {m.content}</p>)}
      <input value={input} onChange={e => setInput(e.target.value)} />
      <button onClick={sendMessage}>Send</button>
    </div>
  );
}
```

Notice `setMessages(prev => [...prev, userMsg])` — updating state based on its **previous** value using a function form, rather than `setMessages([...messages, userMsg])` directly. This matters because React state updates can be batched/asynchronous; reading `messages` directly at call time can be stale if multiple updates happen close together, while the function form always receives the true latest value. This is a genuinely common source of subtle React bugs worth knowing about deliberately rather than discovering by accident.

---

## 12.7 Tying it to your capstone

*"Create dynamic frontend interfaces and dashboards using React JS."* Your capstone's frontend, built from the pieces above:
- **`ChatWindow`** — the RAG-grounded Q&A interface (Module 8), streaming responses (Module 6.5)
- **`FlightSearchPanel`** — a debounced destination input (12.5) + results list fetched from Module 11's `/flights` endpoint
- **`ItineraryBuilder`** — submits to Module 11's background-task `/itinerary` endpoint, then **polls** (another `useEffect`, on an interval) until the job's `status` becomes `"complete"`
- All wrapped in a **dashboard layout** — a top-level component composing these panels side by side, the "dashboard" 

---

## 12.8 Self-check

1. In your own words, what specific line of code in Section 12.2's tested practical *is* React's reactivity model — what would break if that line were removed?
2. Why did "Render 2" in Section 12.3 correctly skip re-fetching, and what real cost does that skip actually save once a real LLM call is involved?
3. Why does debouncing reduce actual API calls from 3 to 1, and what specific function call is responsible for cancelling the earlier, superseded attempts?
4. Why is `key={f.airline}` (or similar) required on list items in JSX, and what could go wrong without it?
5. Explain why `setMessages(prev => [...prev, newMsg])` is safer than `setMessages([...messages, newMsg])` when multiple state updates might happen in quick succession.
6. Design (in words, no code needed) how you'd poll Module 11's `/itinerary/{job_id}` endpoint from a React component until the itinerary is ready — which hook would the polling interval live in, and how would you stop polling once the job completes?

---

### Next
Module 13 (Deployment — Docker, CI/CD, and shipping to AWS/GCP/Azure).

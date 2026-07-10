# Module 1 — Foundations: Python for AI Engineering, Databases & SQL, REST APIs

> Maps to JD requirements: Python proficiency, FastAPI/Django backend services, REST APIs, data structure fundamentals.
> You already know Python and SQL from your Data Scientist background — this module doesn't re-teach syntax you have, it fills the specific gaps between "knows Python" and "builds production backend services that serve LLM applications," which is a different skill.

---

## 1.1 Why this module matters before touching any LLM

Every GenAI application you'll ever ship has the same skeleton, regardless of how impressive the model behind it is:

```
User → Frontend (React) → Backend API (FastAPI/Django) → [LLM call / RAG / DB query] → Response → Frontend
```

The LLM is one box in that diagram. The rest — the API layer, the database, the request/response handling — is classic software engineering, and it's usually where production GenAI systems actually break (timeouts, bad error handling, N+1 queries, unvalidated input) rather than in the model itself. EaseMyTrip's JD lists FastAPI/Django, REST APIs, and SQL right alongside LLMs for exactly this reason: they need someone who can build the whole pipe, not just prompt a chatbot in a notebook.

---

## 1.2 Python for AI/backend engineering — the parts that matter here

You know Python. This section focuses on the idioms that show up constantly in AI-backend code and are easy to under-practice if your prior work was more notebook/data-science-flavored than service-flavored.

### 1.2.1 Type hints and why FastAPI is built around them

```python
def get_flight_price(origin: str, destination: str, passengers: int = 1) -> float:
    ...
```

**Why this matters for you specifically:** FastAPI uses Python type hints to auto-generate request validation, API documentation, and error messages — for free. If you write:

```python
from pydantic import BaseModel

class FlightSearchRequest(BaseModel):
    origin: str
    destination: str
    departure_date: str
    passengers: int = 1
```

FastAPI will automatically reject a request that sends `passengers: "two"` (a string instead of an int) with a clear 422 error, without you writing a single line of validation code. This is the single biggest productivity difference between "Python scripting" and "Python backend engineering with FastAPI" — you describe the *shape* of data once, and get validation, docs, and IDE autocomplete from that one description.

**Real-world application:** In your travel assistant, every LLM-facing endpoint takes user input (destination, dates, budget). Malformed input reaching an LLM prompt either wastes an API call (cost) or produces garbage output. Type-validated request models catch this before it ever reaches the model.

### 1.2.2 `async`/`await` — the concept you cannot skip for FastAPI

Regular ("synchronous") Python code runs one instruction at a time — if your code calls an LLM API and waits 3 seconds for a response, your entire program is frozen for those 3 seconds, unable to serve any other request.

```python
# Synchronous — blocks everything else while waiting
import time
def call_llm_sync():
    time.sleep(3)  # simulating waiting on a network call
    return "response"

# Asynchronous — frees up the program to do other work while waiting
import asyncio
async def call_llm_async():
    await asyncio.sleep(3)  # yields control back to the event loop while waiting
    return "response"
```

**What `await` actually does:** it tells Python "pause this function here, go let something else run, and come back when this is ready." A single Python process can then have hundreds of these "waiting for a network response" functions in flight simultaneously, because none of them are burning CPU while waiting — they're just parked, waiting for a signal.

**Why this matters specifically for GenAI backends:** an LLM API call is *exactly* the kind of operation this helps with — you send a request, wait 1-10 seconds for a response, and during that wait your server can handle other users' requests. A synchronous FastAPI app under real traffic (say, 50 concurrent users asking your travel assistant questions) would serialize all those LLM calls one after another; an async app can have 50 calls in flight at once, each just waiting on the network.

```python
from fastapi import FastAPI
import httpx

app = FastAPI()

@app.get("/ask")
async def ask_assistant(question: str):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.example-llm-provider.com/v1/chat",
            json={"question": question},
            timeout=30.0,
        )
    return response.json()
```

Note `httpx` (not `requests`) here — `requests` is synchronous-only; `httpx` supports both sync and async, which is why it's become the standard HTTP client for async FastAPI apps calling external APIs (like OpenAI/Anthropic).

### 1.2.3 Pydantic models — the data contract layer

You'll use these constantly for both API requests/responses and for constraining LLM output (Module 7 covers the LLM-output side).

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import date

class ItineraryRequest(BaseModel):
    destination: str
    days: int = Field(gt=0, le=30, description="Trip length in days, 1-30")
    budget_inr: Optional[float] = None
    travel_date: Optional[date] = None

class ItineraryDay(BaseModel):
    day_number: int
    activities: list[str]
    estimated_cost_inr: float

class ItineraryResponse(BaseModel):
    destination: str
    total_days: int
    days: list[ItineraryDay]
```

`Field(gt=0, le=30, ...)` adds validation constraints declaratively — no manual `if days <= 0: raise ...` scattered through your code. This is worth internalizing well because Module 7 (structured LLM output) reuses this exact pattern to force an LLM's response into a validated shape.

### 1.2.4 Decorators (you'll see these everywhere in FastAPI/Django)

```python
@app.get("/flights/{flight_id}")
async def get_flight(flight_id: int):
    ...
```

`@app.get(...)` is a decorator — a function that wraps another function to add behavior (here: "register this function to handle GET requests to this URL path") without you writing that registration logic yourself. You don't need to write your own decorators often for this role, but you need to be comfortable that `@something` above a function is modifying/registering that function, since virtually every FastAPI/Django route is defined this way.

### 1.2.5 Context managers (`with` statements) — resource safety

```python
# Database connection
with sqlite3.connect("travel.db") as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM flights")
    results = cursor.fetchall()
# connection automatically closed here, even if an error occurred above
```

**Real-world application:** database connections, file handles, and API client sessions should always be released even if your code crashes mid-operation — `with` guarantees cleanup happens. Forgetting this is a classic cause of "too many open connections" production errors.

### 1.2.6 Virtual environments & dependency management

Every Python project should isolate its dependencies so one project's package versions don't conflict with another's:

```bash
python -m venv venv                 # create an isolated environment
source venv/bin/activate            # activate it (Linux/Mac)
# venv\Scripts\activate              # activate it (Windows)
pip install fastapi uvicorn httpx pydantic
pip freeze > requirements.txt       # snapshot exact versions for reproducibility
```

Anyone else (or any deployment pipeline) can then recreate your exact environment with `pip install -r requirements.txt`. This matters a lot once you get to Module 13 (Docker/CI-CD) — your Dockerfile will literally run this command to build a reproducible container.

---

## 1.3 Databases & SQL — deepening what you already have

You already know SQL from your Loan Eligibility project. This section reinforces it with travel-domain examples and adds the pieces (window functions, indexing, joins at depth) that come up in system-design-style interview questions and in building the flight-search feature of your capstone.

### 1.3.1 Why relational databases, still, in the age of LLMs

A common beginner mistake is thinking "GenAI replaces databases." It doesn't — LLMs are bad at doing exact, reliable arithmetic and lookups over large structured datasets (e.g., "find the cheapest flight" over 2 million rows), and calling an LLM to do that is slow, expensive, and unreliable compared to a SQL query that returns an exact, correct answer in milliseconds. In a real GenAI travel app, the LLM's job is to *understand the user's intent* and *explain results in natural language* — the actual flight/price lookup still goes through a proper database. This pattern (LLM for language, database for facts) is the core idea behind both RAG (Module 8) and "text-to-SQL" agents (Module 10).

### 1.3.2 The relational model, briefly

A relational database organizes data into **tables** (rows and columns), where relationships between tables are expressed via **keys**:
- **Primary key**: uniquely identifies a row in a table (e.g., `flight_id`)
- **Foreign key**: a column in one table that references a primary key in another, expressing a relationship (e.g., a `bookings` table has a `flight_id` column referencing `flights.id`)

```
flights                    bookings
--------                   --------
id (PK)                    id (PK)
origin                     flight_id (FK -> flights.id)
destination                user_id (FK -> users.id)
airline                    seats_booked
price                      booking_date
departure_date
```

This structure avoids duplicating flight details in every booking row — you store flight info once, and reference it by ID. This is called **normalization**, and it's why you don't see the airline's full name and price copy-pasted into every single booking record.

### 1.3.3 SQL, from basics to the parts you'll actually be tested on

**Basic filtering and sorting:**
```sql
SELECT airline, price
FROM flights
WHERE origin = 'DEL' AND destination = 'BOM'
ORDER BY price ASC
LIMIT 5;
```

**Joins** — combining data across tables (this is the part worth over-practicing, since it's the most common interview trip-up):

```sql
-- INNER JOIN: only rows that match in both tables
SELECT b.id, f.airline, f.origin, f.destination, b.seats_booked
FROM bookings b
INNER JOIN flights f ON b.flight_id = f.id;

-- LEFT JOIN: all rows from the left table, matched data from the right where it exists (NULL otherwise)
-- Real use: "show all flights, including ones with zero bookings"
SELECT f.id, f.airline, COUNT(b.id) AS total_bookings
FROM flights f
LEFT JOIN bookings b ON f.id = b.flight_id
GROUP BY f.id, f.airline;
```

The difference matters in practice: an `INNER JOIN` would silently drop flights with no bookings from the report above; `LEFT JOIN` keeps them (showing 0). This exact mistake — using the wrong join type and silently losing rows — is one of the most common real-world data bugs.

**Aggregate functions & GROUP BY:**
```sql
-- Average price per airline
SELECT airline, AVG(price) AS avg_price, COUNT(*) AS num_flights
FROM flights
GROUP BY airline
ORDER BY avg_price ASC;
```

**Window functions** — these compute a value across a set of rows *related to* the current row, without collapsing rows the way GROUP BY does (a frequent gap even for people who know basic SQL well):

```sql
-- Rank flights by price within each route, without losing individual flight rows
SELECT
    origin, destination, airline, price,
    RANK() OVER (PARTITION BY origin, destination ORDER BY price ASC) AS price_rank
FROM flights;
```

`PARTITION BY` resets the ranking for each origin-destination pair — so you get "1st, 2nd, 3rd cheapest" *per route*, all in one query, instead of writing a separate query per route or losing per-flight detail like GROUP BY would.

**Subqueries:**
```sql
-- Flights priced below the average price for their route
SELECT *
FROM flights f1
WHERE price < (
    SELECT AVG(price) FROM flights f2
    WHERE f2.origin = f1.origin AND f2.destination = f1.destination
);
```

**Indexing** (system-design-relevant, often asked about even in GenAI interviews since it signals real engineering understanding):
```sql
CREATE INDEX idx_flights_route ON flights(origin, destination);
```
An index is a separate, sorted data structure (typically a B-tree) that lets the database find matching rows without scanning every row in the table — the difference between an `O(n)` full table scan and an `O(log n)` lookup. **Real-world application:** without an index on `(origin, destination)`, a flight search over millions of rows scans the entire table on every search; with it, lookups stay fast as the table grows. The tradeoff: indexes speed up reads but slow down writes slightly (each insert must also update the index) and use extra storage — so you index columns you filter/join on often, not every column.

### 1.3.4 NoSQL and a preview of vector databases

Relational databases assume a fixed schema and are built for exact-match/range queries. Two other categories you should know exist:

- **Document/NoSQL databases** (MongoDB, etc.): store flexible, JSON-like documents without a rigid schema — useful when different records naturally have different shapes (e.g., varied hotel amenity data).
- **Vector databases** (FAISS, Chroma, Pinecone): store embeddings (dense vectors) and are optimized for *similarity* search rather than exact match — "find documents semantically similar to this query" instead of "find rows where column = value." This is the backbone of RAG, and gets a full deep-dive in Module 8. Mentioning it now because the mental model — "different databases are optimized for different query patterns" — matters more than any one specific technology.

### 1.3.5 Practical: build and query a flights database

This is tested, working code — run it yourself to confirm the environment is set up correctly before moving on.

```python
# db_practical.py
import sqlite3

conn = sqlite3.connect("travel.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS flights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    origin TEXT NOT NULL,
    destination TEXT NOT NULL,
    airline TEXT NOT NULL,
    price REAL NOT NULL,
    departure_date TEXT NOT NULL
)
""")

sample_flights = [
    ("DEL", "BOM", "IndiGo", 4500.0, "2026-08-10"),
    ("DEL", "BLR", "Air India", 5200.0, "2026-08-10"),
    ("BOM", "GOI", "SpiceJet", 3200.0, "2026-08-12"),
    ("DEL", "BOM", "Vistara", 6100.0, "2026-08-10"),
]
cur.executemany(
    "INSERT INTO flights (origin, destination, airline, price, departure_date) VALUES (?, ?, ?, ?, ?)",
    sample_flights
)
conn.commit()

cur.execute("""
    SELECT airline, price FROM flights
    WHERE origin = ? AND destination = ? AND departure_date = ?
    ORDER BY price ASC
""", ("DEL", "BOM", "2026-08-10"))

print("Cheapest DEL -> BOM flights on 2026-08-10:")
for airline, price in cur.fetchall():
    print(f"  {airline}: ₹{price}")

conn.close()
```

**Note the `?` placeholders** in the query rather than directly inserting `origin` into the SQL string with an f-string. This is not a style preference — building SQL by string-concatenating user input is exactly how **SQL injection** vulnerabilities happen (a user types `'; DROP TABLE flights; --` as a search term and it becomes part of your query). Parameterized queries (`?` placeholders, values passed separately) are handled safely by the database driver regardless of what the input contains. This is a real, common production security bug — always parameterize.

**Try it yourself:** run this file (`python db_practical.py`), then modify it to add a `hotels` table with a foreign key relationship to a `cities` table, and write a query joining them. That exercise — designing your own schema and writing the join — is what actually cements this, more than reading the example.

---

## 1.4 APIs & REST — the connective tissue of every GenAI app

### 1.4.1 What an API actually is

An API (Application Programming Interface) is a defined contract that lets one piece of software request functionality or data from another, without needing to know how the other side is implemented internally. When your React frontend needs flight data, it doesn't query your SQLite database directly — it calls your FastAPI backend's API, which queries the database and returns a defined response shape. This separation is what lets your frontend, backend, and database evolve independently.

### 1.4.2 REST, concretely

REST (Representational State Transfer) is a set of conventions for designing APIs around **resources** (nouns, like `flights`, `bookings`) manipulated via standard **HTTP methods** (verbs):

| Method | Meaning | Example |
|---|---|---|
| `GET` | Retrieve data, no side effects | `GET /flights?origin=DEL&destination=BOM` |
| `POST` | Create a new resource | `POST /bookings` with a JSON body |
| `PUT` | Replace a resource entirely | `PUT /bookings/42` |
| `PATCH` | Partially update a resource | `PATCH /bookings/42` (just change seat count) |
| `DELETE` | Remove a resource | `DELETE /bookings/42` |

**HTTP status codes** — these are how the server communicates outcome, and interviewers will absolutely check you know the common ones:

| Code | Meaning | Real example |
|---|---|---|
| `200 OK` | Success | Flight search returned results |
| `201 Created` | Resource created successfully | New booking created |
| `400 Bad Request` | Client sent invalid data | Missing required field in request |
| `401 Unauthorized` | Missing/invalid authentication | No API key provided |
| `403 Forbidden` | Authenticated but not allowed | Valid user, but not allowed to cancel someone else's booking |
| `404 Not Found` | Resource doesn't exist | Booking ID doesn't exist |
| `422 Unprocessable Entity` | Data is well-formed but semantically invalid | FastAPI's default for failed Pydantic validation |
| `429 Too Many Requests` | Rate limited | You'll see this constantly calling OpenAI/Anthropic APIs at scale |
| `500 Internal Server Error` | Something broke on the server | Unhandled exception in your code |
| `503 Service Unavailable` | Server temporarily can't handle the request | LLM provider's API is down |

**Real-world application specific to this role:** when you call the OpenAI or Anthropic API and it returns `429`, your code needs to catch that specifically and retry with backoff — not treat it the same as a `500`. Production LLM applications live and die by how well they handle exactly these status codes from the model provider's API.

### 1.4.3 Request anatomy: path params, query params, body, headers

```
POST /flights/{flight_id}/bookings?notify=true
Headers: Authorization: Bearer sk-abc123..., Content-Type: application/json
Body: {"passenger_name": "Sapna Gupta", "seats": 2}
```

- **Path parameter**: `{flight_id}` — identifies *which* resource
- **Query parameter**: `?notify=true` — modifies *how* the request is processed (optional, often used for filtering/pagination)
- **Header**: metadata about the request — `Authorization` for auth credentials, `Content-Type` telling the server how to parse the body
- **Body**: the actual data payload, almost always JSON in modern APIs

### 1.4.4 Authentication patterns you'll actually use

- **API key**: a single secret string sent in a header (`Authorization: Bearer sk-...` or a custom header) — this is exactly how you'll authenticate to OpenAI/Anthropic/Mistral APIs in Module 6.
- **OAuth2**: a more involved flow (used for "Sign in with Google," etc.) where a user grants your app limited access to their account on another service, resulting in an access token your app then uses. FastAPI has built-in support for OAuth2 password/bearer flows.

**Practical rule that matters a lot in real projects:** never hardcode API keys in source code. Use environment variables:

```python
import os
api_key = os.environ.get("OPENAI_API_KEY")
```
and keep actual keys in a `.env` file that's listed in `.gitignore` so it never gets pushed to GitHub. (You already have a public GitHub — this is worth double-checking on every project you push.)

### 1.4.5 Building a REST API with FastAPI

This is the practical centerpiece of the module — a working Flight Search API, the first real piece of your capstone project's backend.

```python
# main.py
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import sqlite3
from contextlib import contextmanager

app = FastAPI(title="EaseMyTrip-style Flight Search API")

DB_PATH = "travel.db"

@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # lets us access columns by name
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS flights (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            origin TEXT NOT NULL,
            destination TEXT NOT NULL,
            airline TEXT NOT NULL,
            price REAL NOT NULL,
            departure_date TEXT NOT NULL
        )
        """)
        existing = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
        if existing == 0:
            conn.executemany(
                "INSERT INTO flights (origin, destination, airline, price, departure_date) VALUES (?, ?, ?, ?, ?)",
                [
                    ("DEL", "BOM", "IndiGo", 4500.0, "2026-08-10"),
                    ("DEL", "BLR", "Air India", 5200.0, "2026-08-10"),
                    ("BOM", "GOI", "SpiceJet", 3200.0, "2026-08-12"),
                    ("DEL", "BOM", "Vistara", 6100.0, "2026-08-10"),
                ],
            )
        conn.commit()

init_db()

# --- Response model: defines the exact shape of data we return ---
class Flight(BaseModel):
    id: int
    origin: str
    destination: str
    airline: str
    price: float
    departure_date: str

class FlightCreate(BaseModel):
    origin: str
    destination: str
    airline: str
    price: float
    departure_date: str


@app.get("/flights", response_model=list[Flight])
def search_flights(
    origin: str = Query(..., min_length=3, max_length=3, description="3-letter airport code"),
    destination: str = Query(..., min_length=3, max_length=3),
    departure_date: str | None = None,
):
    with get_db() as conn:
        query = "SELECT * FROM flights WHERE origin = ? AND destination = ?"
        params = [origin.upper(), destination.upper()]
        if departure_date:
            query += " AND departure_date = ?"
            params.append(departure_date)
        query += " ORDER BY price ASC"
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


@app.get("/flights/{flight_id}", response_model=Flight)
def get_flight(flight_id: int):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM flights WHERE id = ?", (flight_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Flight {flight_id} not found")
        return dict(row)


@app.post("/flights", response_model=Flight, status_code=201)
def create_flight(flight: FlightCreate):
    with get_db() as conn:
        cursor = conn.execute(
            "INSERT INTO flights (origin, destination, airline, price, departure_date) VALUES (?, ?, ?, ?, ?)",
            (flight.origin.upper(), flight.destination.upper(), flight.airline, flight.price, flight.departure_date),
        )
        conn.commit()
        new_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM flights WHERE id = ?", (new_id,)).fetchone()
        return dict(row)


@app.delete("/flights/{flight_id}", status_code=204)
def delete_flight(flight_id: int):
    with get_db() as conn:
        result = conn.execute("DELETE FROM flights WHERE id = ?", (flight_id,))
        conn.commit()
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Flight {flight_id} not found")
    return None
```

```
# requirements.txt
fastapi
uvicorn[standard]
pydantic
```

**Run it:**
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open **`http://127.0.0.1:8000/docs`** in a browser — FastAPI auto-generates an interactive API explorer (Swagger UI) from your type hints and Pydantic models, where you can try every endpoint directly. This auto-documentation is a major reason FastAPI is preferred over Flask for API-heavy projects, and exactly why the JD names it specifically.

**Try each endpoint from `/docs`:**
1. `GET /flights?origin=DEL&destination=BOM` — should return IndiGo and Vistara, cheapest first
2. `GET /flights/1` — should return the IndiGo flight
3. `GET /flights/999` — should return a clean `404`, not a crash
4. `POST /flights` with a new flight body — should return `201` and the created flight
5. `DELETE /flights/1` — should return `204`, then confirm with `GET /flights/1` returning `404`

### 1.4.6 Calling a third-party API (the pattern you'll reuse for OpenAI/Anthropic in Module 6)

```python
import httpx
import os

async def get_weather_for_city(city: str) -> dict:
    api_key = os.environ.get("WEATHER_API_KEY")
    async with httpx.AsyncClient() as client:
        response = await client.get(
            "https://api.example-weather-service.com/v1/current",
            params={"city": city, "key": api_key},
            timeout=10.0,
        )
        response.raise_for_status()  # raises an exception on 4xx/5xx status codes
        return response.json()
```

`response.raise_for_status()` is worth internalizing as a habit — it turns a silent bad response into an actual Python exception you can catch and handle deliberately, rather than your code quietly working with `None` or an error dict as if it were valid data.

---

## 1.5 Self-check: can you explain these without looking back up?

Work through these honestly before moving to Module 2 — they're the kind of thing that gets asked directly in interviews:

1. Why does `async`/`await` matter specifically for an app that calls LLM APIs?
2. What's the difference between a `401` and a `403` response?
3. Why use parameterized queries (`?` placeholders) instead of building SQL strings with f-strings?
4. What's the difference between `INNER JOIN` and `LEFT JOIN`, with a concrete example of when the choice changes your result?
5. Why does FastAPI ask you to define Pydantic models instead of just reading raw JSON?
6. What does an index actually do at the data-structure level, and what's the tradeoff for adding one?
7. Why shouldn't you commit an API key to GitHub, and what's the standard way to avoid it?

If any of these feel shaky, that's the signal to re-read that subsection rather than move on — this module is the base every later one builds on.

---

## 1.6 What you've built so far

By the end of this module you have a working **Flight Search API** — a real FastAPI service, backed by a real (if small) SQL database, with proper request validation, error handling, and auto-generated docs. This is not a toy exercise: it's the literal backend skeleton your capstone travel assistant will extend in later modules — Module 8 will add a RAG endpoint for travel FAQs, Module 10 will add an agent that can call this same `/flights` endpoint as a tool, and Module 12 will build a React frontend that calls it.

---

### Next
Say **"next module"** or ask for a specific one (e.g. "teach me Module 3, math for GenAI" or jump straight to "Module 6, LLM APIs" if you want the GenAI-specific core sooner) and I'll build it with the same depth.

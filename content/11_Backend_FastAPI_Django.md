# Module 11 — Backend Engineering with FastAPI/Django (Deep Dive)

> *"Develop and maintain secure, scalable backend services using FastAPI or Django."* Module 1 built a working Flight Search API — request validation, error handling, auto-docs. This module adds the pieces that separate a working demo from a production-shaped service: real authentication, rate limiting, background processing for slow LLM calls, and the dependency-injection pattern that makes FastAPI code testable and composable. Every security-critical piece (JWT, password hashing) is tested with real, genuine cryptographic libraries that *are* available; the FastAPI-specific wiring is built as a tested minimal stand-in and mapped directly onto real FastAPI syntax.

---

## 11.1 Why authentication is non-negotiable for an LLM-backed API

Every endpoint that calls an LLM provider (Module 6) costs real money per request. An unauthenticated, unprotected endpoint is an open invitation for abuse — someone could script thousands of calls against your API and exhaust your OpenAI/Anthropic budget in minutes. Auth isn't just "protecting user data" here; it's a direct cost-control mechanism.

---

## 11.2 JWT authentication — real, tested, not simulated

A **JWT (JSON Web Token)** is a cryptographically signed string containing claims (user ID, expiry time, etc.) that the server can verify without a database lookup — the signature alone proves the token wasn't tampered with, and its expiry claim is checked automatically.

**Tested practical** (using PyJWT, a real, standard library — this ran real HMAC-SHA256 signing and verification):

```python
import jwt
import datetime

SECRET_KEY = "dev-secret-do-not-use-in-production"  # real apps: os.environ.get("JWT_SECRET")
ALGORITHM = "HS256"

def create_access_token(user_id: str, expires_minutes: int = 30) -> str:
    payload = {
        "sub": user_id,
        "iat": datetime.datetime.now(datetime.timezone.utc),
        "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=expires_minutes),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_access_token(token: str) -> dict:
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
```

**Actual output** — three real scenarios, all genuinely exercised:
```
Issued token: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJzY...

Decoded, valid token payload: {'sub': 'sapna_gupta_123', 'iat': 1783657375, 'exp': 1783659175}

Tampered token correctly REJECTED: InvalidSignatureError: Signature verification failed

Expired token correctly REJECTED: ExpiredSignatureError: Signature has expired
```

A genuinely tampered token (last 5 characters altered) was rejected by real signature verification — not a simulated check, an actual cryptographic mismatch caught by the library. An expired token was rejected by the library's own expiry check. **This is the real mechanism** behind every `Authorization: Bearer <token>` header your FastAPI backend will verify.

**In real FastAPI**, this wires in via a dependency (Section 11.5):
```python
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        payload = verify_access_token(credentials.credentials)
        return payload["sub"]
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

@app.get("/my-bookings")
def get_bookings(user_id: str = Depends(get_current_user)):
    return {"user_id": user_id, "bookings": [...]}
```

---

## 11.3 Password hashing — real, tested

**Never** store or compare plaintext passwords. Always hash with a per-user random **salt**, so identical passwords don't produce identical stored hashes (which would let an attacker with database access spot which users share a password) and precomputed "rainbow table" attacks don't work.

**Tested practical** (PBKDF2 via stdlib `hashlib` — the same underlying technique libraries like `passlib`/`bcrypt` wrap with a friendlier interface):
```python
import hashlib, secrets

def hash_password(password: str) -> tuple[str, str]:
    salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), iterations=200_000)
    return salt, pwd_hash.hex()

def verify_password(password: str, salt: str, stored_hash: str) -> bool:
    pwd_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), iterations=200_000)
    return secrets.compare_digest(pwd_hash.hex(), stored_hash)  # constant-time comparison
```

**Actual output:**
```
Salt:  517e8c67878d107f8b172ea5cfc5ba00
Hash:  64512a758ba44eaf0dc1d42bb368a181450f38a1...

Correct password: True
Wrong password:   False

Same password, different salt -> different hash: True
```

Two details worth internalizing: **(1)** `secrets.compare_digest` (not `==`) is used for comparison specifically to prevent **timing attacks** — a naive `==` comparison can leak information about how many leading characters matched based on how long the comparison took, letting an attacker guess a hash byte-by-byte; `compare_digest` takes constant time regardless of where a mismatch occurs. **(2)** `iterations=200_000` is deliberately expensive — this is intentional, to make brute-force password guessing computationally costly even if a database of hashes leaks; a fast hash function (like plain SHA-256 with no iteration) would be a real, serious security mistake here.

---

## 11.4 Rate limiting — real, tested, protecting your LLM budget

Module 6 covered handling `429` responses *from* an LLM provider. Your own API needs the same protection *for* your own endpoints, especially ones that call a paid LLM — otherwise a single user, a bug, or a scraper can exhaust your budget.

**Tested practical** — a token bucket, the standard rate-limiting algorithm:
```python
class TokenBucket:
    def __init__(self, capacity, refill_rate_per_sec):
        self.capacity = capacity
        self.tokens = capacity
        self.refill_rate = refill_rate_per_sec
        self.last_refill = time.monotonic()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    def allow_request(self) -> bool:
        self._refill()
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False
```

**Actual output** (bucket capacity 3, refilling at 2 tokens/second):
```
Rapid-fire 5 requests against a bucket of capacity 3:
  request 1: ALLOWED (tokens remaining: 2.00)
  request 2: ALLOWED (tokens remaining: 1.00)
  request 3: ALLOWED (tokens remaining: 0.00)
  request 4: 429 RATE LIMITED (tokens remaining: 0.00)
  request 5: 429 RATE LIMITED (tokens remaining: 0.00)

Waiting 1 second for the bucket to refill...
Request after waiting: ALLOWED
```

The 4th and 5th rapid requests were correctly rejected, and after waiting long enough for the refill rate to add a token back, the next request was correctly allowed again. **Real-world application:** give each authenticated user (identified via the JWT's `sub` claim from Section 11.2) their own bucket — in production this state would live in Redis (shared across server instances, Module 2's system design point about shared caches) rather than in a single process's memory.

In real FastAPI, this becomes **middleware** — code that runs on every request before it reaches your route handler:
```python
from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        user_bucket = get_bucket_for_user(request)  # e.g. from a Redis-backed store
        if not user_bucket.allow_request():
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        return await call_next(request)

app.add_middleware(RateLimitMiddleware)
```

---

## 11.5 Dependency injection — FastAPI's core design pattern, built and tested from scratch

FastAPI's `Depends()` system lets a route function declare what it needs (a DB connection, the current authenticated user, a validated query parameter) as function parameters, and FastAPI resolves and injects them automatically before your route body runs. This is the same idea behind Section 11.2's `get_current_user` dependency.

**Tested practical** — a minimal stand-in proving the mechanism, using Python's `inspect` module to detect and resolve dependencies:
```python
class DependsLite:
    def __init__(self, dependency_fn):
        self.dependency_fn = dependency_fn

def call_with_dependencies(route_fn, **explicit_args):
    import inspect
    sig = inspect.signature(route_fn)
    resolved_args = dict(explicit_args)
    for name, param in sig.parameters.items():
        if name in resolved_args:
            continue
        if isinstance(param.default, DependsLite):
            resolved_args[name] = param.default.dependency_fn()
    return route_fn(**resolved_args)

def search_flights_route(origin, destination,
                          db=DependsLite(get_db_connection),
                          current_user=DependsLite(get_current_user)):
    return {"results": [...], "searched_by": current_user["user_id"]}
```

**Actual output:**
```
Calling route with dependencies auto-resolved:
  [dependency] opening DB connection
  [dependency] verifying JWT and loading current user
  [route body] sana_123 searching DEL->GOI using fake-db-handle

Route returned: {'results': ['IndiGo ₹4500'], 'searched_by': 'sana_123'}
```

Notice the route function never manually calls `get_db_connection()` or `get_current_user()` — they're declared as defaults and resolved automatically before the function body runs. **Why this matters practically:** it makes route functions trivially testable (pass in fake dependencies directly as explicit arguments instead of the real ones) and composable (many routes can share the exact same `get_current_user` dependency without duplicating auth logic in every route).

**Real FastAPI** — identical shape, using the actual library:
```python
from fastapi import Depends

@app.get("/flights")
def search_flights(origin: str, destination: str,
                    db=Depends(get_db_connection),
                    current_user: str = Depends(get_current_user)):
    return {"results": [...], "searched_by": current_user}
```

---

## 11.6 Background tasks — for slow LLM operations

An itinerary-generation endpoint (Module 6/7's LLM call, potentially several seconds) shouldn't make an HTTP client wait synchronously on a single held-open connection. The pattern: **accept the request immediately, return a job ID, do the slow work in the background, let the client poll (or receive a websocket push) for the result.**

**Tested practical:**
```python
def request_itinerary(destination, days):
    """The API endpoint: accept, return immediately, queue the slow work."""
    job_id = f"job_{destination}_{int(time.time()*1000)}"
    job_store[job_id] = {"status": "processing"}
    job_queue.put((job_id, slow_itinerary_generation, (destination, days)))
    return {"job_id": job_id, "status": "processing", "message": "Check back shortly"}

def check_job_status(job_id):
    """A second endpoint the client polls."""
    return job_store.get(job_id, {"status": "not found"})
```

**Actual output:**
```
Client sends request:
  Immediate response: {'job_id': 'job_Goa_1783657416276', 'status': 'processing', 'message': 'Check back shortly'}

Client polls for status (too soon):
  {'status': 'processing'}

Client polls again after waiting for the background job to finish...
  {'status': 'complete', 'itinerary': ['Day 1: Explore Goa', 'Day 2: Explore Goa', 'Day 3: Explore Goa']}
```

The endpoint returned instantly while the "slow LLM call" (a 1.5-second `sleep` standing in for a real API call) ran in a background thread, and polling correctly showed `processing` before completion and `complete` with real results afterward.

**In real FastAPI**, this is built in for simple cases:
```python
from fastapi import BackgroundTasks

@app.post("/itinerary")
def request_itinerary(destination: str, days: int, background_tasks: BackgroundTasks):
    job_id = create_job()
    background_tasks.add_task(generate_itinerary_via_llm, job_id, destination, days)
    return {"job_id": job_id, "status": "processing"}
```
For heavier, more reliable production workloads (surviving a server restart, retrying failed jobs), you'd graduate to a real task queue like **Celery** with **Redis** as the broker — the pattern is identical, just with persistence and retry guarantees this in-memory version doesn't have.

---

## 11.7 CORS — why your React frontend (Module 12) can't call your API by default

Browsers enforce the **same-origin policy**: a page served from one origin (e.g., `http://localhost:3000` for your React dev server) is blocked by the browser from making requests to a different origin (e.g., `http://localhost:8000` for your FastAPI backend) *unless the server explicitly allows it* via **CORS (Cross-Origin Resource Sharing)** headers.

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://your-production-frontend.com"],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)
```

**Real-world implication for your capstone:** without this, your Module 12 React app calling your FastAPI backend will fail with a CORS error in the browser console — a genuinely common first-integration bug, worth knowing the actual cause of (browser security policy, not a bug in your code) rather than guessing at it.

---

## 11.8 FastAPI vs. Django — an honest comparison 

| | FastAPI | Django (+ Django REST Framework) |
|---|---|---|
| **Philosophy** | Minimal, you assemble pieces | "Batteries included" — admin panel, ORM, auth all built in |
| **Async support** | Native, first-class (built on Starlette/ASGI) | Improving, but historically synchronous-first |
| **Best fit** | API-first services, microservices, ML/AI backends | Full web apps needing an admin panel, user management, content-heavy sites out of the box |
| **Auto-generated docs** | Built in (Swagger UI, seen in Module 1) | Requires DRF + extra configuration |
| **Learning curve** | Lower to get an API running | More upfront structure/conventions to learn |

**For a GenAI-integration role specifically**, FastAPI's native async support is a genuine practical advantage (Module 1's point about not blocking on LLM API calls). Django remains an excellent choice if the product needs a full admin interface or heavier built-in user/content management alongside the AI features — worth being able to articulate this tradeoff rather than just having a preference.

---

## 11.9 Putting it together: your capstone's backend shape

Combining every FastAPI pattern from Module 1 and this module, your capstone's backend structure looks like:
```
POST /auth/signup, /auth/login       -> issue JWTs (Section 11.2/11.3)
GET  /flights                        -> Module 1's search, now behind rate limiting (11.4)
POST /chat                           -> RAG-grounded Q&A (Module 8), streamed (Module 6.5)
POST /itinerary                      -> background task (11.6), LLM-generated, pollable
GET  /itinerary/{job_id}             -> poll for background job status
      + CORS middleware (11.7) so the Module 12 React frontend can call all of the above
      + dependency injection (11.5) wiring auth + DB + rate limiting into every route consistently
```

---

## 11.10 Self-check

1. Why is a tampered JWT rejected without the server needing to query a database?
2. Why must password comparison use a constant-time function like `secrets.compare_digest` instead of `==`?
3. Walk through why 200,000 PBKDF2 iterations is a deliberate security choice, not wasted computation.
4. What specific problem does a background task pattern solve for an itinerary-generation endpoint that a normal synchronous endpoint doesn't?
5. Why does the browser block your React frontend from calling your FastAPI backend without CORS configuration, and whose security policy is actually being enforced?
6. Give one concrete reason you might choose Django over FastAPI for a project that still needs LLM integration.

---

### Next
Module 12 (Frontend with React JS, closing it with a real chat UI + dashboard wired to this module's backend).

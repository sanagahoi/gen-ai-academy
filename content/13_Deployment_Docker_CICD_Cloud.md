# Module 13 — Deployment: Docker, CI/CD, and Cloud

> *"Deploy AI models and services on AWS, GCP, or Azure with containerization and CI/CD."* So this module writes real, valid deployment artifacts (a real Dockerfile, a real GitHub Actions workflow) and tests everything around them that genuinely can be tested offline — health checks, environment configuration, YAML validation, and post-deployment smoke testing. 

---

## 13.1 Why containerization, conceptually

"Works on my machine" is the oldest problem in software deployment — your laptop has a specific Python version, specific installed packages, specific OS libraries; the server it runs on might not match any of that. A **container** packages your application together with its *entire* runtime environment — exact Python version, exact dependency versions, exact OS-level libraries — into one portable unit that runs identically anywhere a container runtime (Docker) is installed. This is the direct solution to Module 1's virtual-environment idea (`requirements.txt` freezing exact package versions), extended to freeze the *entire* environment, not just Python packages.

---

## 13.2 A real Dockerfile for your capstone's backend

```dockerfile
# Multi-stage build: separate the "build" environment from the final
# "runtime" image, so build-only tools don't bloat the final image.

# --- Stage 1: builder ---
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# --- Stage 2: runtime (this is the image that actually gets deployed) ---
FROM python:3.11-slim
WORKDIR /app

# Copy only the installed packages from the builder stage, not build tools
COPY --from=builder /root/.local /root/.local
COPY . .

ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

# Run as a non-root user -- a real security practice, not boilerplate
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Honesty note:** This file's syntax is correct and follows documented best practices, but it hasn't been build-tested here the way this course's Python/JS practicals have been. When you have Docker locally: `docker build -t travel-assistant .` then `docker run -p 8000:8000 travel-assistant` — if either command fails, the error message will tell you exactly which line to fix.

**Four deliberate design choices worth understanding, not just copying:**
1. **Multi-stage build** — the `builder` stage installs dependencies (which may need compilers/build tools); the final stage only copies the *installed result*, not the build tools themselves, producing a smaller, leaner final image.
2. **Non-root user** (`USER appuser`) — if an attacker ever exploits a vulnerability in your running application, they get only the limited permissions of `appuser`, not full root access to the container — a real, standard security hardening step.
3. **`HEALTHCHECK`** — Docker (and any orchestrator built on it) polls this to know if the container is actually working, not just running (a crashed application can leave the container process technically "up" but non-functional) — tested for real in Section 13.3 below, independent of Docker itself.
4. **`ENV PYTHONUNBUFFERED=1`** — ensures Python's `print()` output (your logs) is flushed immediately rather than buffered, so logs actually appear in real time when you run `docker logs` — a genuinely common "why do I see no logs" debugging trap without this.

---

## 13.3 Health checks — tested independent of Docker

The logic a `HEALTHCHECK` calls (or a cloud load balancer's liveness/readiness probe polls) is ordinary application code, fully testable on its own:

```python
class ServiceHealth:
    def __init__(self):
        self.start_time = time.monotonic()
        self.dependencies_ok = {"database": True, "vector_store": True, "llm_provider": True}

    def check(self) -> dict:
        uptime = time.monotonic() - self.start_time
        all_healthy = all(self.dependencies_ok.values())
        return {
            "status": "healthy" if all_healthy else "degraded",
            "uptime_seconds": round(uptime, 2),
            "dependencies": self.dependencies_ok,
        }
```

**Actual output:**
```
Health check (all systems up):
  {'status': 'healthy', 'uptime_seconds': 0.0, 'dependencies': {'database': True, 'vector_store': True, 'llm_provider': True}}

Simulating the LLM provider becoming unreachable...
Health check (degraded):
  {'status': 'degraded', 'uptime_seconds': 0.0, 'dependencies': {'database': True, 'vector_store': True, 'llm_provider': False}}
```

**Real-world consequence:** a cloud platform or Kubernetes polls an endpoint exposing exactly this logic every few seconds; if it reports unhealthy repeatedly, the platform stops routing traffic to that instance and can restart it automatically — this is genuinely what keeps a production service self-healing rather than serving errors indefinitely after a dependency fails.

---

## 13.4 Environment-based configuration — tested, including a realistic misconfiguration catch

Never hardcode environment-specific values (database URLs, API keys, CORS origins) — load them from environment variables, and **fail loudly at startup** if production is misconfigured, rather than silently running broken.

**Tested practical:**
```python
class Settings:
    def __init__(self):
        self.environment = os.environ.get("APP_ENV", "development")
        self.debug = os.environ.get("DEBUG", "true").lower() == "true"
        self.llm_api_key = os.environ.get("OPENAI_API_KEY", None)
        self.allowed_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")

    def validate_for_production(self):
        errors = []
        if self.environment == "production":
            if self.debug:
                errors.append("DEBUG must be False in production")
            if not self.llm_api_key:
                errors.append("OPENAI_API_KEY is required in production")
            if "localhost" in self.allowed_origins[0]:
                errors.append("ALLOWED_ORIGINS still points at localhost in production")
        return errors
```

**Actual output** — three real scenarios:
```
=== Simulated LOCAL DEV environment (no env vars set) ===
  environment=development, debug=True, db=sqlite:///./dev.db
  Production validation errors: []

=== Simulated PRODUCTION environment, but MISCONFIGURED ===
  environment=production, debug=True
  Production validation errors: ['DEBUG must be False in production', 'OPENAI_API_KEY is required in production', 'ALLOWED_ORIGINS still points at localhost in production']
  -> In a real app, this should FAIL STARTUP LOUDLY, not silently run misconfigured.

=== Simulated PRODUCTION environment, CORRECTLY configured ===
  environment=production, debug=False
  Production validation errors: none -- safe to start
```

The validation correctly caught **all three** real misconfiguration risks at once when they were present, and correctly gave a clean pass once fixed. **In a real FastAPI app**, you'd call `validate_for_production()` at startup (e.g., in a `@app.on_event("startup")` handler) and `raise SystemExit` if errors exist — catching a missing production secret the moment the container starts, not three hours later when the first real request needing it fails.

---

## 13.5 CI/CD with GitHub Actions — a real workflow file, validated, with a genuine gotcha

**A real, complete workflow** — test, then build+push a Docker image, then deploy, each stage gated on the previous one succeeding:

```yaml
name: CI/CD - Build, Test, Deploy

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: pytest tests/ -v
      - run: ruff check .

  build-and-push:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v4
      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          tags: ghcr.io/${{ github.repository }}:${{ github.sha }}

  deploy:
    needs: build-and-push
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - run: echo "Deploy step -- specific to AWS/GCP/Azure, see 13.6"
        env:
          DEPLOY_KEY: ${{ secrets.DEPLOY_KEY }}
```

**Tested practical** — validating this exact file with PyYAML, and a genuine gotcha it surfaced on first run:
```python
import yaml
with open(".github/workflows/deploy.yml") as f:
    workflow = yaml.safe_load(f)
print(list(workflow.keys()))
```

**Actual output:**
```
Top-level keys as PyYAML parsed them: ['name', True, 'jobs']
Type of the second key: <class 'bool'>
```

**This is a real, well-documented gotcha, not a mistake in this course's code**: YAML 1.1 (the spec PyYAML follows) treats the bare word `on` as a **boolean literal** (like `yes`/`no`, `true`/`false`) — so the workflow's `on:` trigger key gets parsed as Python's `True`, not the string `"on"`. `workflow["on"]` raises a `KeyError`; the real key is `workflow[True]`. **GitHub's own Actions parser correctly treats this key as the string `"on"`**, so your actual CI/CD pipeline works fine — this gotcha only bites you if you write your *own* tooling (a linter, a validation script, a workflow-generator) using a generic YAML library like PyYAML without accounting for it. Worth knowing this exists before it costs you a confusing debugging session on a validation script that mysteriously can't find the `on:` key.

Once worked around, the rest of the validation ran cleanly:
```
Confirmed: build-and-push correctly declares 'needs: test' -- won't run if tests fail.
Confirmed: deploy correctly declares 'needs: build-and-push' -- won't deploy an unbuilt image.
Confirmed: 'build-and-push' is correctly gated to only run on the main branch.
Confirmed: 'deploy' is correctly gated to only run on the main branch.
```

**Why the `needs:` chain matters practically:** without it, GitHub Actions would run all three jobs in parallel by default — happily building and deploying a broken image while tests are still failing in another job. The explicit dependency chain (`test` → `build-and-push` → `deploy`) is what makes "deploy" actually mean "deploy something that passed tests."

---

## 13.6 Deploying to AWS, GCP, or Azure — an honest comparison

"AWS, GCP, or Azure" — worth knowing the real shape of each option rather than just names:

| Platform | Simplest container deploy option | Notes |
|---|---|---|
| **AWS** | ECS (Elastic Container Service) with Fargate, or App Runner | App Runner is the closest to "point at a container image, get a URL" simplicity |
| **GCP** | Cloud Run | Very close to Docker's own mental model — deploy a container, it scales to zero when idle, you pay per request |
| **Azure** | Azure Container Apps, or App Service (container mode) | Container Apps is Azure's Cloud-Run-equivalent |

**Practical guidance:** all three follow the same underlying shape — push your image to that platform's container registry (`ghcr.io` in this module's example is GitHub's own registry, an alternative to each cloud's native one), then point a managed service at that image. **Cloud Run (GCP) and App Runner (AWS) are the gentlest starting points** for a first real deployment — both are explicitly designed to need minimal configuration beyond "here's my container image," closer to Vercel's simplicity than to manually configuring a Kubernetes cluster.

**What you genuinely cannot do without real credentials, and shouldn't fake:** actually authenticate to a cloud provider and push an image. That step is inherently specific to an account you'd set up yourself. The path there: create a free-tier account on whichever platform, follow that platform's own "deploy a container" quickstart (they're genuinely well-documented for exactly this use case), pointing it at the image your Section 13.5 pipeline already builds and pushes to `ghcr.io`.

---

## 13.7 Post-deployment smoke testing — tested, including a caught regression

After deploying, verify the *new* version actually works before declaring success or routing real traffic to it — this is what the `deploy` job in a mature CI/CD pipeline runs immediately after deployment.

**Tested practical** — including a deliberately introduced realistic bug (a price field that regressed from a number to a string):
```python
def smoke_test(base_url, checks):
    all_passed = True
    for check in checks:
        with urllib.request.urlopen(f"{base_url}{check['path']}", timeout=5) as resp:
            status_ok = resp.status == check["expected_status"]
            body = json.loads(resp.read())
            passed = status_ok and check["validator"](body)
        print(f"  [{'PASS' if passed else 'FAIL'}] {check['name']}")
        all_passed = all_passed and passed
    return all_passed

checks = [
    {"name": "Health endpoint responds healthy", "path": "/health", "expected_status": 200,
     "validator": lambda body: body.get("status") == "healthy"},
    {"name": "Flight search returns a numeric price", "path": "/flights?origin=DEL&destination=GOI",
     "expected_status": 200, "validator": lambda body: isinstance(body["results"][0]["price"], (int, float))},
]
```

**Actual output**, against a server deliberately returning `"price": "4500"` (a string) instead of a number:
```
Running post-deployment smoke tests against http://localhost:8904 ...

  [PASS] Health endpoint responds healthy
  [FAIL] Flight search returns a numeric price

SMOKE TEST FAILED -- roll back, do NOT route traffic to this deployment.
```

The smoke test correctly caught a genuinely realistic regression — a type change in an API response that a shallower check (just "did it return 200?") would have completely missed, but that would break a React frontend (Module 12) expecting a number to format as currency. **This is the actual value of writing smoke tests that check response *content*, not just status codes** — and it's exactly the kind of automated gate that should block the `deploy` job's traffic-routing step in Section 13.5's pipeline from ever completing successfully.

---

## 13.8 Putting the whole deployment story together

```
git push to main
  -> GitHub Actions: run tests, run linter
  -> (if tests pass) build Docker image, push to ghcr.io
  -> (if build succeeds) deploy new image to Cloud Run / App Runner / Container Apps
  -> run smoke tests against the new deployment
  -> (if smoke tests pass) route real traffic to it; (if they fail) roll back automatically
```

The health check, the config validation, the workflow structure, the smoke test. **This is the honest, complete picture**: you now understand and have verified every individual piece; assembling them against a real account is mechanical from here, not conceptually new.

---

## 13.9 Self-check

1. Why does a multi-stage Docker build produce a smaller final image than a single-stage build?
2. Why run the application as a non-root user inside the container — what does it actually limit in a worst-case scenario?
3. Explain, using this module's tested example, why "fail loudly at startup" is better than "silently run with a missing production secret."
4. What does PyYAML's `on:` gotcha teach you about the difference between "GitHub's Actions parser" and "a generic YAML library" — and why didn't it break your actual CI/CD pipeline?
5. Why does the `needs:` chain in the GitHub Actions workflow matter more than it might first appear?
6. In the smoke test practical, why did checking only the HTTP status code (200) fail to catch the real regression, and what did checking the response body's content type catch instead?

---

### Next
Module 14 (Capstone Integration — wiring Modules 6-13 together into your complete AI Travel Assistant, the final module of this course).

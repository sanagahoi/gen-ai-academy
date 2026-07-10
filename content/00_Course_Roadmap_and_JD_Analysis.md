# Gen AI Engineer Course
### From-scratch curriculum, mapped directly to the real job description

---

## Part A — What companies are actually asking for

I pulled the real "Generative AI Engineer" postings. Here's the requirement list, verbatim in substance:

**What you'll do**
- Build and integrate Large Language Models (LLMs) like GPT-4, Claude, or Mistral into real-world travel solutions.
- Design prompt engineering pipelines and implement RAG (Retrieval-Augmented Generation) workflows.
- Develop and maintain secure, scalable backend services using **FastAPI or Django**.
- Create dynamic frontend interfaces and dashboards using **React JS**.
- Deploy AI models and services on **AWS, GCP, or Azure** with containerization and CI/CD.

**Skills:**
- Strong hands-on experience in Generative AI / LLMs / NLP (**OpenAI, LangChain, Hugging Face**, etc.).
- Proficiency in **Python** for AI/ML model development and backend integration.
- Experience with **React JS** for frontend applications.
- Familiarity with **REST APIs, CI/CD**, and agile environments.
- Solid understanding of **data structures, algorithms, and system design**.

### What this tells us about the role

This is not a research role. There's no mention of training models from scratch, no GPU/CUDA work, no mention of GANs/diffusion models. This is an **applied/integration** role: take existing foundation models (GPT-4, Claude, Mistral) via API, wrap them in RAG pipelines and prompt engineering, expose them through a Python backend, connect that to a React frontend, and ship it on a cloud platform with Docker + CI/CD. The travel-domain angle ("real-world travel solutions") strongly suggests use cases like: an AI travel assistant/chatbot, itinerary generation, customer support automation, or search/recommendation over travel content (flights, hotels, packages, policies, FAQs).

### Mapping against your current data science skills

| JD requirement | Where you stand today | Gap to close |
|---|---|---|
| Python | Strong | None — reinforce with async patterns used in FastAPI |
| SQL | Strong | None — this course still deepens it since travel data is inherently relational |
| FastAPI / Django | Used both | Deepen: authentication, async endpoints, production structure |
| REST APIs | Built some (Flask apps) | Formalize: HTTP semantics, status codes, versioning, calling third-party APIs |
| LLMs / OpenAI / Claude / Mistral APIs | Done "LLM automation" | New: structured API usage, function calling, cost/latency management |
| Prompt engineering | Exposure via projects | New: formal techniques (few-shot, CoT (Chain of Thoughts), structured output) |
| RAG | Listed as a skill | New: build one for real — chunking, embeddings, vector DB, retrieval, re-ranking |
| LangChain / Hugging Face | No hands-on | New — full module |
| React JS | Know basics | New — biggest genuine gap; this course covers it at "functional, ship-a-dashboard" depth |
| AWS / GCP / Azure + Docker + CI/CD | Azure/IBM Cloud + Docker | Deepen: containerize an LLM app specifically, add a CI/CD pipeline |
| Data structures & algorithms, system design | Covered lightly via ML background | Add a dedicated refresher, since this gets tested in interviews independent of GenAI knowledge |

**Bottom line: your biggest genuine gaps are React JS (frontend) and hands-on RAG/LangChain engineering (as opposed to conceptual knowledge). Everything else is deepening what you already have.** The course below is ordered to close the biggest gaps early while reinforcing your existing strengths, so nothing feels wasted.

---

## Part B — The Capstone Project (build this across the whole course)

**AI Travel Assistant** — a RAG-powered, LLM-driven travel assistant that:

1. Answers natural-language questions about flights, hotels, and travel policies (baggage rules, cancellation policy, visa info) using **RAG** over a knowledge base of travel documents/FAQs.
2. Generates a personalized day-by-day **itinerary** given a destination, number of days, and budget, using an LLM with structured output.
3. Searches a **flights database** (SQL) via natural language ("cheapest flight from Delhi to Goa next weekend") — this is a "text-to-SQL" style agentic feature.
4. Is served by a **FastAPI backend**, with a **React dashboard** frontend showing chat interface + search results + itinerary cards.
5. Is **containerized with Docker**, has a basic **CI/CD pipeline** (GitHub Actions), and is deployed to a free tier of **AWS/GCP/Azure**.

Each module below builds one real piece of it — by the end, you won't just have a portfolio project, you'll have a working demo you can literally show in the interview and say "here's RAG, here's the FastAPI backend, here's the React frontend, here's the Docker/CI-CD deploy" on your own project.

---

## Part C — Full Course Roadmap

| # | Module | What it covers | Maps to |
|---|---|---|---|
| 1 | **Foundations** — Python for AI engineering, SQL & databases, REST APIs | Python idioms for backend/AI work, relational DB design + SQL, HTTP/REST fundamentals, build a FastAPI + SQLite service | Python, FastAPI/Django, REST APIs, SQL |
| 2 | **Data structures, algorithms & system design refresher** | Big-O, core structures, system design thinking for APIs/services | "solid understanding of DS&A and system design" |
| 3 | **Math & ML foundations for GenAI** | Vectors, matrices, probability, what a neural net actually computes, gradient descent | Foundation for everything downstream |
| 4 | **Deep learning & NLP fundamentals** | Neural nets, RNNs → why transformers replaced them, tokenization, embeddings | Foundation for LLMs/NLP |
| 5 | **Transformers & LLM internals** | Self-attention, architecture variants, how GPT-style models actually generate text | "Strong hands-on experience in LLMs" |
| 6 | **Working with LLM APIs** (OpenAI, Anthropic/Claude, Mistral) | API usage, streaming, function/tool calling, structured output, cost/latency management | "Build and integrate LLMs like GPT-4, Claude, or Mistral" |
| 7 | **Prompt engineering** | Zero/few-shot, chain-of-thought, prompt templates, evaluation of prompts | "Design prompt engineering pipelines" |
| 8 | **RAG & vector databases** | Chunking, embeddings, vector DBs (FAISS/Chroma/Pinecone), hybrid search, re-ranking, evaluation | "Implement RAG workflows" |
| 9 | **LangChain & Hugging Face** | Chains, agents, retrievers, memory in LangChain; models/pipelines/tokenizers in Hugging Face | "OpenAI, LangChain, Hugging Face" |
| 10 | **Agentic AI** | Tool calling, agent loops, LangGraph basics, multi-step reasoning | Increasingly expected |
| 11 | **Backend engineering with FastAPI/Django (deep)** | Auth, async endpoints, production structure, connecting to LLM/RAG pipeline | "Secure, scalable backend services" |
| 12 | **Frontend with React JS** | Components, state, hooks, calling your FastAPI backend, building a chat UI + dashboard | "Dynamic frontend interfaces and dashboards using React JS" |
| 13 | **Deployment: Docker, CI/CD, Cloud** | Containerizing the app, GitHub Actions pipeline, deploying to AWS/GCP/Azure free tier | "Deploy AI models and services on AWS, GCP, or Azure with containerization and CI/CD" |
| 14 | **Capstone integration** | Wire modules 6-13 together into the full AI Travel Assistant; add evaluation/monitoring | Full coverage, portfolio-ready |

**Pace suggestion:** 1-2 modules a week if studying alongside a job/other commitments, working through practicals as you go — roughly 10-14 weeks for the full course. If you're interviewing sooner, prioritize modules 6, 7, 8, 9 (the GenAI-specific core) and 11-13 (the deployable skills), since those map to the most GenAI-specific lines; modules 1-5 you can skim faster given your existing background, except React (module 12) which is a genuine gap you should not skip.

---

## Part D — How this course is delivered

Because "teach everything, in full depth, with nothing left to look up" for an entire Gen AI engineering curriculum is realistically a multi-hundred-page textbook, I'm building this **module by module**, so each one gets the depth it deserves instead of a shallow pass over everything at once.

**This includes Module 1 in full**, below, with working, tested code. Just click "next" and I'll go to the next topic with the same depth — practicals, real-world grounding, and code you can actually run.

# Gen AI Academy — free ed-tech site, powered by GitHub

A static site (no backend, no build step) that reads course content live from
a GitHub repo and renders it as a "departure board" of modules you can read,
track progress on, and share. Deploys free on GitHub Pages.

---

## How it works, in one sentence

The site calls the GitHub API to list whatever `.md` files are sitting in your
repo's `/content` folder, fetches each one, and renders it — so **adding a new
module later is just "add a file to a folder," no code changes required.**

---

## 1. One-time setup

### Step A — Create the repo
1. Create a new **public** GitHub repo, e.g. `genai-academy`.
   (It must be public — the site fetches content client-side with no login, which only works for public repos.)
2. Upload everything in this folder to that repo, keeping the structure:
   ```
   genai-academy/
     index.html
     style.css
     script.js
     config.js
     content/
       00_Course_Roadmap_and_JD_Analysis.md
       01_Foundations_Python_SQL_APIs_Databases.md
       02_DataStructures_Algorithms_SystemDesign.md
   ```

### Step B — Edit config.js (the only file you need to touch)
Open `config.js` and change two lines:
```js
githubOwner: "YOUR_USERNAME",   // -> your actual GitHub username
githubRepo: "YOUR_REPO",        // -> your actual repo name, e.g. "genai-academy"
```
Commit and push that change. Every GitHub link on the site, and the content-fetching itself, now points at your repo automatically.

### Step C — Turn on GitHub Pages
1. In your repo: **Settings → Pages**
2. Under "Build and deployment", set **Source: Deploy from a branch**
3. Branch: **main**, folder: **/ (root)** → **Save**
4. Wait ~1 minute, then GitHub gives you a live URL like:
   `https://YOUR_USERNAME.github.io/genai-academy/`

That's the whole deployment. No Vercel, no server, no build step — GitHub is both your storage *and* your host.

---

## 2. Adding new content later (this is the part you asked for)

To publish a new module:
1. Write it as a markdown file, starting with a top-level heading:
   ```markdown
   # Module 3 — Math & ML Foundations for GenAI
   ...
   ```
2. Name the file with a numeric prefix so it sorts correctly, e.g. `03_Math_ML_Foundations.md`.
3. Drop it into the `/content` folder in your repo (upload via GitHub's web UI, or `git add` + `git push` — either works) and commit.
4. Refresh the site. That's it — no code changes, no redeploy step, no config edit.

The site derives everything automatically:
- **Flight number** (`GA-03`) from the numeric filename prefix
- **Title** from your file's first `# Heading`
- **Reading time** from the word count
- **Order** from alphabetical/numeric filename sort

This works for *any* content, not just this Gen AI course — drop in a markdown file on any topic, following the same naming pattern, and it becomes a new "flight" on the board.

---

## 3. Design notes (in case you want to customize)

Everything visual lives in `style.css`, as named CSS variables at the top (`:root`):
- `--ink`, `--panel` — the dark background/card tones
- `--flap-amber`, `--sky-teal`, `--alert-coral` — the three accent colors
- `--paper` — the boarding-pass card's light surface
- Fonts are loaded from Google Fonts in `index.html`'s `<head>` — swap the `<link>` and the `--font-*` variables in `style.css` together if you want a different type system.

The whole visual identity — departures board, boarding passes, flight numbers, "landed" stamps — is intentional: this is a course about building travel-AI, so the site's own metaphor is air travel. If you rebrand it later, that's the concept to either lean into further or deliberately replace.

---

## 4. Two limitations worth knowing about

**Rate limits at real scale.** Unauthenticated visitors calling the GitHub API get 60 requests/hour *per visitor IP* — fine for a personal/portfolio-scale audience, since each visitor only triggers one directory-listing call per session (cached in memory afterward). If this ever gets serious traffic, the fix is a small serverless function that caches the directory listing server-side (ask me for this later if you get there — it's a genuinely different, bigger piece of work, not a config tweak).

**Progress resets on refresh.** "Landed" checkmarks and the module counter are kept in memory in the browser tab, not saved anywhere — reloading the page resets them. This was a deliberate choice for the version I'm handing you now. If you want it to persist across visits, once the site is live on GitHub Pages (i.e., outside of this chat), you can add browser `localStorage` yourself with about 10 lines of code — ask me and I'll give you the exact snippet to paste into `script.js` at that point.

---

## 5. Testing locally before you push

Don't just double-click `index.html` — browsers block the `fetch()` calls this site relies on when opened directly as a `file://` path. Run a tiny local server instead:

```bash
cd genai-academy
python -m http.server 8000
# visit http://localhost:8000
```

This will fetch content from your **live GitHub repo** even while testing locally (since `config.js` already points at it) — so make sure you've pushed your content commits before testing.

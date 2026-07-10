// =====================================================================
// GEN AI ACADEMY — app logic
// Fetches course content live from a GitHub repo (see config.js),
// renders a "departure board" of modules, and a reader view per module.
// No backend, no build step — just static files + the GitHub API.
// =====================================================================

const state = {
  modules: null,        // populated once the directory listing loads
  contentCache: {},     // filename -> raw markdown (in-memory only)
  completed: new Set(), // module ids marked "landed" (in-memory only, resets on reload)
};

const FUN_LOADING_MESSAGES = [
  "Checking the departure board…",
  "Taxiing to the runway…",
  "Fetching your boarding pass…",
  "Clearing for takeoff…",
];

// ---------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "html") node.innerHTML = value;
    else node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) {
    if (child == null) continue;
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function slugify(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");
}

function estimateReadingMinutes(markdown) {
  const words = markdown.trim().split(/\s+/).length;
  return Math.max(1, Math.round(words / 200)); // ~200 wpm
}

function flightNumberFromFilename(filename) {
  const match = filename.match(/^(\d+)/);
  const num = match ? match[1] : "00";
  return `GA-${num}`;
}

function titleFromMarkdown(markdown, fallback) {
  const match = markdown.match(/^#\s+(.+)$/m);
  if (!match) return fallback;
  // Strip a leading "Module N — " prefix for the short board title, keep full for page title
  return match[1].trim();
}

function shortTitle(fullTitle) {
  const dashSplit = fullTitle.split(/\s+[—-]\s+/);
  return dashSplit.length > 1 ? dashSplit.slice(1).join(" — ") : fullTitle;
}

// ---------------------------------------------------------------------
// GitHub fetching
// ---------------------------------------------------------------------

async function fetchModuleList() {
  if (state.modules) return state.modules; // in-memory cache for this session

  const { githubOwner, githubRepo, branch, contentPath } = SITE_CONFIG;
  const apiUrl = `https://api.github.com/repos/${githubOwner}/${githubRepo}/contents/${contentPath}?ref=${branch}`;

  const res = await fetch(apiUrl, { headers: { Accept: "application/vnd.github+json" } });
  if (!res.ok) {
    throw new Error(
      res.status === 404
        ? `Repo or content folder not found (checked ${githubOwner}/${githubRepo}/${contentPath}). Update config.js with your real repo.`
        : res.status === 403
        ? "GitHub API rate limit hit (60 requests/hour for unauthenticated visitors). Try again shortly."
        : `GitHub API returned ${res.status}.`
    );
  }
  const files = await res.json();

  const mdFiles = files
    .filter((f) => f.type === "file" && f.name.toLowerCase().endsWith(".md"))
    .sort((a, b) => a.name.localeCompare(b.name));

  // Fetch each file's content (needed to derive title + reading time)
  const modules = await Promise.all(
    mdFiles.map(async (file) => {
      const markdown = await fetchRawContent(file.name, file.download_url);
      const fullTitle = titleFromMarkdown(markdown, file.name.replace(/\.md$/, ""));
      return {
        id: file.name.replace(/\.md$/, ""),
        filename: file.name,
        flightNo: flightNumberFromFilename(file.name),
        fullTitle,
        boardTitle: shortTitle(fullTitle),
        minutes: estimateReadingMinutes(markdown),
      };
    })
  );

  state.modules = modules;
  return modules;
}

async function fetchRawContent(filename, downloadUrlFromApi) {
  if (state.contentCache[filename]) return state.contentCache[filename];

  const { githubOwner, githubRepo, branch, contentPath } = SITE_CONFIG;
  // Prefer jsdelivr's GitHub CDN mirror for the actual file bytes — it's
  // cached and doesn't count against the GitHub API's 60/hour rate limit.
  // Falls back to the API's own download_url if jsdelivr is unreachable.
  const jsdelivrUrl = `https://cdn.jsdelivr.net/gh/${githubOwner}/${githubRepo}@${branch}/${contentPath}/${filename}`;

  let text;
  try {
    const res = await fetch(jsdelivrUrl);
    if (!res.ok) throw new Error("jsdelivr miss");
    text = await res.text();
  } catch {
    const res = await fetch(downloadUrlFromApi);
    text = await res.text();
  }

  state.contentCache[filename] = text;
  return text;
}

// ---------------------------------------------------------------------
// Split-flap animation (the signature visual)
// ---------------------------------------------------------------------

const FLAP_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function renderSplitFlap(container, text) {
  container.innerHTML = "";
  const chars = text.toUpperCase().split("");
  chars.forEach((ch, i) => {
    if (ch === " ") {
      container.appendChild(el("span", { class: "flap-space" }));
      return;
    }
    const span = el("span", { class: "flap-char" }, ch);
    container.appendChild(span);

    if (prefersReducedMotion) return;

    let ticks = 8 + Math.floor(Math.random() * 6);
    const delay = i * 40; // stagger the start of each character's flip

    setTimeout(() => {
      const flipInterval = setInterval(() => {
        if (ticks <= 0) {
          span.textContent = ch;
          clearInterval(flipInterval);
          return;
        }
        span.textContent = FLAP_CHARS[Math.floor(Math.random() * FLAP_CHARS.length)];
        ticks--;
      }, 45);
    }, delay);
  });
}

// ---------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------

function renderLoading(main, messages = FUN_LOADING_MESSAGES) {
  main.innerHTML = "";
  const msg = messages[Math.floor(Math.random() * messages.length)];
  main.appendChild(
    el("div", { class: "state-panel" }, [
      el("span", { class: "eyebrow" }, "Please wait"),
      el("p", { class: "loading-msg" }, msg),
    ])
  );
}

function renderError(main, error) {
  main.innerHTML = "";
  const retryBtn = el("button", { class: "btn btn-outline" }, "Try again");
  retryBtn.addEventListener("click", () => location.reload());
  main.appendChild(
    el("div", { class: "state-panel" }, [
      el("span", { class: "eyebrow" }, "Flight delayed"),
      el("h2", {}, "Couldn't reach the departure board"),
      el("p", {}, error.message || String(error)),
      retryBtn,
    ])
  );
}

function updateXpBadge() {
  const total = state.modules ? state.modules.length : 0;
  const done = state.completed.size;
  const badge = document.getElementById("xpBadge");
  if (badge) badge.textContent = `\u2708 ${done} / ${total} landed`;
}

async function renderBoard(main) {
  renderLoading(main);
  let modules;
  try {
    modules = await fetchModuleList();
  } catch (err) {
    renderError(main, err);
    return;
  }

  updateXpBadge();

  main.innerHTML = "";

  const hero = el("section", { class: "hero" }, [
    el("div", { class: "hero-inner" }, [
      el("span", { class: "eyebrow" }, "Free & open — updated straight from GitHub"),
      el("div", { class: "split-flap", id: "heroFlap" }),
      el(
        "p",
        { class: "hero-sub" },
        "A full Gen AI Engineer course, written and shared in the open — RAG, LLM APIs, agents, deployment, all of it. Pulled live from a public GitHub repo, so every new module shows up here the moment it's pushed."
      ),
      el("div", { class: "hero-actions" }, [
        el("a", { class: "btn btn-primary", href: modules.length ? `#/module/${modules[0].id}` : "#/" }, "Board module 1 \u2192"),
        el("a", { class: "btn btn-outline", href: `https://github.com/${SITE_CONFIG.githubOwner}/${SITE_CONFIG.githubRepo}`, target: "_blank", rel: "noopener" }, "View source on GitHub \u2197"),
      ]),
      el("div", { class: "hero-stats" }, [
        el("div", {}, [el("div", { class: "hero-stat-num" }, String(modules.length)), el("div", { class: "hero-stat-label" }, "Modules live")]),
        el("div", {}, [el("div", { class: "hero-stat-num" }, String(modules.reduce((sum, m) => sum + m.minutes, 0))), el("div", { class: "hero-stat-label" }, "Minutes of reading")]),
        el("div", {}, [el("div", { class: "hero-stat-num" }, "$0"), el("div", { class: "hero-stat-label" }, "Cost, always")]),
      ]),
    ]),
  ]);
  main.appendChild(hero);

  renderSplitFlap(document.getElementById("heroFlap"), "ZERO TO GENAI");

  const boardSection = el("section", { class: "board-section" }, [
    el("div", { class: "board-inner" }, [
      el("div", { class: "board-heading" }, [
        el("h2", {}, "Departure board"),
        el("span", { class: "board-live" }, [el("span", { class: "dot" }), "live from github"]),
      ]),
      buildBoardTable(modules),
    ]),
  ]);
  main.appendChild(boardSection);
}

function buildBoardTable(modules) {
  const head = el("div", { class: "board-head" }, [
    el("span", {}, "Flight"),
    el("span", {}, "Destination"),
    el("span", {}, "Duration"),
    el("span", {}, "Status"),
    el("span", {}, ""),
  ]);

  const rows = modules.map((mod) => {
    const isDone = state.completed.has(mod.id);
    const statusClass = isDone ? "landed" : "boarding";
    const statusText = isDone ? "landed" : "boarding";
    const row = el(
      "a",
      { class: "board-row", href: `#/module/${mod.id}` },
      [
        el("span", { class: "flight-no" }, mod.flightNo),
        el("span", { class: "destination" }, [
          el("span", { class: "destination-title" }, mod.boardTitle),
        ]),
        el("span", { class: "duration" }, `${mod.minutes} min`),
        el("span", { class: `status ${statusClass}` }, [el("span", { class: "dot" }), statusText]),
        el("span", { class: "check" }, isDone ? "\u2713" : ""),
      ]
    );
    return row;
  });

  return el("div", { class: "board" }, [head, ...rows]);
}

async function renderModule(main, moduleId) {
  renderLoading(main);
  let modules;
  try {
    modules = await fetchModuleList();
  } catch (err) {
    renderError(main, err);
    return;
  }

  const mod = modules.find((m) => m.id === moduleId);
  if (!mod) {
    renderError(main, new Error(`No module found with id "${moduleId}".`));
    return;
  }

  const modIndex = modules.findIndex((m) => m.id === moduleId);
  let markdown;
  try {
    // content is already cached from fetchModuleList's pass, but re-fetch
    // safely handles a cold cache (e.g. direct link to a module page)
    markdown = state.contentCache[mod.filename] || (await fetchRawContentDirect(mod.filename));
  } catch (err) {
    renderError(main, err);
    return;
  }

  main.innerHTML = "";

  const isDone = state.completed.has(mod.id);

  const boardingPass = el("div", { class: "boarding-pass" }, [
    el("div", { class: "bp-left" }, [
      el("span", { class: "bp-airline" }, SITE_CONFIG.siteName),
      el("h1", { class: "bp-title" }, mod.boardTitle),
      el("div", { class: "bp-meta-row" }, [
        el("div", { class: "bp-meta" }, [el("span", { class: "bp-meta-label" }, "Duration"), el("span", { class: "bp-meta-value" }, `${mod.minutes} min`)]),
        el("div", { class: "bp-meta" }, [el("span", { class: "bp-meta-label" }, "Module"), el("span", { class: "bp-meta-value" }, `${modIndex + 1} of ${modules.length}`)]),
      ]),
    ]),
    el("div", { class: "bp-right" }, [
      el("span", { class: "bp-flightno" }, mod.flightNo),
      el("span", { class: `bp-status ${isDone ? "landed" : "boarding"}` }, isDone ? "Landed" : "Boarding"),
    ]),
  ]);

  const backLink = el("a", { class: "back-link", href: "#/" }, "\u2190 Back to departures");

  const tocList = el("div", { class: "toc-route", id: "tocRoute" });
  const toc = el("aside", { class: "toc" }, [el("div", { class: "toc-label" }, "On this flight"), tocList]);

  const articleBody = el("div", { class: "article", id: "articleBody" });

  const completeBar = el("div", { class: "complete-bar", id: "completeBar" });

  const grid = el("div", { class: "reader-grid" }, [toc, el("div", {}, [articleBody, completeBar])]);

  const readerSection = el("section", { class: "reader" }, [
    el("div", { class: "reader-inner" }, [backLink, boardingPass, grid]),
  ]);

  main.appendChild(readerSection);

  // Render markdown -> HTML
  articleBody.innerHTML = marked.parse(markdown);

  // Assign ids to headings + build TOC from h2/h3
  const headings = articleBody.querySelectorAll("h2, h3");
  headings.forEach((h) => {
    const id = slugify(h.textContent);
    h.id = id;
    const link = el("a", { class: "toc-item", href: `#${id}`, style: h.tagName === "H3" ? "padding-left:0.8rem" : "" }, h.textContent);
    tocList.appendChild(link);
  });

  // Wrap code blocks with a small header + copy button, then highlight
  articleBody.querySelectorAll("pre").forEach((pre) => {
    const code = pre.querySelector("code");
    const lang = (code && code.className.match(/language-(\w+)/)) ? code.className.match(/language-(\w+)/)[1] : "text";
    const wrap = el("div", { class: "code-block-wrap" });
    const head = el("div", { class: "code-screen-head" }, [
      el("span", {}, lang),
      el("button", { class: "copy-btn", type: "button" }, "Copy"),
    ]);
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(head);
    wrap.appendChild(pre);

    head.querySelector(".copy-btn").addEventListener("click", () => {
      navigator.clipboard.writeText(code ? code.textContent : pre.textContent);
      const btn = head.querySelector(".copy-btn");
      const original = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = original), 1500);
    });
  });

  if (window.hljs) {
    articleBody.querySelectorAll("pre code").forEach((block) => hljs.highlightElement(block));
  }

  // "Mark as landed" control
  renderCompleteBar(completeBar, mod, modules, modIndex);

  // Scroll-spy for TOC + reading progress bar
  setupScrollSpy(headings);
  window.scrollTo(0, 0);
}

async function fetchRawContentDirect(filename) {
  const { githubOwner, githubRepo, branch, contentPath } = SITE_CONFIG;
  const jsdelivrUrl = `https://cdn.jsdelivr.net/gh/${githubOwner}/${githubRepo}@${branch}/${contentPath}/${filename}`;
  const res = await fetch(jsdelivrUrl);
  const text = await res.text();
  state.contentCache[filename] = text;
  return text;
}

function renderCompleteBar(container, mod, modules, modIndex) {
  container.innerHTML = "";
  const isDone = state.completed.has(mod.id);

  if (isDone) {
    container.appendChild(el("span", { class: "stamp" }, "\u2713 LANDED"));
  } else {
    const btn = el("button", { class: "btn btn-primary", type: "button" }, "Mark as landed \u2713");
    btn.addEventListener("click", () => {
      state.completed.add(mod.id);
      updateXpBadge();
      renderCompleteBar(container, mod, modules, modIndex);
      showToast(`\u2708 Nice — "${mod.boardTitle}" landed.`);
    });
    container.appendChild(btn);
  }

  const nextMod = modules[modIndex + 1];
  if (nextMod) {
    container.appendChild(el("a", { class: "btn btn-outline", href: `#/module/${nextMod.id}` }, `Next: ${nextMod.boardTitle} \u2192`));
  } else {
    container.appendChild(el("a", { class: "btn btn-outline", href: "#/" }, "Back to departures"));
  }
}

function showToast(text) {
  const toast = el("div", { class: "toast" }, text);
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 2800);
}

let activeScrollSpyHandler = null;

function setupScrollSpy(headings) {
  if (activeScrollSpyHandler) {
    window.removeEventListener("scroll", activeScrollSpyHandler);
    activeScrollSpyHandler = null;
  }

  const tocItems = Array.from(document.querySelectorAll(".toc-item"));
  if (!headings.length || !tocItems.length) return;

  const onScroll = () => {
    let currentId = headings[0].id;
    for (const h of headings) {
      if (h.getBoundingClientRect().top < 120) currentId = h.id;
    }
    tocItems.forEach((item) => item.classList.toggle("active", item.getAttribute("href") === `#${currentId}`));
  };
  activeScrollSpyHandler = onScroll;
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

function updateReadingProgress() {
  const bar = document.getElementById("reading-progress");
  const doc = document.documentElement;
  const scrollTop = doc.scrollTop || document.body.scrollTop;
  const scrollHeight = (doc.scrollHeight || document.body.scrollHeight) - doc.clientHeight;
  const pct = scrollHeight > 0 ? Math.min(100, (scrollTop / scrollHeight) * 100) : 0;
  bar.style.width = `${pct}%`;
}
window.addEventListener("scroll", updateReadingProgress, { passive: true });

// ---------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------

function route() {
  const main = document.getElementById("main");
  const hash = location.hash || "#/";
  const moduleMatch = hash.match(/^#\/module\/(.+)$/);

  if (moduleMatch) {
    renderModule(main, decodeURIComponent(moduleMatch[1]));
  } else {
    renderBoard(main);
  }
}

window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", () => {
  if (window.hljs) hljs.configure({ ignoreUnescapedHTML: true });
  const navGithub = document.getElementById("navGithubLink");
  if (navGithub) navGithub.href = `https://github.com/${SITE_CONFIG.githubOwner}/${SITE_CONFIG.githubRepo}`;
  route();
});

# MiniCPM on the Pi: local assistant, MCP tools, Trilium and the Daily Feed

How the always-on MiniCPM setup on the Raspberry Pi works, how to run it, and why it's built this way. The code is the files next to this README; this doc explains it. It started in PiClaude's `llm/` folder (history kept). Everything here was checked against the live setup on 2026-12-07.

## What it does

- **Chat** with a small local model (MiniCPM5-1B) in a browser, on the LAN or anywhere over Tailscale.
- **Tools** the model can call:
  - look things up on the web (Wikipedia search, page text, arXiv);
  - summarize a link;
  - read and search files on the media drive (read-only);
  - save a blog post or paper into Trilium.
- **Daily Feed:** every morning at 07:00 a Trilium note collects:
  - new posts from Hacker News, Lobsters, SRE Weekly and Cloudflare;
  - Hugging Face's top papers, each with a MiniCPM summary.

  Tick **Keep** on an item to move it into Knowledge Base.

## Architecture

```
 browser (LAN: http://dvpi.local:8082, tailnet: https://dvpi-1.tailaae134.ts.net)
    │  API key (LLAMA_API_KEY) required for API and tools
    ▼
┌─ minicpm (llama.cpp server, 8080; host 8082 via chat-proxy) ─────────────────────────────┐
│  model: MiniCPM5-1B Q8_0, 16k context, thinking off, replies ≤ 600 tokens │
│  built-in tools: read_file, file_glob_search, grep_search (read-only)     │
│    sees: /data (= ~/files), /mnt/data (media pool) minus /mnt/data/immich │
│  MCP servers (stdio, spawned by llama-server):                            │
│    "web"     websearch_mcp.py            → web_lookup                     │
│    "trilium" websearch_mcp.py --trilium  → trilium_save ──┐               │
└───────────────────────────────────────────────────────────┼───────────────┘
                                                            │ POST /save {url}
┌─ trilium-saver (saver.py, no published port) ◄────────────┘
│  holds TRILIUM_TOKEN, can only *create* notes             ──► trilium:8080 (ETAPI)
└──────────────────────────────────────────────────────────
┌─ digest (digest.py --daily)
│  07:00: feeds → Daily Feed notes → MiniCPM summaries      ──► minicpm:8080, trilium:8080
│  every 5 min: items with Keep ticked → Knowledge Base
└──────────────────────────────────────────────────────────
```

All three containers use the `ghcr.io/ggml-org/llama.cpp:server` image (arm64). The two sidecars reuse it for its `python3`, so nothing else needs pulling. They're defined in [`docker-compose.yml`](docker-compose.yml), which is deployed to `~/work/llm` on the Pi.

## Files

| File | What it is |
|---|---|
| `docker-compose.yml` | The three services, mounts, networks and llama-server flags. Its header comments explain each mount. |
| `mcp.json` | MCP server list for llama-server: `web` and `trilium` (both run `websearch_mcp.py`). |
| `websearch_mcp.py` | Stdlib-only MCP server (JSON-RPC over stdio). It has the `lookup` tool (search, links, summaries; `summarize` was merged into it); with `--trilium` it serves only a `save` tool that forwards to the sidecar. |
| `saver.py` | trilium-saver sidecar: `POST /save` turns a link into a note. Also a library: `build()` (fetch and clean a page or paper), `attach_pdf()`, `etapi()`, `own_label_note()`. |
| `digest.py` | Daily Feed service: feeds, ranking, Trilium notes, summaries, Keep processing, 14-day retention. |
| `.env` | **Gitignored.** `LLAMA_API_KEY=…`, used by minicpm and digest. |
| `trilium.env` | **Gitignored.** `TRILIUM_TOKEN=…` (ETAPI token "minicpm-saver") and `TRILIUM_PARENT=yXG361TkEjtn` (Knowledge Base). Used by trilium-saver and digest only. |
| `state/` | **Gitignored, Pi only.** `seen.json`: URLs already posted to the Daily Feed. |

Model file on the Pi: `~/work/models/MiniCPM5-1B-Q8_0.gguf` (1.15 GB; SHA256 `0dc76385…7e4c`).

## The model and server settings

- **MiniCPM5-1B, Q8_0.** On the Pi 5's CPU, Q8_0 runs about twice as fast as F16 with no measurable quality loss. Q4_0 would be faster again but noticeably worse.
- **`--chat-template-kwargs '{"enable_thinking":false}'`.** Thinking mode makes a 1B model slow and no better at tool calls.
- **`-c 16384 -np 1 -t 4`:** a 16k context, one request at a time, all 4 cores. While the Daily Feed is writing summaries (about 7 minutes after 07:00), chats wait their turn.
- **`-n 600`:** caps replies. Without it, the model once rambled for 1,058 tokens, about 4.5 minutes.
- **`--jinja`:** needed for correct tool-call parsing. llama.cpp handles MiniCPM's tool format, so SGLang or vLLM isn't needed.
- **Measured speed:** prompt reading at 70–100 tokens/s and writing at 5–7 tokens/s (about 4 tokens/s with a long context). That's about 1.1 GB of RAM, at around 59 °C.

## Tools the model sees

| Tool name in chat | Source | What it does |
|---|---|---|
| `web_lookup` | `websearch_mcp.py` `lookup` | The code routes it: an arXiv link or ID returns the abstract (arXiv API); any other URL returns the page text (6,000 characters at most); anything else is a Wikipedia search (4 article intros). |
| `trilium_save` | `websearch_mcp.py --trilium` → `saver.py` | Saves a link to Trilium (see below). |
| `read_file`, `file_glob_search`, `grep_search` | llama.cpp built-ins (`--tools`) | Read-only file access inside the container. |

`get_info`, a built-in, is left out on purpose: the model kept calling it for web lookups.

**Why tools are shaped this way.** A 1B model is bad at choosing between similar tools. With separate search and fetch tools, it picked the right one for an arXiv link in 4 of 6 runs and for a blog link in 0 of 6. Merging them into one tool, with the URL-or-search decision made in code (`route()`), fixed that. Other lessons:

- **Tool names should say what they're for.** "Summarize" gets picked for summaries, and a generic name doesn't.
- **Every lookup result ends with a short instruction** ("Now answer the user's request directly from it…"). Without it, the model often described the tool call instead of answering.
- **Fixed result count:** the model asked for `max_results=1` and trusted a wrong top hit, so the number of results is set in code.

**Measured tool choice (6 runs each):**

| Request | Score |
|---|---|
| Summarize an arXiv link | 6/6 |
| "Lookup the current ruler of Liechtenstein" | 5–6/6 |
| List files | 6/6 |
| "Add this blog to Trilium <link>" (3 phrasings) | 18/18 |
| "Save this paper" | 6/6 |
| Summarize a blog post | 6/6 used a tool, 5/6 gave a correct answer |
| A bare blog homepage | Still weak |

## Stack tools (`stack_*`, `stack.py`)

**`/pi` (or `/stats`) in the chat** returns `system_status` instantly without the model, through `chat-proxy`
(`chatproxy.py`, which owns host port 8082 and passes everything else through to MiniCPM). Use it when the Pi is
pegged and the model would crawl. It needs the same API key as the chat.

Homelab questions ("what's using the most RAM besides you", "how many episodes of X", "is this song lossless",
"is anything down"). The MCP server `stack` (`websearch_mcp.py --stack`) forwards each call to the
**stack-info** sidecar, which holds the service credentials in `stack.env` (gitignored, chmod 600; copy it to
the Pi next to the compose file) and returns plain text. All tools are read-only.

| Tool | Answers from |
|---|---|
| `system_status` | RAM, CPU, temperature, uptime, disks (flags an unmounted USB drive), top processes by RAM/CPU with their container |
| `containers` (`name`) | running containers with summed RAM/CPU, unhealthy or restarting ones first, stopped ones counted |
| `media_activity` | Jellyfin sessions, Navidrome now playing, qBittorrent downloads |
| `media_library` (`title`) | Jellyfin: seasons, episodes, length, resolution/HDR, audio and subtitle languages per show or movie; totals and recently added |
| `music_library` (`query`) | Navidrome: songs/albums/artists, format, lossless or not, bit depth and sample rate |
| `service_health` | Uptime Kuma monitors (all services are monitored), unhealthy containers |
| `photo_library` | Immich photo/video counts, storage, running jobs |

How it gets the data:
- **Processes:** read from the lanstats collector's `/run/lanstats/system.json`.
- **Which container a process belongs to:** the sidecar runs with `pid: host` and reads `/proc/<pid>/cgroup`. The Pi's memory cgroup is off, so `docker stats` reports 0 B and can't be used.
- **Container names:** from a `docker-socket-proxy` that allows only reading the container list, on an internal network. The raw Docker socket is never mounted.
- **Disks:** read-only bind mounts under `/disks`.
- **MiniCPM itself** is left out of the rankings and reported in a footer line, so the model doesn't have to filter it.
- **A failing source** returns `X: not available (reason)` and doesn't stop the rest of the answer.

`stack.env` keys: `JELLYFIN_API_KEY`, `IMMICH_API_KEY` (an admin key, needed for statistics), `UPTIME_KUMA_API_KEY`, `QBIT_USER`/`QBIT_PASS`, `NAVIDROME_USER`/`NAVIDROME_PASS`.

### LoRA adapters

Trained on the laptop (`train/`), archived on the Pi in `~/work/models/adapters/` as
`minicpm-stack-lora-vN.gguf` (what llama-server loads) plus `minicpm-stack-lora-vN-peft/` (the PEFT folder, for
merging into one GGUF later). `~/work/models/minicpm-stack-lora.gguf` is a symlink to the active version:
`ln -sfn adapters/minicpm-stack-lora-vN.gguf ~/work/models/minicpm-stack-lora.gguf && docker compose restart minicpm`.
The adapter costs ~10% generation and ~25% prompt speed on the Pi; merge it into the model once a version is final.

**Summary adapter** (`minicpm-summary-lora.gguf` → `adapters/minicpm-summary-lora-v2.gguf`) is for the Daily Feed summaries only. It's trained by `train/gen_summ.py` (real articles from the digest's sources, short 2-sentence teacher summaries, plus SKIP on non-article pages). llama-server loads it at scale 0 (`--lora-scaled …:0`), so chat never uses it. `digest.py` looks it up in `/lora-adapters` and sends `lora: [tools 0, summary 1]` with each summary request.

`eval/summ.py` scores the 40 held-out articles, with the teacher judging every claim against the article:

| | error-free | main point |
|---|---|---|
| base | 18% | 70% |
| tools adapter v2 | 28% | 68% |
| summary v1 (dense 65-word targets) | 18% | 80% |
| **summary v2** (2 sentences, ≤45 words) | **52%** | 75% |

Most remaining errors are one misattribution per summary (who did what, a number attached to the wrong thing, a dropped condition), mostly on Hacker News link posts.

## Eval (`eval/`)

`eval/cases.py` holds 122 held-out questions, about 8–10 per tool plus no-tool and two-tool questions. `eval/run.py --url … --label …` sends each one with the 13 tool definitions in `eval/tools.json`, answers tool calls with `train/fakes.py` output, and scores tool choice, argument, answer facts and narration. Run it on the laptop GPU with the same GGUF and flags as the Pi; the full set takes about 30 s.

Baseline (base model, 13 tools, 2026-12-07): **tool choice 45%, argument 65%, answer 39%, narration 5%**, and 2 of 18 no-tool prompts got a tool call. There are two main failure modes:
- **No tool call:** it answers "I don't have access to…" for library, music and web questions (8 of 12 for `media_library`, 6 of 8 for `web_lookup`).
- **Defaulting to `system_status`:** it picks it for container and service-health questions.

To debug a tool on the Pi: `docker exec stack-info python3 /app/stack.py --call media_library '{"title": "x"}'`.

## Saving to Trilium (`trilium_save`)

Ask "add this blog to Trilium <link>" or "save this paper <arXiv link>".

| Link | Result |
|---|---|
| arXiv link or ID | A note with authors, date, link and abstract, plus the PDF attached, in **Knowledge Base → Papers** |
| A link to a PDF | A note with the PDF attached, in **Papers** |
| Any other page | A note with the article text in **Knowledge Base → Blogs**, the folder the Web Clipper also uses |
| Already in the Daily Feed | Ticks **Keep** on that item instead of making a copy |
| Already in Trilium | Replies with where it is |

Notes get the clipper's labels (`#pageUrl`, `#clipType=page`, `#iconClass`) plus `#savedBy=minicpm`.

**How article text is extracted (`saver.clean_html`):**
- It takes the `<article>` or `<main>` block with the most text, because pages like the HF blog have many small `<article>` cards. If no block holds much, it uses the whole `<body>`.
- Only basic tags are kept (headings, paragraphs, lists, code, tables, links). `href` targets must be `http(s)`, and all other attributes are dropped, so no scripts get in.
- A `>` inside a quoted attribute (Tailwind classes like `[&>a]:hidden`) is handled.
- **Limit:** pages that build their text with JavaScript come out nearly empty. Use the browser Web Clipper for those.

## Daily Feed (`digest.py`)

**Trilium layout.** Notes are found by label, not title, and created if missing:

```
Daily Feed (#dailyFeedRoot)                 NN1u4UEmpxmp
├── 2026-12-07 Mon (#feedDay=2026-12-07, book view)
│   ├── 🔥 SRE Weekly: Issue #546            #feedItem #kind=postmortem #pageUrl ~template
│   ├── Hacker News: <story>                 #kind=blog
│   └── 📄 <paper title> [Org]               #kind=paper
└── (template) Feed Item (#feedTemplate)    PuUdfRTZDLzC: promoted boolean "Keep"
Knowledge Base/Blogs  (#clipperInbox)       PbRvS7oDMT9i   ← kept posts
Knowledge Base/Papers (#kbPapers)           gpNs6Esn3ElY   ← kept papers
```

**Sources** (no hardcoded company list, so small companies show up when the community votes them up):

| Source | Rule |
|---|---|
| Hacker News (Algolia API) | Stories over 150 points in the last 24 h, minus news and social domains (`HN_SKIP`); at most 12 |
| Lobsters (RSS) | Tags devops, distributed, scaling, databases, networking; at most 8 |
| SRE Weekly (RSS) | Hand-picked incident writeups; always marked as a postmortem |
| Cloudflare blog (RSS) | Always included, for its outage writeups; at most 3 |
| Hugging Face Daily Papers (API) | Top 10 by upvotes from the latest day with papers (none at weekends, so it looks back up to 4 days) |

**Ordering:** postmortems first (SRE Weekly, plus a keyword match on outage, incident, root cause and similar), then posts, then papers. `seen.json` stops repeats.

**Summaries:**
- Notes are created first, so the feed appears at once. Then MiniCPM writes a 2–3 sentence **Summary (MiniCPM)** for each item, from the article text or the abstract, at about 25 s per item.
- Pages that are JavaScript-only or PDFs get no summary (about 4 of 25 on the first day).
- The summaries come from a 1B model: good for deciding what to read, but read the source before relying on a detail.

**Keep:**
- Tick the Keep checkbox on an item. Within 5 minutes it moves to Blogs or Papers, gets the full article (and the PDF, for papers) below its summary card, loses `#feedItem`, `#keep` and `~template`, and gains `#savedBy=digest`.
- If fetching the full article fails, the item still moves, with a `#keepError` label.

**Retention:** day notes older than 14 days are deleted on every pass. Kept items have already moved out, so they're safe.

## Access

| From | URL | Notes |
|---|---|---|
| LAN or `dvpifi` | `http://dvpi.local:8082` | |
| Anywhere on the tailnet | `https://dvpi-1.tailaae134.ts.net` | `tailscale serve` → `127.0.0.1:8082`. Tailnet only, never `funnel`. |

- Enter the API key in Llama Chat → Settings. Without it the API and tools return 401, though the page itself still loads.
- **After any tool change on the server, reload the page (Ctrl+Shift+R) and start a new chat.** The browser caches the tool list. A stale `web_search` name once caused "404 File Not Found" errors that looked like model failures.
- Turn off Llama Chat's browser-side tools (the JavaScript sandbox and the rest) unless you need them. Extra tools give a 1B model more ways to choose wrong.

## Security model

- **Read-only mounts:** the container sees only read-only mounts. The model's file tools can't write anywhere.
- **No secrets in the minicpm container.** `read_file` can read *any* file in it, and `web_lookup` can send a URL anywhere, so a malicious web page could get the model to leak whatever it can read (prompt injection). So:
  - `~/work` (`.env` files, backups), `~/notes` (the Trilium session secret) and `~/docs` are **not mounted**;
  - `/mnt/data/immich` (photos, plus DB dumps containing password hashes and keys) is hidden by an empty tmpfs mounted over it;
  - the Trilium token lives only in the `trilium-saver` and `digest` containers. The model can only ask the sidecar to save a link: it can't read, edit or delete notes.
  - the service keys in `stack.env` live only in `stack-info`, which runs as `nobody` and exposes fixed read-only tools. minicpm is kept off the `homelab` network, so `web_lookup` can't reach the internal services directly.
- **Known gap:** the minicpm container has `LLAMA_API_KEY` in its environment, which `read_file` could reach (`/proc/self/environ`). The key only protects the API on the LAN and tailnet, so the impact is low.
- **Untrusted HTML:** feed text and fetched pages are escaped or allowlisted before they go into Trilium.

## Operating it

Run these from this repo on the laptop. The SSH key and Pi rules live in PiClaude (`~/PiClaude/dvpi_key`, `~/PiClaude/AGENTS.md`): keep agent work under `~/work`.

```bash
SSH='/usr/bin/ssh -i ~/PiClaude/dvpi_key -o IdentitiesOnly=yes -o BatchMode=yes'
PI="$SSH dvpi@dvpi.local"

# deploy code changes
rsync -a -e "$SSH" {docker-compose.yml,mcp.json,websearch_mcp.py,saver.py,digest.py} dvpi@dvpi.local:work/llm/
$PI 'cd ~/work/llm && docker compose up -d && docker restart minicpm trilium-saver digest'
#   (restart is needed: single-file bind mounts keep the old file after rsync replaces it)

# logs
$PI 'docker logs --tail 50 minicpm'          # MCP warmup lines show "discovered N tools"
$PI 'docker logs --tail 50 digest'           # feed counts, summaries, kept items
$PI 'docker logs --tail 50 trilium-saver'

# self-checks (no network or Trilium needed)
python3 websearch_mcp.py --test && python3 saver.py --test && python3 digest.py --test

# rebuild today's Daily Feed: delete today's day note in Trilium, then
$PI 'rm -f ~/work/llm/state/seen.json; docker restart digest'
```

Tool-choice checks: the measurements above came from small scripts that send a prompt N times to `/v1/chat/completions` with the server's `/tools` list and record which tool was called. They're a good starting point for an eval set.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| The model says it has no tool for the job, or a tool returns 404 | The browser has a stale tool list. Reload with Ctrl+Shift+R and start a new chat. Check that `docker logs minicpm` says "Added 3 MCP tools". |
| The model refuses or narrates instead of answering | 1B model behavior. Start a new chat (it copies its earlier refusals) and put the link in the message. |
| A saved note is empty or junk | The page is built with JavaScript, or its layout is unusual. Use the Web Clipper, or send the link so `clean_html` can be fixed. |
| Daily Feed items are invisible in Trilium | Never put `#archived` on the template: items inherit *every* template label, so they'd be hidden too. |
| A Trilium search returns too many notes | Labels inherited through `~template` match searches. Use `saver.own_label_note()` to find the note that owns a label. |
| Files are gone from `/mnt/data` and there are I/O errors | The USB drives dropped out (most likely power). Run `sudo reboot`, or `sudo umount -l /mnt/data /mnt/hdd && sudo mount -a`, then restart the containers. A powered USB hub is the lasting fix. |
| A Hacker News story has no summary | The page couldn't be read (JavaScript-only or PDF). The card still has the link. |

## Ideas not built yet

- **Brave Search API** in place of Wikipedia, for real web search. Needs a free API key.
- **MiniCPM relevance filter** for Hacker News titles. Points measure popularity, not relevance to you.
- **An eval set and a LoRA fine-tune** for tool use, trained on runs of these exact tools with a larger model as the teacher.
- **Summary on direct saves:** `trilium_save` doesn't add a MiniCPM summary; only the Daily Feed does.

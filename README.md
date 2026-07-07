# thoughts

> [!WARNING]
> **Abandoned.** This project is no longer maintained. Its ideas have been
> superseded by [gbrain](https://github.com/garrytan/gbrain), which is where
> active development continues. Use that instead.

A personal capture-and-build system for shower-thoughts, links, and files.
Drop something in; an agent later figures out what it *is*, breaks it into
its constituent ideas, and weaves it into a growing web of related thoughts.

## Concepts

The whole corpus is the **thought universe**. Two things live in it:

- A **molecule** is one captured thought — a sentence, a URL, a file. It's
  the verbatim, immutable source of truth: a plain markdown file you can
  read and edit in any editor.
- An **atom** is a single self-contained claim *derived* from a molecule.
  A tweet yields one atom; an essay yields many. Atoms are referent-resolved
  ("it" → the actual thing) and de-hedged, which makes them sharp enough to
  embed, search, and link.

Molecules and atoms are both embedded and linked into a similarity graph, so
the universe is navigable by meaning — "what else do I think that's near
*this*?" — not just by date or keyword.

A load-bearing principle: **molecules are preserved; atoms, embeddings, and
links are a derived cache.** Changing how extraction or embedding works is a
*rebuild* (`t rebuild`), never a data migration — so the design can evolve
without risking your captures.

## Relation to RAG

If RAG is *lazy* — keep the corpus dumb and synthesize meaning fresh at query
time, in service of answering a question — then this is its *eager* counterpart:
do the comprehension once at capture (decompose into claims, resolve referents,
link), so the structured universe *is* the product rather than scaffolding for an
answer. It isn't anti-RAG — `t search` is a RAG-style retrieval path — it just
front-loads the work and optimizes for **discovery without a question** (`t
explore`) over question-first answering. In short: its lineage is Zettelkasten /
tools-for-thought, with RAG as one of its read paths, and its bet is that
resolving meaning *once, at capture* beats resolving it *repeatedly, at query*.

## How this compares

All of these are local and plain-text; the hosted options are listed for
contrast.

**Paper notebook** (what this replaces). Instant capture, no retrieval. No
search, no links, you reread it to find anything.

**[Obsidian](https://obsidian.md) / [Logseq](https://logseq.com).** Local
markdown, full editor, manual `[[links]]`. You do the linking. This has no
editor and generates the links.

**Obsidian + [Smart Connections](https://github.com/brianpetro/obsidian-smart-connections).**
Closest equivalent. The plugin embeds notes and surfaces related ones
automatically. It links whole notes; this links the individual claims inside
them. It runs in-app; this runs headless.

**[Mem](https://mem.ai) / [Napkin](https://napkin.one) / [Reflect](https://reflect.app).**
Same auto-linking, hosted, with mobile and chat. Notes live on their servers.

**[Khoj](https://khoj.dev) / RAG tools.** Question-answering over your notes.
This optimizes browsing without a question (`t explore`); `t search` exists,
but there is no answer synthesis.

**[GraphRAG](https://github.com/microsoft/graphrag).** Same extract/link/cluster
pipeline, run as a batch over a fixed corpus for theme summaries. This is
incremental and personal.

Better fits: writing and editing, Obsidian or Logseq; Q&A over notes, Khoj or
[Notion AI](https://www.notion.com/product/ai); hosted with a mobile app, Mem
or Napkin; theme summaries over a fixed corpus, GraphRAG.

## Quick start

```sh
cargo build --release
export PATH="$(pwd)/target/release:$PATH"

t add "shower thought about caching"
t add https://example.com/article
t add tokio-rs/tokio#5234
t add --source file ./paper.pdf

t ls                 # see what you've captured
t triage             # process the inbox now, build atoms + links
t find "caching"     # search the universe by meaning
t explore            # browse the universe with no query
```

By default everything lives under `~/thoughts/`. Override with
`THOUGHTS_DIR`.

## Capture — `t add` (alias `t save`)

```sh
t add "plain text shower thought"
t add a bare multi-word thought                # quotes optional
t add https://example.com/article             # URL — fetched during triage
t add tokio-rs/tokio#5234                      # GitHub issue / PR shorthand
t add https://docs.google.com/document/d/...   # Google Doc
t add --source file ./paper.pdf                # local file
t add --source file ./paper.pdf --note "section 3 is the interesting bit"
t add "idea worth tagging" -t rust -t idea     # tag it (repeatable)
t add "comma form works too" -t rust,idea      # or comma-separated
echo "from a pipe" | t add                     # stdin
```

URL fetching is deferred to triage — `t add` just records the URL. File
captures are stored immediately so the molecule is self-contained.

Tags you set with `-t/--tag` are your own (trimmed and de-duplicated). They are
stored separately from the tags the triage step later suggests, so manual and
machine-generated tags stay distinguishable.

## Inspect — `t ls`

```sh
t ls                # newest first, one line per molecule
t list              # alias for `ls`
t ls <prefix>       # filter by ULID prefix
```

For the full body, `cat $THOUGHTS_DIR/inbox/<ULID>.md`. Molecules are plain
markdown with YAML frontmatter — readable in any editor.

## Triage — build the universe

Triage is the pipeline that moves a molecule from raw capture to a fully
linked part of the universe: fetch any remote content, extract atoms from
the body with an LLM, embed everything, and link it to what's nearby.

```sh
t triage                                 # on-demand: drain the inbox now, with progress
thought-universe-triage                  # daemon: 60s tick, loops forever
thought-universe-triage --once           # single pass, exit (what `t triage` wraps)
thought-universe-triage --interval 30 --max-attempts 5 --max-backoff 1800
```

`Ctrl-C` shuts the daemon down cleanly. Run it as a background service for
hands-off operation, or invoke `--once` / `t triage` from cron / launchd.

LLM atom extraction can be skipped with `THOUGHTS_ENRICH=0`, which parks
molecules at `triaged` (fetched and classified, but not decomposed).

## Recall — `t search` and `t explore`

```sh
t search "distributed consensus"   # semantic kNN over the embedding index
t find "distributed consensus"     # alias for `search`
t search machine learning          # bare words are joined, like `t add`
t search --limit 30 "..."

t explore                          # browse clusters of related nodes, no query
t explore --limit 50
```

`t search` returns the nearest molecules and atoms by meaning. `t explore`
needs no query — it walks the link graph and surfaces clusters of related
nodes (atoms and molecules, clearly labeled) with a theme label per cluster,
for serendipitous browsing of what you've been thinking about.

Search embeds your query with Gemini when reachable (the multimodal primary
space); offline it falls back to the local text-only model and tells you so.

## Rebuild — `t rebuild`

```sh
t rebuild           # re-embed + re-link every atom from the canonical .md files
```

Use this after changing the embedding model or extraction prompt. It rebuilds
the derived index from the atom files **without** re-running the LLM
extractor — "model change = rebuild, not migration."

## Setup — `t doctor` and `t auth-all`

```sh
t doctor       # status + install hints for external tools
t auth-all     # interactive auth for every tool/credential that needs it
```

`t doctor` is read-only — it reports which external dependencies (`gh`,
`yt-dlp` or `uv`, `ffmpeg`, `npx` for the Drive MCP server) are installed and
authenticated, plus whether the Gemini embedding key is present, with
OS-specific install commands for anything missing.

`t auth-all` runs each flow sequentially, skipping anything already valid. It
also walks you through pasting a **Gemini API key** (Google AI Studio,
free-tier), validates it against the live API, and stores it at
`$THOUGHTS_DIR/.gemini-key`. Without a key, embedding/search transparently use
the local text-only model.

## Molecule states

Each molecule carries a state through the pipeline:

| state           | meaning                                                        |
|-----------------|----------------------------------------------------------------|
| `raw`           | freshly captured, not yet processed                            |
| `triaged`       | fetched + classified; body content ready                       |
| `atomized`      | atoms extracted from the body                                  |
| `linked`        | atoms + molecule embedded and linked into the graph (terminal) |
| `needs_auth`    | gated by credentials; the `provider:` field identifies which   |
| `unavailable`   | transient failure, retrying with backoff                       |
| `dead`          | permanently failed (404, malformed, or retry budget exhausted) |

## Supported sources

URLs are auto-routed based on host:

- **GitHub** issues and PRs — plus the `owner/repo#N` shorthand in `t add`
- **Google Drive** — Docs, Sheets, Slides, files. Public sharing works
  without setup; private content requires `t auth-all` to authorize the
  Drive MCP server
- **Video / social** — YouTube, TikTok, Instagram, Facebook, Twitter/X,
  Vimeo, Twitch, Reddit video, SoundCloud, Apple Podcasts, Spotify
- **Anything else** — read as a generic web page

Plain text and files (`--source file`) are captured as-is. Whatever the
source, extraction normalizes it to text before atoms are made — so the
universe is media-agnostic.

## Layout

| Path                                | What lives there                          |
|-------------------------------------|-------------------------------------------|
| `$THOUGHTS_DIR/inbox/`              | captured molecules (markdown + frontmatter)|
| `$THOUGHTS_DIR/universe/atoms/`     | derived atoms, one `.md` per atom          |
| `$THOUGHTS_DIR/universe/blobs/`     | content-addressed fetched-content store    |
| `$THOUGHTS_DIR/universe/index/`     | derived embedding + link-graph index (LanceDB) |
| `$THOUGHTS_DIR/.gemini-key`         | Gemini API key (written by `t auth-all`)   |

Everything under `universe/` except `blobs/` is a rebuildable cache; `inbox/`
and `blobs/` are the preserved source of truth.

## Environment

| Variable                  | Purpose                                                 |
|---------------------------|---------------------------------------------------------|
| `THOUGHTS_DIR`            | Data root (default `$HOME/thoughts`)                    |
| `THOUGHTS_ENRICH`         | Set to `0` to skip LLM atom extraction (park at `triaged`) |
| `JINA_API_KEY`            | Optional Jina Reader key for higher rate limits         |
| `THOUGHTS_MCP_GDRIVE`     | Set to `0` to disable the Drive MCP path                |
| `THOUGHTS_MCP_GDRIVE_CMD` | Override the Drive MCP server spawn command             |

The Gemini key is **file-only** (`$THOUGHTS_DIR/.gemini-key`) — there is no
environment-variable fallback for it.

## Cost

Capture and fetching are **free** — every fetcher uses a local tool or a free
anonymous tier (GitHub via `gh`, Drive via the MCP server, video via
`yt-dlp`, generic pages via [Jina Reader](https://jina.ai/reader/)'s
anonymous tier — set `JINA_API_KEY` for higher limits).

Enrichment adds two cheap things:

- **Atom extraction** runs the `claude` CLI (Haiku) once per molecule —
  roughly **$0.003 per molecule**, bounded by your capture rate, and
  skippable with `THOUGHTS_ENRICH=0`.
- **Embeddings** use Gemini's free-tier key when present, and a **local**
  model (no API cost) always — so search works offline regardless.

## For contributors

Rust 2024, sync CLI + async (tokio) daemon. Key starting points:

| File                                 | Responsibility                                  |
|--------------------------------------|-------------------------------------------------|
| `src/main.rs`                        | the `t` binary: every subcommand                |
| `src/bin/thought-universe-triage.rs` | the daemon + triage state machine               |
| `src/extraction.rs`                  | molecule → atoms (pluggable LLM extractor seam) |
| `src/embedding.rs`                   | dual-space embeddings (Gemini + local fallback) |
| `src/index.rs`                       | embedding store + HNSW-inspired link graph      |

Design decisions and invariants are documented as Rust doc comments next to
the code they govern (e.g. the embedding wire protocol and the dual-space
"modality asymmetry" rule live in `src/embedding.rs`), and pinned by tests —
rather than in separate design docs that drift.

## Roadmap

| Thread                                                 | Status      |
|--------------------------------------------------------|-------------|
| `t add` for text / URL / file                          | done        |
| GitHub, Google Drive (public + MCP), yt-dlp, Jina      | done        |
| `t ls` / `t list` with optional prefix filter          | done        |
| `t doctor` and `t auth-all` (incl. Gemini key)         | done        |
| Triage daemon with retry budget                        | done        |
| `t triage` on-demand round with progress               | done        |
| Atom extraction (Haiku, per molecule)                  | done        |
| Dual embeddings (Gemini primary + local fallback)      | done        |
| Link graph + `t search` / `t find` / `t explore`       | done        |
| `t rebuild` (re-embed + re-link from atom files)       | done        |
| Concept-tier "particles" (Sonnet synthesis pages)      | planned     |
| LLM-verified links (beyond embedding similarity)       | planned     |
| Gmail / Calendar MCP integrations                      | planned     |

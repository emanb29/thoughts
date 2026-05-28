# thoughts

A personal capture-and-triage system for shower-thoughts, links, and files.
Drop something in; let an agent figure out what to do with it later.

The unit of capture is a **molecule**. The whole corpus is the **thought
universe**.

## Quick start

```sh
cargo build --release
export PATH="$(pwd)/target/release:$PATH"

t add "shower thought about caching"
t add https://example.com/article
t add tokio-rs/tokio#5234
t add --source file ./paper.pdf

t ls                            # see what you've captured
thought-universe-triage --once  # process the inbox now
```

By default everything lives under `~/thoughts/`. Override with
`THOUGHTS_DIR`.

## Capture — `t add`

```sh
t add "plain text shower thought"
t add https://example.com/article             # URL — fetched by the daemon
t add tokio-rs/tokio#5234                     # GitHub issue / PR shorthand
t add https://docs.google.com/document/d/...  # Google Doc
t add --source file ./paper.pdf               # local file
t add --source file ./paper.pdf --note "section 3 is the interesting bit"
echo "from a pipe" | t add                    # stdin
```

URL fetching is deferred to the triage daemon — `t add` just records the
URL. File captures are stored immediately so the molecule is
self-contained.

## Inspect — `t ls`

```sh
t ls                # newest first, one line per molecule
t list              # alias for `ls`
t ls <prefix>       # filter by ULID prefix
```

For the full body, `cat $THOUGHTS_DIR/inbox/<ULID>.md`. Molecules are
plain markdown with YAML frontmatter — readable in any editor.

## Setup — `t doctor` and `t auth-all`

```sh
t doctor       # status + install hints for external tools
t auth-all     # interactive auth for every tool that needs it
```

`t doctor` is read-only — it tells you which external dependencies (`gh`,
`yt-dlp` or `uv`, `ffmpeg`, `npx` for the Drive MCP server) are installed
and authenticated, with OS-specific install commands for anything missing.

`t auth-all` runs each tool's auth flow sequentially. Already-authenticated
tools are skipped.

## Triage — `thought-universe-triage`

```sh
thought-universe-triage                  # 60s tick, loops forever
thought-universe-triage --once           # single pass, exit
thought-universe-triage --interval 30 --max-attempts 5 --max-backoff 1800
```

`Ctrl-C` shuts down cleanly. Run it as a background service for hands-off
operation, or invoke `--once` from cron / launchd.

## What you'll see in `t ls`

Each molecule has a state:

| state         | meaning                                                       |
|---------------|---------------------------------------------------------------|
| `raw`         | freshly captured, not yet processed                           |
| `triaged`     | processed successfully                                        |
| `needs_auth`  | gated by credentials; the `provider:` field identifies which  |
| `unavailable` | transient failure, retrying with backoff                      |
| `dead`        | permanently failed (404, malformed, or retry budget exhausted)|

## Supported sources

URLs are auto-routed based on host:

- **GitHub** issues and PRs — plus the `owner/repo#N` shorthand in `t add`
- **Google Drive** — Docs, Sheets, Slides, files. Public sharing works
  without setup; private content requires `t auth-all` to authorize the
  Drive MCP server
- **Video / social** — YouTube, TikTok, Instagram, Facebook, Twitter/X,
  Vimeo, Twitch, Reddit video, SoundCloud, Apple Podcasts, Spotify
- **Anything else** — read as a generic web page

Plain text and files (`--source file`) are captured as-is.

## Layout

| Path                                | What lives there                   |
|-------------------------------------|------------------------------------|
| `$THOUGHTS_DIR/inbox/`              | freshly captured molecules         |
| `$THOUGHTS_DIR/universe/blobs/`     | content-addressed blob store       |
| `$THOUGHTS_DIR/universe/molecules/` | triaged molecules (future)         |

## Environment

| Variable                  | Purpose                                                 |
|---------------------------|---------------------------------------------------------|
| `THOUGHTS_DIR`            | Data root (default `$HOME/thoughts`)                    |
| `JINA_API_KEY`            | Optional Jina Reader key for higher rate limits         |
| `THOUGHTS_MCP_GDRIVE`     | Set to `0` to disable the Drive MCP path                |
| `THOUGHTS_MCP_GDRIVE_CMD` | Override the Drive MCP server spawn command             |

## Cost

The shipped feature set is **free to run**. Every fetcher uses either a
local tool or a free anonymous tier:

- GitHub via your existing `gh` install — free
- Google Drive via the MCP server — free (uses your Google account)
- Video / social via `yt-dlp` — free
- Generic web pages via [Jina Reader](https://jina.ai/reader/)'s
  anonymous tier — free up to 20 requests / minute. Set
  `JINA_API_KEY=jina_...` (1M free tokens on signup) for higher rate
  limits or paid usage.

Planned future tiers introduce optional LLM-powered processing:

| Tier | Cadence            | Model     | Rough cost                       |
|------|--------------------|-----------|----------------------------------|
| 0    | every tick         | none      | $0 — what ships today            |
| 1    | once per molecule  | Haiku 4.5 | ~$0.003 per molecule             |
| 2    | weekly batch       | Sonnet    | bounded by corpus, not capture   |

Embeddings, when added, run locally — no API cost.

## Roadmap

| Thread                                                 | Status      |
|--------------------------------------------------------|-------------|
| `t add` for text / URL / file                          | done        |
| GitHub, Google Drive (public + MCP), yt-dlp, Jina      | done        |
| `t ls` / `t list` with optional prefix filter          | done        |
| `t doctor` and `t auth-all`                            | done        |
| Triage daemon with retry budget                        | done        |
| Tier 1 (Haiku per-molecule atom extraction)            | planned     |
| File moves `inbox/` → `universe/molecules/` on triage  | planned     |
| `t auth refresh <provider>` re-triage trigger          | planned     |
| Local embeddings for link-candidate retrieval          | planned     |
| Gmail / Calendar MCP integrations                      | planned     |

# thoughts

A personal "memory pool" for shower-thoughts and ideas. Drop a thought in,
let an agent figure out what to do with it later.

## Concepts

The whole system is the **thought universe**. The unit of capture is a
**molecule** — one captured thought as it arrived (a string, a URL, a file).
Triage may later decompose a molecule into finer-grained **atoms** (claims,
quotes, distinct ideas in a longer page), or synthesize multiple molecules
into a concept page.

## Layout

| Path                          | What lives there                                    |
|-------------------------------|-----------------------------------------------------|
| `$THOUGHTS_DIR/inbox/`              | freshly captured molecules awaiting triage          |
| `$THOUGHTS_DIR/universe/blobs/`     | content-addressed blob store (`<sha256>` filenames) |
| `$THOUGHTS_DIR/universe/molecules/` | (future) triaged molecules                          |

By default, `$THOUGHTS_DIR` is `$HOME/thoughts`

## Binaries

- **`t`** — the capture CLI. Terse on purpose; it's what you reach for to drop
  a thought into your thought universe.
- **`thought-universe-triage`** — the background daemon. Runs periodically to triage your inbox.

Build with `cargo build --release`; binaries land in `target/release/`.

## Capture (`t`)

```sh
t add "shower thought about caching"          # plain text -> source=manual
t add https://example.com/article             # auto-detects -> source=url
t add https://example.com/x --note "why I saved this"
t add --source file ./paper.pdf               # hashes + copies to pool/blobs
t add --source file ./paper.pdf --note "section 3 is the interesting bit"
echo "from a pipe" | t add                    # stdin if no positional
```

Every capture writes a [ULID](https://github.com/ulid/spec)-named markdown file with YAML frontmatter to
`$THOUGHTS_DIR/inbox/<ULID>.md`. URL fetching is **deferred to the daemon**;
file captures hash immediately so the molecule is self-contained.

## Inspect (`t`)

```sh
t ls                         # newest first, one line per molecule
t list                       # alias for `ls`
t ls <prefix>                # filter by ULID prefix (one match or many)
```

For full molecule detail, just `cat $THOUGHTS_DIR/inbox/<ULID>.md` — the
file format is plain markdown with YAML frontmatter.

## Setup (`t`)

```sh
t doctor                     # diagnose: which external tools are installed + authed
t auth-all                   # interactively auth every dependency that needs it
                             #   (currently gh + Google Drive MCP server)
                             #   already-authed tools are skipped
```

`t doctor` is read-only diagnostic — version, auth state, and OS-specific
install hints for anything missing. `t auth-all` is the "do the rest of the
setup" companion — it shells out to each tool's own auth subcommand
sequentially, inheriting stdio so you can interact directly. Browser
opening is delegated to each tool, with a platform-aware `open_url` helper
(`open` on macOS, `xdg-open` on Linux, `wslview`/`cmd.exe` on WSL, `start`
on Windows) available for any future tools that just print a URL.

## Triage daemon (`thought-universe-triage`)

A long-lived tokio process that polls `inbox/` + `pool/molecules/` and
classifies each `raw` molecule. Currently does Tier 0 work only (mechanical,
no LLM).

```sh
thought-universe-triage                       # default 60s tick, loops forever
thought-universe-triage --once                # single tick, exits
thought-universe-triage --interval 30 --max-backoff 1800 --fetch-timeout 60
```

`Ctrl-C` shuts down cleanly.

### State machine

| state         | meaning                                                                                                                          |
|---------------|----------------------------------------------------------------------------------------------------------------------------------|
| `raw`         | freshly captured, never attempted                                                                                                |
| `triaged`     | fetch + mechanical processing succeeded                                                                                          |
| `needs_auth`  | gated by credentials; tagged with `provider:` so refreshing one cred set unblocks every molecule for that provider               |
| `unavailable` | transient or ambiguous failure (5xx, timeout, Jina 451). Retries with backoff; tracks `attempts` and `first_attempt_at`          |
| `dead`        | either an explicit "gone" signal (direct 404/410), a malformed molecule, or `unavailable` exhausted its `--max-attempts` budget  |

Retry schedule for `unavailable`: `10min × 2^(attempts-1)`, capped at
`--max-backoff` (default 24h). Default `--max-attempts` is 8, giving each
URL roughly 2 days of intermittent retries before being declared dead.
Dead molecules keep `attempts` and `first_attempt_at` for forensics so
you can tell at-a-glance whether something died on first contact or
exhausted a real retry budget.

### Fetcher dispatch (current + planned)

- **[gh CLI](https://cli.github.com/)** for `github.com/<owner>/<repo>/(issues|pull)/<N>`.
  Uses your local `gh auth login`, so private repos work transparently.
  Output stores the issue/PR header (title, state, author, labels) plus the
  body. URL paths other than `/issues/N` or `/pull/N` (repo roots,
  discussions, commits, blob views) fall through to Jina.
- **Google Drive** for `docs.google.com/{document,spreadsheets,presentation}/d/<ID>`
  and `drive.google.com/file/d/<ID>` (plus the `open?id=<ID>` alias). Two
  paths, with MCP preferred when configured:
  - **MCP** (`gdrive-mcp`): handles public *and* private content via a
    long-lived child-process MCP server. **Preferred by default** — the
    daemon attempts the spawn on every startup. First-time OAuth handshake
    required (run `npx -y @modelcontextprotocol/server-gdrive auth` once).
    Once authed, MCP carries every subsequent Drive fetch. If the spawn
    or initialize fails for any reason (no `npx`, no creds, server
    crash), the daemon silently falls back to the public-export path
    and logs which path it ended up on. Opt out entirely with
    `THOUGHTS_MCP_GDRIVE=0`. Override the spawn command with
    `THOUGHTS_MCP_GDRIVE_CMD="..."` to swap to a different MCP server
    (the upstream reference is deprecated but still functional). Built on
    Anthropic's [`rmcp`](https://crates.io/crates/rmcp) Rust SDK; the
    server is spawned once and kept warm for the daemon's lifetime.
  - **Public-export fallback** (`gdrive`): used when MCP is opted out or
    unavailable. No auth, uses Google's `/export?format=...` endpoints.
    Public-share-link content only; private content →
    `needs_auth(google_drive)`.
  Google Docs come back as markdown, Sheets as CSV, Slides as PDF
  (stored as attached). Folder URLs fall through to Jina.
- **`yt-dlp`** (direct or `uvx` fallback) for video / social / audio
  hosts: youtube, tiktok, instagram, facebook, twitter/x, vimeo, twitch,
  v.redd.it, soundcloud, apple_podcasts, spotify (metadata-only). Pulls
  metadata + captions (VTT → plain text) + thumbnails (<2 MB).
- **[Jina Reader](https://jina.ai/reader/)** for everything else. Returns
  LLM-ready markdown (title, source URL, published time, extracted body).
  Anonymous first; falls back to the API key on rate-limit (429) or payment
  (402) responses to preserve the key's token quota.

#### Capture shortcuts

`t add` accepts the canonical GitHub reference shorthand and expands it:

```sh
t add tokio-rs/tokio#5234            # -> source=url, origin=https://github.com/tokio-rs/tokio/issues/5234
```

The original `owner/repo#N` form is preserved in the molecule body. The
triage daemon normalizes via `/issues/N`; if the number is actually a PR,
the dispatch automatically falls back to `gh pr view`.

Set `JINA_API_KEY=jina_...` to enable the fallback. Without it, the daemon
runs on Jina's anonymous tier (20 RPM), which is plenty for personal capture
rates. Get a free key at https://jina.ai/reader/.

Failed-on-auth URLs get a provider tag (`google_drive`, `github_private`,
`tiktok`, `facebook`, or falls back to the bare host).

> Caveat: Jina returns HTTP 451 for any upstream 4xx/5xx it can't extract
> from, which collapses real 404s and transient 503s into the same response.
> The daemon routes 451 to `unavailable` (not `dead`), so genuinely transient
> failures recover within the retry budget while real 404s eventually flow
> through to `dead` after `--max-attempts`.

## Cost model (planned)

| Tier | Cadence            | Model       | Cost shape                       |
|------|--------------------|-------------|----------------------------------|
| 0    | Every tick         | none        | $0 — fetch / hash / classify     |
| 1    | Once per molecule  | Haiku 4.5   | ~$0.003 per molecule             |
| 2    | Weekly batch       | Sonnet      | bounded by corpus, not capture   |

Embeddings (when added) run locally via `fastembed-rs` or `candle` — no API.

## Status

| Thread                                                 | Status      |
|--------------------------------------------------------|-------------|
| `t add` for text / URL / file                          | done        |
| `t ls` / `t list` with optional prefix filter          | done        |
| Triage daemon (Tier 0)                                 | done        |
| Tier 1 (Haiku atom extraction)                         | not started |
| File moves `inbox/` → `pool/molecules/` on `triaged`   | not started |
| `t auth refresh <provider>` re-triage trigger          | not started |
| Local embeddings for link-candidate retrieval          | not started |

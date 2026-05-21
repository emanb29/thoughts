# thoughts

A personal "memory pool" for shower-thoughts and ideas. Drop a thought in,
let an agent figure out what to do with it later.

## Vocabulary

The whole system is the **thought universe**. The unit of capture is a
**molecule** — one captured thought as it arrived (a string, a URL, a file).
Triage may later decompose a molecule into finer-grained **atoms** (claims,
quotes, distinct ideas in a longer page), or synthesize multiple molecules
into a concept page.

## Layout

| Path                          | What lives there                                    |
|-------------------------------|-----------------------------------------------------|
| `~/src/thoughts/`             | source (this repo)                                  |
| `~/thoughts/inbox/`           | freshly captured molecules awaiting triage          |
| `~/thoughts/pool/blobs/`      | content-addressed blob store (`<sha256>` filenames) |
| `~/thoughts/pool/molecules/`  | (future) triaged molecules                          |

Override the data root with `$THOUGHTS_DIR`.

## Binaries

Two binaries, deliberately asymmetric:

- **`t`** — the capture CLI. Terse on purpose; it's what you reach for to drop
  a thought into the universe.
- **`thought-universe-triage`** — the background daemon. Verbose on purpose;
  it shows up in process lists and systemd units where ambiguity is bad.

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

Every capture writes a ULID-named markdown file with YAML frontmatter to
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

| state         | meaning                                                                                                            |
|---------------|--------------------------------------------------------------------------------------------------------------------|
| `raw`         | freshly captured, not yet processed (or backed off after a transient failure)                                      |
| `triaged`     | fetch + mechanical processing succeeded                                                                            |
| `needs_auth`  | gated by credentials; tagged with `provider:` so refreshing one cred set unblocks every molecule for that provider |
| `dead`        | 404 / DNS / definitively gone — no more retries                                                                    |

Backoff for transient failures is exponential (`60s * 2^attempts`, capped at
`--max-backoff`).

### Fetcher dispatch (current + planned)

- Plain HTTP via `reqwest` — current default for URL molecules
- `yt-dlp` for known social/video hosts (planned)
- `gh` CLI for GitHub PRs / issues (planned)
- Drive API for `drive.google.com` (planned)

Failed-on-auth URLs get a provider tag (`google_drive`, `github_private`,
`tiktok`, `facebook`, or falls back to the bare host).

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

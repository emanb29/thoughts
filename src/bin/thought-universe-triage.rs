use std::io::IsTerminal;
use std::path::Path;
use std::time::Duration;

use clap::Parser;
use eyre::{Context, Result};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use reqwest::{StatusCode, redirect::Policy};
use thoughts::{
    Attachment, AttachmentKind, Author, Comment, ContentType, Extraction, Molecule, blobs_dir,
    gdrive_credentials_path, gdrive_oauth_keys_path, hash_bytes, now_rfc3339_seconds,
    parse_molecule, scan_molecules, store_blob, store_extraction, thoughts_dir, write_molecule,
};
use thoughts::extraction::{AtomExtractor, PROMPT_VERSION, enrich_enabled};
use thoughts::embedding::DualEmbedder;
use thoughts::index::IndexStore;
#[cfg(test)]
use thoughts::index::InMemoryIndex;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::time::{MissedTickBehavior, interval};

const STATE_RAW: &str = "raw";
const STATE_TRIAGED: &str = "triaged";
/// Tier-1 LLM extraction has run; atoms are stored in `universe/atoms/`.
/// Separate from `linked` so a link rebuild never re-pays for extraction.
const STATE_ATOMIZED: &str = "atomized";
/// Atoms are embedded and similarity edges are computed in the link graph.
/// Terminal "done" state in the v1 pipeline.
const STATE_LINKED: &str = "linked";
const STATE_NEEDS_AUTH: &str = "needs_auth";
const STATE_DEAD: &str = "dead";
const STATE_UNAVAILABLE: &str = "unavailable";

/// Base backoff between retries while in `unavailable`. 10 minutes is the
/// floor; each attempt doubles up to `--max-backoff`.
const BACKOFF_BASE_SECS: u64 = 600;

#[derive(Parser)]
#[command(name = "thought-universe-triage", about = "Thought-universe triage daemon", version)]
struct Cli {
    /// Run a single tick and exit instead of looping forever.
    #[arg(long)]
    once: bool,
    /// Tick interval in seconds.
    #[arg(long, default_value_t = 60)]
    interval: u64,
    /// Cap on backoff between retries, in seconds. Default 24 hours.
    #[arg(long, default_value_t = 86_400)]
    max_backoff: u64,
    /// Number of failed attempts before transitioning unavailable -> dead.
    #[arg(long, default_value_t = 8)]
    max_attempts: u32,
    /// HTTP fetch timeout, in seconds.
    #[arg(long, default_value_t = 30)]
    fetch_timeout: u64,
}

#[derive(Debug)]
enum Outcome {
    /// Successful triage. `blob` is the markdown rendering of the
    /// extraction (the primary, human-readable blob); `blob_json` is the
    /// structured JSON. For URL captures both are populated; for file /
    /// manual / etc. both are None and the existing molecule.blob is left
    /// untouched.
    Triaged {
        blob: Option<String>,
        blob_json: Option<String>,
    },
    NeedsAuth { provider: String },
    /// Definitively gone -- no retry. Used only when the source explicitly
    /// says so (direct 404/410 on the target) or the molecule itself is
    /// malformed beyond repair.
    Dead { reason: String },
    /// Transient or ambiguous failure -- retry with backoff. Promoted to
    /// `Dead` once attempts exceeds `--max-attempts`.
    Unavailable { reason: String },
    /// Atom extraction completed for the triaged -> atomized transition.
    /// `atom_count` is the number of atoms written (0 is valid -- some
    /// molecules have no extractable claims).
    Atomized { atom_count: usize },
    /// Atoms are embedded and similarity edges are computed in the link graph.
    /// Terminal "done" state in the v1 pipeline.
    /// `node_count` is the number of nodes upserted (atoms + 1 for the molecule).
    Linked { node_count: usize },
}

/// How often the periodic full-relink + backfill pass runs. Default: 7 days.
/// The pass is skipped when `THOUGHTS_ENRICH=0` (enrichment disabled).
const RELINK_INTERVAL_SECS: u64 = 7 * 24 * 3600;

struct Ctx {
    client: reqwest::Client,
    max_backoff: Duration,
    max_attempts: u32,
    /// Optional Jina Reader API key. We try anonymous first to preserve the
    /// key's token quota; only fall back to the key when the anonymous request
    /// is rejected for rate-limit or payment reasons.
    jina_key: Option<String>,
    /// Which yt-dlp invocation path is usable on this host (direct, uvx, or
    /// not available). Computed once at startup; the dispatcher consults it
    /// per-fetch.
    yt_dlp_mode: thoughts::doctor::YtDlpMode,
    /// Optional Google Drive MCP server. Spawned once at daemon startup and
    /// kept alive for the daemon's lifetime; cleanup happens implicitly when
    /// the daemon process exits and the child process pipe closes.
    /// `None` means MCP wasn't enabled (THOUGHTS_MCP_GDRIVE unset) or the
    /// spawn / initialize failed -- Drive URLs fall through to the public-
    /// export path in that case.
    mcp_gdrive: Option<std::sync::Arc<rmcp::service::RunningService<rmcp::service::RoleClient, ()>>>,
    /// Atom extractor used for the triaged -> atomized pipeline stage. Injected
    /// so tests can substitute a deterministic FakeExtractor without spawning
    /// a real LLM.
    extractor: std::sync::Arc<dyn AtomExtractor>,
    /// Dual embedder used for the atomized -> linked pipeline stage. Injected
    /// so tests can substitute deterministic FakeEmbedders.
    embedder: std::sync::Arc<DualEmbedder>,
    /// Index store for vector nodes + link-graph edges. Injected so tests can
    /// use InMemoryIndex without touching the filesystem.
    index: std::sync::Arc<dyn IndexStore>,
    /// Timestamp of the last full relink + backfill pass. `None` = never run.
    /// Guarded by a Mutex so `tick` can read + update without `&mut Ctx`.
    last_relink_at: tokio::sync::Mutex<Option<std::time::Instant>>,
    /// Interval override for testing (seconds). `None` = use RELINK_INTERVAL_SECS.
    relink_interval_secs: Option<u64>,
}

#[tokio::main]
async fn main() -> Result<()> {
    color_eyre::install()?;
    let cli = Cli::parse();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(cli.fetch_timeout))
        .redirect(Policy::limited(5))
        .user_agent(concat!("thought-universe-triage/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("building reqwest client")?;

    let jina_key = std::env::var("JINA_API_KEY").ok().filter(|s| !s.is_empty());

    // Prereq banner -- ground truth for what fetchers will work this run.
    // Same data the `t doctor` command shows, condensed into one line.
    let prereqs = thoughts::doctor::check_all();
    eprintln!("triage: prereqs: {}", thoughts::doctor::startup_summary(&prereqs));
    eprintln!(
        "triage: jina key: {}",
        if jina_key.is_some() {
            "present (fallback on rate-limit / payment)"
        } else {
            "absent (anonymous tier only)"
        }
    );

    let yt_dlp_mode = thoughts::doctor::yt_dlp_mode();

    let mcp_gdrive = match resolve_gdrive_mcp_cmd() {
        None => {
            eprintln!("triage: gdrive-mcp: opted out (THOUGHTS_MCP_GDRIVE=0); using public-export path");
            None
        }
        Some(argv) => match spawn_gdrive_mcp(&argv).await {
            Ok(svc) => {
                eprintln!("triage: gdrive-mcp: connected ({})", argv.join(" "));
                Some(std::sync::Arc::new(svc))
            }
            Err(e) => {
                eprintln!(
                    "triage: gdrive-mcp: falling back to public-export path ({e})"
                );
                None
            }
        },
    };

    // Log enrichment status.
    if enrich_enabled() {
        eprintln!("triage: enrichment: enabled (triaged -> atomized via claude-haiku-4-5)");
    } else {
        eprintln!("triage: enrichment: disabled (THOUGHTS_ENRICH=0; molecules park at triaged)");
    }

    let extractor: std::sync::Arc<dyn AtomExtractor> =
        std::sync::Arc::new(thoughts::extraction::ClaudeCliExtractor::default());

    // Dual embedder: primary = Gemini (reads key from $THOUGHTS_DIR/.gemini-key
    // at embed time; missing key defers vectors to gemini-pending backfill).
    // Secondary = local fastembed BGE model (downloads ONNX weights on first run,
    // then cached offline).
    let embedder = std::sync::Arc::new(DualEmbedder {
        primary: Box::new(thoughts::embedding::GeminiEmbedder::default()),
        secondary: Box::new(
            thoughts::embedding::FastembedEmbedder::new(
                thoughts::embedding::FastembedEmbedder::DEFAULT_MODEL,
            )
            .context("initialising local fastembed embedder")?,
        ),
    });

    // Persistent LanceDB index: stores the dual-space vector index and
    // link-graph edges on disk (a derived, rebuildable cache).
    let index: std::sync::Arc<dyn IndexStore> = std::sync::Arc::new(
        thoughts::index::LanceDbIndex::open(thoughts::index_dir(&thoughts::thoughts_dir()))
            .context("opening LanceDB index")?,
    );

    let ctx = Ctx {
        client,
        max_backoff: Duration::from_secs(cli.max_backoff),
        max_attempts: cli.max_attempts,
        jina_key,
        yt_dlp_mode,
        mcp_gdrive,
        extractor,
        embedder,
        index,
        last_relink_at: tokio::sync::Mutex::new(None),
        relink_interval_secs: None,
    };

    if cli.once {
        return run_once(&ctx).await;
    }

    let mut ticker = interval(Duration::from_secs(cli.interval));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
    eprintln!(
        "triage: polling every {}s (THOUGHTS_DIR={})",
        cli.interval,
        thoughts_dir().display()
    );

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                if let Err(e) = tick(&ctx).await {
                    eprintln!("triage: tick error: {e:#}");
                }
            }
            _ = tokio::signal::ctrl_c() => {
                eprintln!("triage: shutdown");
                return Ok(());
            }
        }
    }
}

/// Classify an `Outcome` into a human-readable result line and the next state
/// string (for deciding whether to continue draining).
///
/// Returns `(state_str, result_line)` where `state_str` is the state the
/// molecule will be in after `apply()` resolves the outcome.
fn outcome_display(outcome: &Outcome, id_short: &str, max_attempts: u32, attempts_before: u32) -> (String, String) {
    match outcome {
        Outcome::Triaged { .. } => (
            STATE_TRIAGED.to_string(),
            format!("✓ {id_short} triaged"),
        ),
        Outcome::Atomized { atom_count } => (
            STATE_ATOMIZED.to_string(),
            format!("✓ {id_short} atomized ({atom_count} atoms)"),
        ),
        Outcome::Linked { node_count } => (
            STATE_LINKED.to_string(),
            format!("✓ {id_short} linked ({node_count} edges)"),
        ),
        Outcome::NeedsAuth { provider } => (
            STATE_NEEDS_AUTH.to_string(),
            format!("! {id_short} needs_auth ({provider})"),
        ),
        Outcome::Dead { reason } => (
            STATE_DEAD.to_string(),
            format!("✗ {id_short} dead ({})", reason.lines().next().unwrap_or("")),
        ),
        Outcome::Unavailable { reason } => {
            let next_attempts = attempts_before.saturating_add(1);
            let state = if next_attempts >= max_attempts {
                STATE_DEAD.to_string()
            } else {
                STATE_UNAVAILABLE.to_string()
            };
            (state, format!("… {id_short} unavailable (will retry): {}", reason.lines().next().unwrap_or("")))
        }
    }
}

/// Returns true when the state string represents a state where the drain loop
/// should continue to the next pipeline phase.
fn is_forward_state(state: &str) -> bool {
    matches!(state, STATE_TRIAGED | STATE_ATOMIZED)
}

/// One on-demand triage round: drain each actionable molecule through all
/// pipeline phases in a single pass, with rich progress output.
///
/// Unlike `tick()` (which advances each molecule by exactly one state per call),
/// `run_once` fully drains each molecule — raw → triaged → atomized → linked —
/// in sequence before moving on. This is appropriate for interactive use where
/// the user wants to see the full outcome immediately.
///
/// Progress UX:
/// - TTY: MultiProgress with an overall bar (molecules) + per-phase spinner.
/// - Non-TTY (piped/CI): plain per-molecule result lines on stderr.
///
/// Does NOT run `tick_periodic` (the 7-day full relink); that remains
/// daemon-scheduled only.
async fn run_once(ctx: &Ctx) -> Result<()> {
    let root = thoughts_dir();
    let paths = scan_molecules(&root)?;
    let blobs = blobs_dir(&root);
    let atoms = thoughts::atoms_dir(&root);

    // Build the todo list: molecules with actionable work this round.
    let mut todo: Vec<(std::path::PathBuf, thoughts::Molecule, String)> = Vec::new();
    for path in paths {
        let parsed = match parse_molecule(&path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("triage: skip {}: {e:#}", path.display());
                continue;
            }
        };
        // On-demand: process every actionable molecule NOW, regardless of the
        // retry-backoff window. Backoff is a daemon-pacing concern (don't hammer
        // a flaky source every minute); `t triage` is an explicit "do it now",
        // so `unavailable` molecules are retried immediately rather than skipped
        // until their window elapses. (The daemon loop `tick()` still backs off.)
        let actionable = match parsed.meta.state.as_str() {
            STATE_RAW | STATE_UNAVAILABLE => true,
            STATE_TRIAGED | STATE_ATOMIZED => enrich_enabled(),
            _ => false,
        };
        if !actionable {
            continue;
        }
        let short_id = parsed.meta.id.chars().take(8).collect::<String>();
        todo.push((path, parsed.meta, short_id));
    }

    let total = todo.len();
    let is_tty = std::io::stderr().is_terminal();

    // Set up progress bars (hidden when not a TTY).
    let mp = MultiProgress::new();
    let bar = if is_tty && total > 0 {
        let b = mp.add(ProgressBar::new(total as u64));
        b.set_style(
            ProgressStyle::default_bar()
                .template("{bar:40.cyan/blue} {pos}/{len} molecules {msg}")
                .unwrap_or_else(|_| ProgressStyle::default_bar()),
        );
        b
    } else {
        ProgressBar::hidden()
    };
    let spinner = if is_tty && total > 0 {
        let s = mp.add(ProgressBar::new_spinner());
        s.enable_steady_tick(Duration::from_millis(100));
        s
    } else {
        ProgressBar::hidden()
    };

    // Counters for the summary line.
    let mut count_triaged = 0usize;
    let mut count_atomized = 0usize;
    let mut count_linked = 0usize;
    let mut count_needs_auth = 0usize;
    let mut count_dead = 0usize;
    let mut count_unavailable = 0usize;

    for (path, meta, short_id) in todo {
        let mol_id = meta.id.clone();
        // Drain this molecule through all forward-progress phases.
        let mut final_result_line = format!("… {short_id} no-op");
        loop {
            // Re-parse to get current state (updated by the previous apply).
            let parsed = match parse_molecule(&path) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("triage: re-parse {}: {e:#}", path.display());
                    break;
                }
            };
            let cur_state = parsed.meta.state.clone();
            let attempts_before = parsed.meta.attempts.unwrap_or(0);

            // Determine the phase to run for this state.
            let phase = match cur_state.as_str() {
                STATE_RAW | STATE_UNAVAILABLE => "fetch",
                STATE_TRIAGED if enrich_enabled() => "atomize",
                STATE_ATOMIZED if enrich_enabled() => "link",
                _ => break, // reached a terminal or non-forward state
            };

            spinner.set_message(format!("{short_id} · {phase}"));

            let outcome = match phase {
                "fetch" => process(ctx, &parsed.meta, &blobs).await,
                "atomize" => atomize_molecule(ctx, &parsed.meta, &parsed.body, &blobs, &atoms).await,
                "link" => do_link_molecule(ctx, &parsed.meta, &parsed.body, &atoms).await,
                _ => unreachable!(),
            };

            let (next_state, result_line) =
                outcome_display(&outcome, &short_id, ctx.max_attempts, attempts_before);
            final_result_line = result_line;

            apply(&path, parsed.meta, parsed.body, outcome, ctx.max_attempts)?;

            // Continue draining only on forward-progress states.
            if !is_forward_state(&next_state) {
                break;
            }
        }

        // Tally the final state of this molecule.
        let final_parsed = parse_molecule(&path).ok();
        let final_state = final_parsed
            .as_ref()
            .map(|p| p.meta.state.as_str())
            .unwrap_or("");
        match final_state {
            STATE_TRIAGED => count_triaged += 1,
            STATE_ATOMIZED => count_atomized += 1,
            STATE_LINKED => count_linked += 1,
            STATE_NEEDS_AUTH => count_needs_auth += 1,
            STATE_DEAD => count_dead += 1,
            STATE_UNAVAILABLE => count_unavailable += 1,
            _ => {}
        }

        if is_tty {
            mp.println(&final_result_line).ok();
        } else {
            eprintln!("{final_result_line}");
        }
        bar.set_message(mol_id);
        bar.inc(1);
    }

    spinner.finish_and_clear();
    bar.finish_and_clear();

    // One-line summary.
    let summary = format!(
        "triage round: {count_linked} linked, {count_atomized} atomized, \
         {count_triaged} triaged, {count_needs_auth} needs_auth, \
         {count_dead} dead, {count_unavailable} unavailable ({total} total)"
    );
    if is_tty {
        mp.println(&summary).ok();
    } else {
        eprintln!("{summary}");
    }

    Ok(())
}

async fn tick(ctx: &Ctx) -> Result<()> {
    let root = thoughts_dir();
    let paths = scan_molecules(&root)?;
    let blobs = blobs_dir(&root);
    let atoms = thoughts::atoms_dir(&root);
    let mut acted = 0usize;
    for path in paths {
        let parsed = match parse_molecule(&path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("triage: skip {}: {e:#}", path.display());
                continue;
            }
        };
        match parsed.meta.state.as_str() {
            STATE_RAW | STATE_UNAVAILABLE => {
                if !ready_for_retry(&parsed.meta, ctx.max_backoff) {
                    continue;
                }
                let outcome = process(ctx, &parsed.meta, &blobs).await;
                apply(&path, parsed.meta, parsed.body, outcome, ctx.max_attempts)?;
                acted += 1;
            }
            STATE_TRIAGED => {
                // Skip the enrichment step when THOUGHTS_ENRICH=0 -- molecules
                // park at triaged.
                if !enrich_enabled() {
                    continue;
                }
                if !ready_for_retry(&parsed.meta, ctx.max_backoff) {
                    continue;
                }
                let outcome =
                    atomize_molecule(ctx, &parsed.meta, &parsed.body, &blobs, &atoms).await;
                apply(&path, parsed.meta, parsed.body, outcome, ctx.max_attempts)?;
                acted += 1;
            }
            STATE_ATOMIZED => {
                // Skip the linking step when THOUGHTS_ENRICH=0 -- molecules
                // park at atomized (enrichment opt-out covers both LLM and
                // embedding tiers).
                if !enrich_enabled() {
                    continue;
                }
                if !ready_for_retry(&parsed.meta, ctx.max_backoff) {
                    continue;
                }
                let outcome = do_link_molecule(ctx, &parsed.meta, &parsed.body, &atoms).await;
                apply(&path, parsed.meta, parsed.body, outcome, ctx.max_attempts)?;
                acted += 1;
            }
            _ => continue,
        }
    }
    if acted > 0 {
        eprintln!("triage: tick acted on {acted} molecule(s)");
    }

    // Periodic full relink + backfill pass. Only runs when enrichment is
    // enabled and the relink interval has elapsed.
    if enrich_enabled() {
        let interval_secs = ctx.relink_interval_secs.unwrap_or(RELINK_INTERVAL_SECS);
        let relink_due = {
            let guard = ctx.last_relink_at.lock().await;
            match *guard {
                None => true, // Never run before.
                Some(last) => last.elapsed().as_secs() >= interval_secs,
            }
        };
        if relink_due {
            tick_periodic(ctx).await;
        }
    }

    Ok(())
}

/// Periodic full relink + primary-vector backfill pass.
///
/// Runs approximately once per `RELINK_INTERVAL_SECS` (default 7 days). The
/// pass is split into two phases:
///
/// 1. **Backfill**: scan atom `.md` files for any node whose primary vector is
///    pending (gemini-pending), re-embed via the primary embedder, upsert the
///    updated node, and relink in the primary space.
/// 2. **Full relink**: rebuild a clean, globally symmetric, degree-bounded,
///    diversity-pruned edge set over all nodes currently in the index (both
///    spaces).
///
/// Both phases are idempotent: if Gemini is still unreachable during backfill,
/// nodes stay pending and will be picked up next time. The relink phase always
/// produces a correct edge set regardless of whether backfill changed anything.
async fn tick_periodic(ctx: &Ctx) {
    let root = thoughts_dir();
    let atoms_dir = thoughts::atoms_dir(&root);

    eprintln!("triage: periodic relink + backfill pass starting");

    // Phase 1: collect texts for gemini-pending nodes and backfill.
    let pending_ids = match ctx.index.list_pending_primary().await {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("triage: periodic: list pending failed: {e:#}");
            Vec::new()
        }
    };

    if !pending_ids.is_empty() {
        // Collect texts for pending nodes by scanning atom files.
        let pending_texts = collect_texts_for_nodes(&atoms_dir, &pending_ids);
        if !pending_texts.is_empty() {
            match thoughts::index::backfill_pending_with_texts(
                ctx.embedder.primary.as_ref(),
                ctx.index.as_ref(),
                &pending_texts,
            )
            .await
            {
                Ok(n) => eprintln!("triage: periodic: backfilled {n} gemini-pending node(s)"),
                Err(e) => eprintln!("triage: periodic: backfill error (will retry next pass): {e:#}"),
            }
        }
    }

    // Phase 2: full relink over all nodes in the index.
    match thoughts::index::rebuild_all_links(ctx.index.as_ref()).await {
        Ok(edge_count) => eprintln!("triage: periodic: relink complete ({edge_count} edges)"),
        Err(e) => eprintln!("triage: periodic: relink error: {e:#}"),
    }

    // Update the last-relink timestamp.
    let mut guard = ctx.last_relink_at.lock().await;
    *guard = Some(std::time::Instant::now());
}

/// Collect (node_id, text) pairs for a set of node ids by scanning atom files.
///
/// This is a pure helper for the backfill phase: it reads atom `.md` files
/// from `atoms_dir` to retrieve the text needed for re-embedding. Nodes whose
/// text cannot be recovered (e.g. deleted atom files) are silently skipped.
///
/// Only atom-tier nodes (`"atom:<ulid>"` format) are looked up; molecule-tier
/// nodes are skipped (molecules are not re-embedded here — they are relinked
/// with their existing vectors).
fn collect_texts_for_nodes(
    atoms_dir: &std::path::Path,
    node_ids: &[String],
) -> Vec<(String, String)> {
    if !atoms_dir.is_dir() {
        return Vec::new();
    }
    // Build a set of atom ULIDs we need to find.
    let wanted: std::collections::HashSet<String> = node_ids
        .iter()
        .filter_map(|id| id.strip_prefix("atom:").map(str::to_string))
        .collect();

    if wanted.is_empty() {
        return Vec::new();
    }

    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(atoms_dir) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        if let Ok(parsed) = thoughts::parse_atom(&path)
            && wanted.contains(&parsed.meta.id) {
                found.push((format!("atom:{}", parsed.meta.id), parsed.meta.text.clone()));
            }
    }
    found
}

/// Returns true when enough time has elapsed since `last_attempt_at` to retry.
/// Schedule: `BACKOFF_BASE_SECS * 2^(attempts-1)`, capped at `max_backoff`.
/// A fresh `raw` molecule (no `last_attempt_at`) is always ready.
fn ready_for_retry(meta: &Molecule, max_backoff: Duration) -> bool {
    let Some(last) = meta.last_attempt_at.as_deref() else {
        return true;
    };
    let Ok(last_at) = OffsetDateTime::parse(last, &Rfc3339) else {
        return true;
    };
    let attempts = meta.attempts.unwrap_or(0).max(1);
    let shift = (attempts - 1).min(20);
    let backoff_secs = BACKOFF_BASE_SECS.saturating_mul(1u64 << shift);
    let backoff = Duration::from_secs(backoff_secs.min(max_backoff.as_secs()));
    let next = last_at + backoff;
    OffsetDateTime::now_utc() >= next
}

async fn process(ctx: &Ctx, meta: &Molecule, blobs: &Path) -> Outcome {
    match meta.source.as_str() {
        "file" => {
            if meta.blob.is_some() {
                Outcome::Triaged { blob: None, blob_json: None }
            } else {
                Outcome::Dead {
                    reason: "file source without blob".into(),
                }
            }
        }
        "url" => {
            let Some(url) = meta.origin.as_deref() else {
                return Outcome::Dead {
                    reason: "url source without origin".into(),
                };
            };
            // Dispatch by host. Order: gh (github issue/PR), gdrive (Google
            // Docs / Sheets / Slides / Drive files via public export URLs),
            // yt-dlp (video / social / audio whitelist), Jina (everything
            // else).
            if let Some(gh_ref) = parse_github_url(url) {
                return fetch_github(&gh_ref, blobs).await;
            }
            if let Some(gd_ref) = parse_gdrive_url(url) {
                // Prefer the MCP server when configured (handles public *and*
                // private content with one auth model); fall back to the
                // public-export path when the daemon was started without it.
                if let Some(mcp) = &ctx.mcp_gdrive {
                    return fetch_gdrive_mcp(mcp, url, &gd_ref, blobs).await;
                }
                return fetch_gdrive_public(ctx, url, &gd_ref, blobs).await;
            }
            if let Some(provider) = yt_dlp_provider_for(url) {
                return fetch_ytdlp(ctx, url, blobs, provider).await;
            }
            fetch_url(ctx, url, blobs).await
        }
        "manual" | "clipboard" | "voice" | "agent" => Outcome::Triaged { blob: None, blob_json: None },
        other => Outcome::Unavailable {
            reason: format!("unknown source: {other}"),
        },
    }
}

// ---------------------------------------------------------------------------
// Atom extraction: triaged -> atomized
// ---------------------------------------------------------------------------

/// Drive the triaged -> atomized state transition for one molecule.
///
/// Steps:
/// 1. If `molecule.blob` has not changed since the last extraction run (i.e.
///    atoms already exist with matching `source_blob_sha`), skip and return
///    `Atomized` immediately -- re-extract only when the source blob changed
///    or on explicit rebuild.
/// 2. Load the extraction blob (if any) from the blob store.
/// 3. Call `ctx.extractor.extract()`.
/// 4. Write each resulting `AtomDraft` to disk as an `Atom` .md file.
/// 5. Return `Atomized { atom_count }` on success, or `Unavailable` on any
///    transient failure (reuses the same backoff machinery as triage).
async fn atomize_molecule(
    ctx: &Ctx,
    meta: &Molecule,
    body: &str,
    blobs: &Path,
    atoms_dir: &Path,
) -> Outcome {
    // Check if we already have atoms for the current blob -- skip if so.
    // An already-atomized molecule that re-enters triaged (e.g. after a full
    // rebuild) should be re-extracted when the blob SHA differs.
    if should_skip_extraction(meta, atoms_dir) {
        return Outcome::Atomized { atom_count: count_existing_atoms(meta, atoms_dir) };
    }

    // Load the extraction blob when the molecule has one.
    let extraction: Option<Extraction> = match &meta.blob_json {
        Some(sha) => {
            let blob_path = blobs.join(sha);
            match std::fs::read(&blob_path) {
                Ok(bytes) => match serde_json::from_slice::<Extraction>(&bytes) {
                    Ok(e) => Some(e),
                    Err(err) => {
                        eprintln!(
                            "triage: atomize {}: warn: could not parse extraction blob {sha}: {err:#}",
                            meta.id
                        );
                        None
                    }
                },
                Err(err) => {
                    eprintln!(
                        "triage: atomize {}: warn: could not read blob {sha}: {err:#}",
                        meta.id
                    );
                    None
                }
            }
        }
        None => None,
    };

    // Run the extractor.
    let drafts = match ctx.extractor.extract(meta, body, extraction.as_ref()).await {
        Ok(d) => d,
        Err(e) => {
            return Outcome::Unavailable {
                reason: format!("extractor: {e:#}"),
            };
        }
    };

    // Write atoms to disk.
    let atom_count = drafts.len();
    let now = match now_rfc3339_seconds() {
        Ok(t) => t,
        Err(e) => return Outcome::Unavailable { reason: format!("timestamp: {e:#}") },
    };

    for draft in drafts {
        let atom_id = ulid::Ulid::new().to_string();
        let atom = thoughts::Atom {
            id: atom_id,
            molecule_id: meta.id.clone(),
            source_blob_sha: meta.blob.clone(),
            text: draft.text,
            kind: draft.kind,
            tags: draft.tags,
            extractor: ctx.extractor.extractor_name().to_string(),
            prompt_version: PROMPT_VERSION.to_string(),
            model: ctx.extractor.model_name(),
            embedding_model: None,
            created_at: now.clone(),
        };
        if let Err(e) = thoughts::write_atom(atoms_dir, &atom) {
            return Outcome::Unavailable {
                reason: format!("write atom {}: {e:#}", atom.id),
            };
        }
    }

    Outcome::Atomized { atom_count }
}

/// Returns true when the molecule already has atoms derived from its current
/// blob, meaning extraction can be skipped.
///
/// We check for any `.md` file in `atoms_dir` whose `source_blob_sha`
/// frontmatter field matches `molecule.blob`. Rather than scanning every
/// atom file on every tick (potentially expensive), we use a lightweight
/// sentinel file: `atoms_dir/<molecule_id>.done` which stores the blob SHA
/// used on the last successful extraction run.
///
/// Pure sentinel approach: write `<atoms_dir>/<molecule_id>.done` with the
/// blob SHA content after a successful run; check for it here.
fn should_skip_extraction(meta: &Molecule, atoms_dir: &Path) -> bool {
    let sentinel = atoms_dir.join(format!("{}.done", meta.id));
    let Ok(recorded_sha) = std::fs::read_to_string(&sentinel) else {
        return false;
    };
    // If the molecule has no blob, the sentinel's mere presence (whatever its
    // contents) means we already ran for this blobless molecule -> skip.
    match &meta.blob {
        None => true,
        Some(current_sha) => recorded_sha.trim() == current_sha.as_str(),
    }
}

/// Count atoms already on disk for this molecule (used when skipping).
/// Lightweight: just reads the sentinel to avoid scanning all atom files.
fn count_existing_atoms(_meta: &Molecule, _atoms_dir: &Path) -> usize {
    // We don't track the count in the sentinel; returning 0 is safe since
    // this is informational only (used only in the skip path's log output).
    0
}

/// Write the skip-sentinel file after a successful extraction. Called from
/// `apply()` when the outcome is `Atomized`.
///
/// The sentinel stores the `blob` SHA (or an empty string for blobless
/// molecules) so `should_skip_extraction` can detect a changed blob.
fn write_extraction_sentinel(
    meta: &Molecule,
    atoms_dir: &Path,
) -> eyre::Result<()> {
    use eyre::Context as _;
    if let Err(e) = std::fs::create_dir_all(atoms_dir) {
        // Non-fatal: the sentinel is best-effort.
        eprintln!("triage: sentinel mkdir: {e:#}");
        return Ok(());
    }
    let sentinel = atoms_dir.join(format!("{}.done", meta.id));
    let sha = meta.blob.as_deref().unwrap_or("");
    std::fs::write(&sentinel, sha)
        .with_context(|| format!("writing sentinel {}", sentinel.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Linking: atomized -> linked
// ---------------------------------------------------------------------------

/// Drive the atomized -> linked state transition for one molecule.
///
/// Embeds all atoms belonging to this molecule plus the molecule text itself,
/// upserts both spaces into the index, computes bounded diversity-pruned edges
/// via `link_node()`, and returns `Linked { node_count }` on success.
/// Transient failures (embedding API down, etc.) return `Unavailable` so the
/// standard backoff/retry machinery applies.
async fn do_link_molecule(
    ctx: &Ctx,
    meta: &Molecule,
    body: &str,
    atoms_dir: &Path,
) -> Outcome {
    match thoughts::index::link_molecule(
        &meta.id,
        body,
        atoms_dir,
        &ctx.embedder,
        ctx.index.as_ref(),
    )
    .await
    {
        Ok(node_count) => Outcome::Linked { node_count },
        Err(e) => Outcome::Unavailable {
            reason: format!("link: {e:#}"),
        },
    }
}

/// Fetch a URL via Jina Reader (https://r.jina.ai/<url>).
///
/// Returns LLM-ready markdown instead of raw HTML, which is what Tier 1
/// (Haiku atom extraction) wants downstream. Anonymous first, key only on
/// rate-limit (429) or payment (402) failures so we preserve the key's
/// token quota.
async fn fetch_url(ctx: &Ctx, url: &str, blobs: &Path) -> Outcome {
    let endpoint = format!("https://r.jina.ai/{url}");

    let anon = match jina_request(&ctx.client, &endpoint, None).await {
        Ok(r) => r,
        Err(e) => return e,
    };

    let resp = if matches!(anon.status, StatusCode::TOO_MANY_REQUESTS | StatusCode::PAYMENT_REQUIRED)
        && ctx.jina_key.is_some()
    {
        eprintln!(
            "triage: jina anonymous returned {} for {url}; retrying with API key",
            anon.status
        );
        match jina_request(&ctx.client, &endpoint, ctx.jina_key.as_deref()).await {
            Ok(r) => r,
            Err(e) => return e,
        }
    } else {
        anon
    };

    classify_jina(url, resp, blobs)
}

struct JinaResp {
    status: StatusCode,
    body: Vec<u8>,
}

async fn jina_request(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: Option<&str>,
) -> std::result::Result<JinaResp, Outcome> {
    let mut req = client.get(endpoint);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.map_err(|e| Outcome::Unavailable {
        reason: format!("jina send: {e}"),
    })?;
    let status = resp.status();
    let body = resp
        .bytes()
        .await
        .map_err(|e| Outcome::Unavailable {
            reason: format!("jina body: {e}"),
        })?
        .to_vec();
    Ok(JinaResp { status, body })
}

fn classify_jina(url: &str, resp: JinaResp, blobs: &Path) -> Outcome {
    let status = resp.status;
    if status.is_success() {
        let body_str = String::from_utf8_lossy(&resp.body).into_owned();
        let extraction = build_jina_extraction(url, &body_str);
        match store_extraction(blobs, &extraction) {
            Ok((md, json)) => {
                return Outcome::Triaged {
                    blob: Some(md),
                    blob_json: Some(json),
                };
            }
            Err(e) => {
                return Outcome::Unavailable {
                    reason: format!("blob store: {e:#}"),
                };
            }
        }
    }
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Outcome::NeedsAuth {
            provider: provider_for(url),
        };
    }
    if matches!(status, StatusCode::NOT_FOUND | StatusCode::GONE) {
        return Outcome::Dead {
            reason: format!("jina HTTP {status}"),
        };
    }
    if status == StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS {
        // Jina returns 451 when the upstream target site returned a 4xx/5xx it
        // can't extract from. We can't tell whether the underlying error is
        // transient (503) or permanent (404), so retry with backoff and let
        // the attempts budget decide.
        return Outcome::Unavailable {
            reason: format!("jina HTTP {status} (upstream non-2xx, retrying with backoff)"),
        };
    }
    if matches!(status, StatusCode::TOO_MANY_REQUESTS | StatusCode::PAYMENT_REQUIRED) {
        return Outcome::Unavailable {
            reason: format!("jina HTTP {status} (anonymous + key both exhausted or unavailable)"),
        };
    }
    if status.is_server_error() {
        return Outcome::Unavailable {
            reason: format!("jina HTTP {status}"),
        };
    }
    Outcome::Unavailable {
        reason: format!("jina HTTP {status}"),
    }
}

fn provider_for(url: &str) -> String {
    let host = url
        .split("://")
        .nth(1)
        .and_then(|rest| rest.split('/').next())
        .unwrap_or("")
        .to_ascii_lowercase();
    if host.ends_with("drive.google.com") {
        "google_drive".into()
    } else if host.ends_with("github.com") {
        "github_private".into()
    } else if host.ends_with("tiktok.com") {
        "tiktok".into()
    } else if host.ends_with("facebook.com") || host.ends_with("fb.com") {
        "facebook".into()
    } else if host.is_empty() {
        "unknown".into()
    } else {
        host
    }
}

fn apply(
    path: &Path,
    mut meta: Molecule,
    body: String,
    outcome: Outcome,
    max_attempts: u32,
) -> Result<()> {
    let now = now_rfc3339_seconds()?;
    let atoms_dir_path = thoughts::atoms_dir(&thoughts_dir());
    match outcome {
        Outcome::Triaged { blob, blob_json } => {
            meta.state = STATE_TRIAGED.into();
            // Only overwrite blob fields when the extractor produced new ones.
            // File captures carry blob from capture time and pass through
            // with both fields None, leaving the existing blob untouched.
            if let Some(b) = blob {
                meta.blob = Some(b);
            }
            if let Some(b) = blob_json {
                meta.blob_json = Some(b);
            }
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
            meta.attempts = None;
            meta.first_attempt_at = None;
            meta.provider = None;
        }
        Outcome::Atomized { atom_count } => {
            meta.state = STATE_ATOMIZED.into();
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
            meta.attempts = None;
            meta.first_attempt_at = None;
            // Write the skip-sentinel so we don't re-extract unless blob changes.
            if let Err(e) = write_extraction_sentinel(&meta, &atoms_dir_path) {
                eprintln!("triage: sentinel write warn for {}: {e:#}", meta.id);
            }
            // Log atom count for observability.
            eprintln!(
                "triage: {} -> {} ({} atom(s))",
                meta.id, STATE_ATOMIZED, atom_count
            );
        }
        Outcome::Linked { node_count } => {
            meta.state = STATE_LINKED.into();
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
            meta.attempts = None;
            meta.first_attempt_at = None;
            eprintln!(
                "triage: {} -> {} ({} node(s) indexed)",
                meta.id, STATE_LINKED, node_count
            );
        }
        Outcome::NeedsAuth { provider } => {
            meta.state = STATE_NEEDS_AUTH.into();
            meta.provider = Some(provider);
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
        }
        Outcome::Dead { reason } => {
            meta.state = STATE_DEAD.into();
            meta.last_attempt_at = Some(now);
            meta.last_error = Some(reason);
        }
        Outcome::Unavailable { reason } => {
            let attempts = meta.attempts.unwrap_or(0).saturating_add(1);
            if meta.first_attempt_at.is_none() {
                meta.first_attempt_at = Some(now.clone());
            }
            meta.last_attempt_at = Some(now);
            meta.last_error = Some(reason);
            meta.attempts = Some(attempts);
            if attempts >= max_attempts {
                meta.state = STATE_DEAD.into();
            } else {
                meta.state = STATE_UNAVAILABLE.into();
            }
        }
    }
    write_molecule(path, &meta, &body)?;
    // Atomized and Linked print their own messages above (include counts), so
    // only print the generic transition message for other outcomes.
    if meta.state != STATE_ATOMIZED && meta.state != STATE_LINKED {
        eprintln!(
            "triage: {} -> {}{}",
            meta.id,
            meta.state,
            meta.attempts
                .map(|n| format!(" (attempt {n})"))
                .unwrap_or_default()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GitHub fetcher (issues + pull requests via `gh` CLI)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GhKind {
    Issue,
    Pr,
}

impl GhKind {
    fn subcommand(self) -> &'static str {
        match self {
            GhKind::Issue => "issue",
            GhKind::Pr => "pr",
        }
    }
    fn other(self) -> Self {
        match self {
            GhKind::Issue => GhKind::Pr,
            GhKind::Pr => GhKind::Issue,
        }
    }
}

#[derive(Debug)]
struct GhRef {
    owner: String,
    repo: String,
    kind: GhKind,
    number: u64,
}

impl GhRef {
    fn repo_slug(&self) -> String {
        format!("{}/{}", self.owner, self.repo)
    }
}

/// Parse a github.com issue or pull request URL into its constituent parts.
/// Returns None for any github URL that isn't a /issues/N or /pull/N
/// (repo root, discussions, commits, blobs, etc. fall through to Jina).
fn parse_github_url(url: &str) -> Option<GhRef> {
    let rest = url
        .strip_prefix("https://github.com/")
        .or_else(|| url.strip_prefix("http://github.com/"))
        .or_else(|| url.strip_prefix("https://www.github.com/"))?;
    // Strip query string / fragment / trailing slash.
    let rest = rest.split(['?', '#']).next().unwrap_or(rest);
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    let segments: Vec<&str> = rest.split('/').collect();
    if segments.len() != 4 {
        return None;
    }
    let kind = match segments[2] {
        "issues" => GhKind::Issue,
        "pull" => GhKind::Pr,
        _ => return None,
    };
    let number: u64 = segments[3].parse().ok()?;
    let owner = segments[0];
    let repo = segments[1];
    if owner.is_empty() || repo.is_empty() {
        return None;
    }
    Some(GhRef {
        owner: owner.into(),
        repo: repo.into(),
        kind,
        number,
    })
}

async fn fetch_github(gh_ref: &GhRef, blobs: &Path) -> Outcome {
    // Try the kind declared by the URL first; on the "wrong kind" signal,
    // try the other (GitHub redirects /issues/N <-> /pull/N on the web,
    // but the gh CLI is strict about which subcommand to use).
    let primary = run_gh_view(gh_ref, gh_ref.kind).await;
    let (kind_used, json_bytes) = match primary {
        GhRun::Ok(stdout) => (gh_ref.kind, stdout),
        GhRun::WrongKind => match run_gh_view(gh_ref, gh_ref.kind.other()).await {
            GhRun::Ok(stdout) => (gh_ref.kind.other(), stdout),
            fail => return classify_gh_failure(gh_ref, fail),
        },
        fail => return classify_gh_failure(gh_ref, fail),
    };

    let view: GhView = match serde_json::from_slice(&json_bytes) {
        Ok(v) => v,
        Err(e) => {
            return Outcome::Unavailable {
                reason: format!("gh JSON parse: {e}"),
            };
        }
    };
    let extraction = gh_view_to_extraction(gh_ref, kind_used, view, json_bytes);
    match store_extraction(blobs, &extraction) {
        Ok((md, json)) => Outcome::Triaged {
            blob: Some(md),
            blob_json: Some(json),
        },
        Err(e) => Outcome::Unavailable {
            reason: format!("blob store: {e:#}"),
        },
    }
}

fn classify_gh_failure(gh_ref: &GhRef, run: GhRun) -> Outcome {
    match run {
        GhRun::Ok(_) => unreachable!("classify_gh_failure called on success"),
        GhRun::WrongKind => Outcome::Unavailable {
            reason: format!(
                "gh: neither issue nor pr matched {}#{}",
                gh_ref.repo_slug(),
                gh_ref.number
            ),
        },
        GhRun::NeedsAuth(detail) => {
            eprintln!("triage: gh needs_auth: {detail}");
            Outcome::NeedsAuth {
                provider: "github_private".into(),
            }
        }
        GhRun::NotFound(detail) => Outcome::Unavailable {
            reason: format!("gh HTTP 404 (deleted or private without auth): {detail}"),
        },
        GhRun::Spawn(e) => Outcome::Unavailable {
            reason: format!("gh spawn (gh installed?): {e}"),
        },
        GhRun::Other(detail) => Outcome::Unavailable {
            reason: format!("gh failed: {detail}"),
        },
    }
}

enum GhRun {
    Ok(Vec<u8>),
    WrongKind,
    NeedsAuth(String),
    NotFound(String),
    Spawn(String),
    Other(String),
}

/// Field list passed to `gh issue/pr view --json ...`. Kept narrow but
/// covers what Extraction needs at the top level. Anything missing here
/// is recoverable via Extraction.raw (the full JSON dump).
const GH_JSON_FIELDS: &str = "title,body,state,author,labels,comments,createdAt,number,url";

async fn run_gh_view(gh_ref: &GhRef, kind: GhKind) -> GhRun {
    let repo = gh_ref.repo_slug();
    let number = gh_ref.number.to_string();
    let output = tokio::process::Command::new("gh")
        .args([
            kind.subcommand(),
            "view",
            &number,
            "--repo",
            &repo,
            "--json",
            GH_JSON_FIELDS,
        ])
        .output()
        .await;
    let output = match output {
        Ok(o) => o,
        Err(e) => return GhRun::Spawn(e.to_string()),
    };
    if output.status.success() {
        return GhRun::Ok(output.stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let lc = stderr.to_ascii_lowercase();
    if lc.contains("not a pull request") || lc.contains("not an issue") {
        return GhRun::WrongKind;
    }
    if lc.contains("authentication") || lc.contains("not logged into") || lc.contains("gh auth login") {
        return GhRun::NeedsAuth(stderr);
    }
    if lc.contains("http 401") || lc.contains("http 403") {
        return GhRun::NeedsAuth(stderr);
    }
    if lc.contains("http 404") || lc.contains("could not resolve") || lc.contains("no such") {
        return GhRun::NotFound(stderr);
    }
    GhRun::Other(stderr)
}

/// Subset of `gh issue|pr view --json ...` output we map to Extraction.
/// Anything beyond this lives in Extraction.raw for future use.
#[derive(serde::Deserialize)]
struct GhView {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    author: Option<GhAuthor>,
    #[serde(default)]
    labels: Vec<GhLabel>,
    #[serde(default)]
    comments: Vec<GhComment>,
    #[serde(default)]
    #[serde(rename = "createdAt")]
    created_at: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

#[derive(serde::Deserialize)]
struct GhAuthor {
    #[serde(default)]
    login: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

#[derive(serde::Deserialize)]
struct GhLabel {
    name: String,
}

#[derive(serde::Deserialize)]
struct GhComment {
    #[serde(default)]
    author: Option<GhAuthor>,
    body: String,
    #[serde(default)]
    #[serde(rename = "createdAt")]
    created_at: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

fn gh_view_to_extraction(
    gh_ref: &GhRef,
    kind_used: GhKind,
    v: GhView,
    raw_json: Vec<u8>,
) -> Extraction {
    let source_url = v.url.clone().unwrap_or_else(|| {
        format!(
            "https://github.com/{}/{}/{}/{}",
            gh_ref.owner,
            gh_ref.repo,
            match kind_used {
                GhKind::Issue => "issues",
                GhKind::Pr => "pull",
            },
            gh_ref.number
        )
    });

    let author = v.author.map(|a| Author {
        name: a.name,
        handle: a.login,
        url: a.url,
    });

    let labels: Vec<String> = v.labels.into_iter().map(|l| l.name).collect();

    let comments: Vec<Comment> = v
        .comments
        .into_iter()
        .map(|c| Comment {
            author: c.author.map(|a| Author {
                name: a.name,
                handle: a.login,
                url: a.url,
            }),
            body: c.body,
            posted_at: c.created_at,
            url: c.url,
        })
        .collect();

    let raw = serde_json::from_slice::<serde_json::Value>(&raw_json).ok();

    Extraction {
        schema_version: Extraction::CURRENT_SCHEMA_VERSION,
        source_url,
        extractor: "gh".into(),
        extractor_version: None,
        title: v.title,
        author,
        published_at: v.created_at,
        content_type: Some(match kind_used {
            GhKind::Issue => ContentType::Issue,
            GhKind::Pr => ContentType::Pr,
        }),
        language: None,
        duration_secs: None,
        description: None,
        body: v.body,
        transcript: None,
        labels,
        state: v.state.map(|s| s.to_ascii_lowercase()),
        metrics: None,
        comments,
        thumbnail: None,
        attached: vec![],
        raw,
    }
}

/// Parse Jina Reader's markdown-with-headers output into an Extraction.
///
/// Jina returns content shaped like:
/// ```text
/// Title: <title>
///
/// URL Source: <source url>
///
/// Published Time: <HTTP-date or similar>
///
/// Warning: <occasional cache-staleness note, ignored>
///
/// Markdown Content:
/// <body...>
/// ```
///
/// The exact set of header lines varies by site (some pages have no
/// `Published Time`, some include extra extracted metadata). We pull the
/// ones we know and shove the rest into Extraction.raw under
/// `jina_headers` so nothing is lost.
fn build_jina_extraction(source_url: &str, body_with_headers: &str) -> Extraction {
    let (header_block, body) = match body_with_headers.find("Markdown Content:") {
        Some(idx) => {
            let header = &body_with_headers[..idx];
            let rest = &body_with_headers[idx + "Markdown Content:".len()..];
            let rest = rest.strip_prefix('\n').unwrap_or(rest);
            (header, rest)
        }
        None => ("", body_with_headers),
    };

    let mut title: Option<String> = None;
    let mut published_at: Option<String> = None;
    let mut headers_map = serde_json::Map::new();
    for line in header_block.lines() {
        let Some((k, v)) = line.split_once(": ") else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().to_string();
        match key {
            "Title" => title = Some(val.clone()),
            "Published Time" => {
                published_at = parse_http_date_to_rfc3339(&val).or(Some(val.clone()));
            }
            "URL Source" | "Warning" => { /* known but not lifted */ }
            _ => {}
        }
        headers_map.insert(key.to_string(), serde_json::Value::String(val));
    }

    let raw = if headers_map.is_empty() {
        None
    } else {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "jina_headers".into(),
            serde_json::Value::Object(headers_map),
        );
        Some(serde_json::Value::Object(obj))
    };

    let body_trimmed = body.trim();
    let body = if body_trimmed.is_empty() {
        None
    } else {
        Some(body_trimmed.to_string())
    };

    Extraction {
        schema_version: Extraction::CURRENT_SCHEMA_VERSION,
        source_url: source_url.to_string(),
        extractor: "jina".into(),
        extractor_version: None,
        title,
        author: None,
        published_at,
        content_type: Some(ContentType::Article),
        language: None,
        duration_secs: None,
        description: None,
        body,
        transcript: None,
        labels: vec![],
        state: None,
        metrics: None,
        comments: vec![],
        thumbnail: None,
        attached: vec![],
        raw,
    }
}

/// Best-effort conversion of an HTTP date (RFC 7231 / 2822-ish) to RFC3339.
/// Returns None if the input doesn't parse; caller falls back to the raw
/// string.
fn parse_http_date_to_rfc3339(s: &str) -> Option<String> {
    use time::format_description::well_known::Rfc2822;
    let parsed = OffsetDateTime::parse(s, &Rfc2822).ok()?;
    parsed.format(&Rfc3339).ok()
}

// ---------------------------------------------------------------------------
// yt-dlp fetcher (video / social / audio hosts)
// ---------------------------------------------------------------------------

/// Hosts the daemon routes through yt-dlp instead of Jina. Match is
/// suffix-based so subdomains (m.youtube.com, music.youtube.com,
/// www.tiktok.com, ...) are picked up automatically.
///
/// Each entry pairs a host suffix with a stable provider label that
/// flows into `needs_auth.provider` for the eventual auth-refresh
/// batch trigger.
const YT_DLP_HOSTS: &[(&str, &str)] = &[
    ("youtube.com", "youtube"),
    ("youtu.be", "youtube"),
    ("tiktok.com", "tiktok"),
    ("instagram.com", "instagram"),
    ("facebook.com", "facebook"),
    ("fb.com", "facebook"),
    ("fb.watch", "facebook"),
    ("twitter.com", "twitter"),
    ("x.com", "twitter"),
    ("vimeo.com", "vimeo"),
    ("twitch.tv", "twitch"),
    ("v.redd.it", "reddit_video"),
    ("soundcloud.com", "soundcloud"),
    ("podcasts.apple.com", "apple_podcasts"),
    ("open.spotify.com", "spotify"),
    ("spotify.com", "spotify"),
];

/// Returns `Some(provider)` if the URL's host matches a yt-dlp
/// whitelist entry. Hosts not in the list fall through to Jina.
fn yt_dlp_provider_for(url: &str) -> Option<&'static str> {
    let host = url
        .split("://")
        .nth(1)
        .and_then(|rest| rest.split('/').next())
        .unwrap_or("")
        .to_ascii_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host).to_string();
    for (suffix, provider) in YT_DLP_HOSTS {
        if host == *suffix || host.ends_with(&format!(".{suffix}")) {
            return Some(provider);
        }
    }
    None
}

async fn fetch_ytdlp(ctx: &Ctx, url: &str, blobs: &Path, provider: &'static str) -> Outcome {
    use thoughts::doctor::YtDlpMode;
    if ctx.yt_dlp_mode == YtDlpMode::Unavailable {
        return Outcome::Unavailable {
            reason: "yt-dlp not installed (and no uv fallback) -- run `t doctor` for install hints"
                .into(),
        };
    }

    let json_bytes = match run_ytdlp_metadata(ctx.yt_dlp_mode, url).await {
        Ok(b) => b,
        Err(outcome) => return outcome,
    };

    let raw: serde_json::Value = match serde_json::from_slice(&json_bytes) {
        Ok(v) => v,
        Err(e) => {
            return Outcome::Unavailable {
                reason: format!("yt-dlp JSON parse: {e}"),
            };
        }
    };

    let mut extraction = ytdlp_json_to_extraction(url, provider, raw);

    // Best-effort caption fetch. Failures are non-fatal -- molecule still
    // triages with metadata only.
    if let Some((lang, transcript)) = fetch_ytdlp_captions(ctx, &extraction).await {
        extraction.language = extraction.language.or(Some(lang));
        extraction.transcript = Some(transcript);
    }

    // Best-effort thumbnail fetch, subject to MAX_MEDIA_BYTES. Spotify is
    // metadata-only by design (DRM); we still grab the cover art since it's
    // just an image.
    if let Some((digest, att)) = fetch_ytdlp_thumbnail(ctx, &extraction, blobs).await {
        extraction.thumbnail = Some(digest);
        extraction.attached.push(att);
    }

    match store_extraction(blobs, &extraction) {
        Ok((md, json)) => Outcome::Triaged {
            blob: Some(md),
            blob_json: Some(json),
        },
        Err(e) => Outcome::Unavailable {
            reason: format!("blob store: {e:#}"),
        },
    }
}

/// Shell out to yt-dlp (or `uvx yt-dlp`) and capture the
/// `--dump-single-json --skip-download` JSON dump. Errors are mapped
/// into Outcomes here -- the caller just propagates.
/// Build the argv (program + args) for the yt-dlp metadata dump. Pure --
/// no process spawn -- so the command shape is unit-testable. The
/// `Unavailable` mode yields an empty vec; callers guard against it before
/// reaching here (see `fetch_ytdlp`).
fn ytdlp_metadata_argv(mode: thoughts::doctor::YtDlpMode, url: &str) -> Vec<String> {
    use thoughts::doctor::YtDlpMode;
    const FLAGS: [&str; 4] = [
        "--dump-single-json",
        "--skip-download",
        "--no-warnings",
        "--no-call-home",
    ];
    let mut argv: Vec<String> = match mode {
        YtDlpMode::Direct => vec!["yt-dlp".into()],
        YtDlpMode::Uvx => vec!["uvx".into(), "yt-dlp".into()],
        YtDlpMode::Unavailable => return Vec::new(),
    };
    argv.extend(FLAGS.iter().map(|s| s.to_string()));
    argv.push(url.to_string());
    argv
}

async fn run_ytdlp_metadata(
    mode: thoughts::doctor::YtDlpMode,
    url: &str,
) -> std::result::Result<Vec<u8>, Outcome> {
    let argv = ytdlp_metadata_argv(mode, url);
    let (program, args) = argv
        .split_first()
        .expect("ytdlp argv is non-empty for runnable modes");
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args);

    let output = match cmd.output().await {
        Ok(o) => o,
        Err(e) => {
            return Err(Outcome::Unavailable {
                reason: format!("yt-dlp spawn: {e}"),
            });
        }
    };
    if output.status.success() {
        return Ok(output.stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Err(classify_ytdlp_stderr(&stderr, url))
}

fn classify_ytdlp_stderr(stderr: &str, url: &str) -> Outcome {
    let lc = stderr.to_ascii_lowercase();
    // Auth-gated content: private, login wall, age gate without auth.
    if lc.contains("private")
        || lc.contains("sign in to confirm")
        || lc.contains("login required")
        || lc.contains("members-only")
        || lc.contains("requires a subscription")
    {
        return Outcome::NeedsAuth {
            provider: yt_dlp_provider_for(url).unwrap_or("unknown").into(),
        };
    }
    // Geo / age block without auth.
    if lc.contains("not available in your country") || lc.contains("age-restricted") {
        return Outcome::NeedsAuth {
            provider: yt_dlp_provider_for(url).unwrap_or("unknown").into(),
        };
    }
    // Explicit "gone" signals.
    if lc.contains("video unavailable")
        || lc.contains("has been removed")
        || lc.contains("does not exist")
        || lc.contains("http error 404")
    {
        return Outcome::Dead {
            reason: format!("yt-dlp: {}", stderr_first_line(stderr)),
        };
    }
    // Extractor breakage -- yt-dlp lost the cat-and-mouse with this site
    // for the moment. Retry budget will give the user time to upgrade
    // yt-dlp; truly persistent breakage flows to dead after max_attempts.
    if lc.contains("unable to extract") || lc.contains("extractor error") {
        return Outcome::Unavailable {
            reason: format!("yt-dlp extractor: {}", stderr_first_line(stderr)),
        };
    }
    Outcome::Unavailable {
        reason: format!("yt-dlp: {}", stderr_first_line(stderr)),
    }
}

fn stderr_first_line(s: &str) -> String {
    s.lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim()
        .to_string()
}

/// Map yt-dlp's `--dump-single-json` output onto our Extraction
/// schema. The full JSON is kept under Extraction.raw so any field we
/// haven't lifted is still available downstream.
fn ytdlp_json_to_extraction(
    source_url: &str,
    provider: &'static str,
    raw: serde_json::Value,
) -> Extraction {
    let s = |k: &str| {
        raw.get(k)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
    };
    let u64_field = |k: &str| raw.get(k).and_then(|v| v.as_u64());

    let title = s("title");
    let description = s("description");
    let duration_secs = u64_field("duration");

    let extractor_version = s("extractor").map(|e| format!("yt-dlp/{e}"));

    let author = {
        let name = s("uploader").or_else(|| s("channel"));
        // yt-dlp returns YouTube handles as "@RickAstleyYT" but TikTok/etc.
        // as bare usernames. The schema convention is bare; the markdown
        // renderer adds the @ on display.
        let handle = s("uploader_id")
            .or_else(|| s("channel_id"))
            .map(|h| h.trim_start_matches('@').to_string());
        let url_ = s("uploader_url").or_else(|| s("channel_url"));
        if name.is_some() || handle.is_some() || url_.is_some() {
            Some(Author {
                name,
                handle,
                url: url_,
            })
        } else {
            None
        }
    };

    let published_at = s("upload_date").and_then(|d| parse_ytdlp_upload_date(&d));

    let language = s("language");

    let metrics = {
        let views = u64_field("view_count");
        let likes = u64_field("like_count");
        let comments_count = u64_field("comment_count");
        if views.is_some() || likes.is_some() || comments_count.is_some() {
            Some(thoughts::Metrics {
                views,
                likes,
                comments_count,
                other: Default::default(),
            })
        } else {
            None
        }
    };

    let content_type = Some(match provider {
        "soundcloud" | "apple_podcasts" => ContentType::PodcastEpisode,
        "spotify" => ContentType::MusicTrack,
        _ => ContentType::Video,
    });

    Extraction {
        schema_version: Extraction::CURRENT_SCHEMA_VERSION,
        source_url: source_url.to_string(),
        extractor: "yt-dlp".into(),
        extractor_version,
        title,
        author,
        published_at,
        content_type,
        language,
        duration_secs,
        description,
        body: None,       // captions land here in step 5
        transcript: None, // ditto
        labels: vec![],
        state: None,
        metrics,
        comments: vec![],
        thumbnail: None,
        attached: vec![],
        raw: Some(raw),
    }
}

/// yt-dlp returns `upload_date` as a YYYYMMDD string (no timezone).
/// Treat as UTC midnight and convert to RFC3339.
fn parse_ytdlp_upload_date(s: &str) -> Option<String> {
    if s.len() != 8 || !s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let y: i32 = s[0..4].parse().ok()?;
    let m: u8 = s[4..6].parse().ok()?;
    let d: u8 = s[6..8].parse().ok()?;
    let month = time::Month::try_from(m).ok()?;
    let date = time::Date::from_calendar_date(y, month, d).ok()?;
    let dt = date.with_hms(0, 0, 0).ok()?.assume_utc();
    dt.format(&Rfc3339).ok()
}

// ---------------------------------------------------------------------------
// yt-dlp captions + thumbnail downloads
// ---------------------------------------------------------------------------

/// Try to fetch and inline a caption track for this extraction. Returns
/// `(language_code, plain_text_transcript)` when a usable track was
/// downloaded and parsed. Failures (no captions available, network
/// errors, parse errors) are silent -- the extraction still ships with
/// metadata only.
///
/// Track-picking priority:
///   1. Manual subtitles ("subtitles") in en, en-US, en-GB, en-orig
///   2. Auto-generated captions ("automatic_captions") in the same
///   3. Any language manual track
///   4. Any language auto track
///
/// Within a chosen track we prefer `vtt` format -- it's the most
/// reliable text-only output yt-dlp exposes. Other formats (json3,
/// srv*, ttml) are skipped.
async fn fetch_ytdlp_captions(ctx: &Ctx, extraction: &Extraction) -> Option<(String, String)> {
    let raw = extraction.raw.as_ref()?;
    let manual = raw.get("subtitles");
    let auto = raw.get("automatic_captions");

    let preferred_langs = ["en", "en-US", "en-GB", "en-orig"];
    let (lang, url) = pick_caption_track(manual, &preferred_langs)
        .or_else(|| pick_caption_track(auto, &preferred_langs))
        .or_else(|| pick_caption_any(manual))
        .or_else(|| pick_caption_any(auto))?;

    let resp = ctx.client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.text().await.ok()?;
    let text = vtt_to_plain_text(&body);
    if text.is_empty() {
        return None;
    }
    // Trim language to ISO 639-1 prefix where possible ("en-US" -> "en").
    let lang_short = lang
        .split('-')
        .next()
        .unwrap_or(&lang)
        .to_string();
    Some((lang_short, text))
}

fn pick_caption_track(
    map: Option<&serde_json::Value>,
    langs: &[&str],
) -> Option<(String, String)> {
    let map = map?.as_object()?;
    for lang in langs {
        if let Some(tracks) = map.get(*lang).and_then(|v| v.as_array())
            && let Some(url) = pick_vtt_url(tracks)
        {
            return Some(((*lang).to_string(), url));
        }
    }
    None
}

fn pick_caption_any(map: Option<&serde_json::Value>) -> Option<(String, String)> {
    let map = map?.as_object()?;
    for (lang, tracks) in map {
        if let Some(arr) = tracks.as_array()
            && let Some(url) = pick_vtt_url(arr)
        {
            return Some((lang.clone(), url));
        }
    }
    None
}

fn pick_vtt_url(tracks: &[serde_json::Value]) -> Option<String> {
    tracks.iter().find_map(|t| {
        let ext = t.get("ext").and_then(|v| v.as_str())?;
        if ext == "vtt" {
            t.get("url").and_then(|v| v.as_str()).map(String::from)
        } else {
            None
        }
    })
}

/// Convert a VTT subtitle file to plain text. Strips the WEBVTT header,
/// timestamp lines, cue numbers, and inline VTT tags (<00:00:01.000>,
/// <c>...</c>, etc.). Consecutive duplicate lines are deduped because
/// YouTube auto-captions roll the same phrase across overlapping cues.
fn vtt_to_plain_text(vtt: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut last = String::new();
    for line in vtt.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "WEBVTT" {
            continue;
        }
        if line.starts_with("Kind:")
            || line.starts_with("Language:")
            || line.starts_with("NOTE")
        {
            continue;
        }
        if line.contains("-->") {
            continue;
        }
        if line.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let cleaned = strip_vtt_tags(line);
        if cleaned.is_empty() || cleaned == last {
            continue;
        }
        out.push(cleaned.clone());
        last = cleaned;
    }
    out.join(" ")
}

fn strip_vtt_tags(line: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in line.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.trim().to_string()
}

/// Try to download the extraction's thumbnail and store it as a blob.
/// Returns `(blob_sha, Attachment)` when the fetch succeeds and the
/// payload fits under `Extraction::MAX_MEDIA_BYTES`. Oversized,
/// missing, or failing thumbnails are silently skipped -- a missing
/// thumbnail is never the difference between triaged and unavailable.
async fn fetch_ytdlp_thumbnail(
    ctx: &Ctx,
    extraction: &Extraction,
    blobs: &Path,
) -> Option<(String, Attachment)> {
    let raw = extraction.raw.as_ref()?;
    let url = raw.get("thumbnail").and_then(|v| v.as_str())?;
    if url.is_empty() {
        return None;
    }
    let resp = ctx.client.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let mime = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(';').next().unwrap_or(s).trim().to_string())
        .unwrap_or_else(|| "image/jpeg".to_string());
    // Honor server-declared length when present.
    if let Some(len) = resp.content_length()
        && len > Extraction::MAX_MEDIA_BYTES
    {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    if (bytes.len() as u64) > Extraction::MAX_MEDIA_BYTES {
        return None;
    }
    let blob_bytes: Vec<u8> = bytes.to_vec();
    let digest = hash_bytes(&blob_bytes);
    if store_blob(blobs, &digest, &blob_bytes).is_err() {
        return None;
    }
    let att = Attachment {
        kind: AttachmentKind::Image,
        blob: digest.clone(),
        bytes: blob_bytes.len() as u64,
        mime,
        is_thumbnail: true,
    };
    Some((digest, att))
}

// ---------------------------------------------------------------------------
// Google Drive extractor (public-share-link content only -- private content
// becomes needs_auth(google_drive) and waits until we wire OAuth/rclone.)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GDriveKind {
    /// docs.google.com/document/d/<ID>/... -> export?format=md
    Document,
    /// docs.google.com/spreadsheets/d/<ID>/... -> export?format=csv
    Spreadsheet,
    /// docs.google.com/presentation/d/<ID>/... -> export/pdf
    /// Body is binary PDF; we store as attached and leave Extraction.body
    /// empty.
    Presentation,
    /// drive.google.com/file/d/<ID>/... or open?id=<ID>
    File,
}

impl GDriveKind {
    fn provider_label(&self) -> &'static str {
        "google_drive"
    }
    fn content_type(&self) -> ContentType {
        match self {
            GDriveKind::Document => ContentType::Article,
            GDriveKind::Spreadsheet => ContentType::Other("google_sheet".into()),
            GDriveKind::Presentation => ContentType::Other("google_slides".into()),
            GDriveKind::File => ContentType::Other("drive_file".into()),
        }
    }
}

#[derive(Debug)]
struct GDriveRef {
    id: String,
    kind: GDriveKind,
}

/// Recognize a Google Drive / Docs URL. Returns the file id + kind, or
/// None for URLs we can't handle (folders, search, the Drive home page).
fn parse_gdrive_url(url: &str) -> Option<GDriveRef> {
    // Strip scheme and host first; we only care about the path + query.
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let (host, rest) = rest.split_once('/')?;
    let host = host.to_ascii_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host);

    // Path through fragment / query stripped.
    let path = rest.split(['?', '#']).next().unwrap_or(rest);
    let query = url
        .split_once('?')
        .map(|(_, q)| q.split('#').next().unwrap_or(q))
        .unwrap_or("");

    match host {
        "docs.google.com" => {
            // /<document|spreadsheets|presentation>/d/<ID>/...
            let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
            if segs.len() < 3 || segs[1] != "d" {
                return None;
            }
            let kind = match segs[0] {
                "document" => GDriveKind::Document,
                "spreadsheets" => GDriveKind::Spreadsheet,
                "presentation" => GDriveKind::Presentation,
                _ => return None,
            };
            Some(GDriveRef {
                id: segs[2].to_string(),
                kind,
            })
        }
        "drive.google.com" => {
            // /file/d/<ID>/...
            let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
            if segs.len() >= 3 && segs[0] == "file" && segs[1] == "d" {
                return Some(GDriveRef {
                    id: segs[2].to_string(),
                    kind: GDriveKind::File,
                });
            }
            // /open?id=<ID>
            if segs.first().copied() == Some("open") {
                let id = query
                    .split('&')
                    .find_map(|kv| kv.strip_prefix("id="))?
                    .to_string();
                return Some(GDriveRef {
                    id,
                    kind: GDriveKind::File,
                });
            }
            None
        }
        _ => None,
    }
}

fn gdrive_export_url(gd: &GDriveRef) -> String {
    match gd.kind {
        GDriveKind::Document => {
            format!("https://docs.google.com/document/d/{}/export?format=md", gd.id)
        }
        GDriveKind::Spreadsheet => {
            format!(
                "https://docs.google.com/spreadsheets/d/{}/export?format=csv",
                gd.id
            )
        }
        GDriveKind::Presentation => {
            format!("https://docs.google.com/presentation/d/{}/export/pdf", gd.id)
        }
        GDriveKind::File => {
            // The /uc endpoint serves the raw file. For files >100 MB Google
            // injects a virus-scan confirmation page, but we cap at 2 MB so
            // we won't hit it.
            format!(
                "https://drive.google.com/uc?id={}&export=download",
                gd.id
            )
        }
    }
}

async fn fetch_gdrive_public(
    ctx: &Ctx,
    source_url: &str,
    gd: &GDriveRef,
    blobs: &Path,
) -> Outcome {
    let endpoint = gdrive_export_url(gd);
    let resp = match ctx.client.get(&endpoint).send().await {
        Ok(r) => r,
        Err(e) => {
            return Outcome::Unavailable {
                reason: format!("gdrive send: {e}"),
            };
        }
    };

    // Auth detection: Google redirects unauthorized requests to
    // accounts.google.com (or sometimes docs.google.com with a
    // ServiceLogin path).
    let final_url = resp.url().clone();
    if final_url
        .host_str()
        .map(|h| h == "accounts.google.com" || final_url.path().contains("/ServiceLogin"))
        .unwrap_or(false)
    {
        return Outcome::NeedsAuth {
            provider: gd.kind.provider_label().into(),
        };
    }

    let status = resp.status();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Outcome::NeedsAuth {
            provider: gd.kind.provider_label().into(),
        };
    }
    if matches!(status, StatusCode::NOT_FOUND | StatusCode::GONE) {
        return Outcome::Dead {
            reason: format!("gdrive HTTP {status}"),
        };
    }
    if !status.is_success() {
        return Outcome::Unavailable {
            reason: format!("gdrive HTTP {status}"),
        };
    }

    // Extract title from Content-Disposition before consuming the body.
    let title = resp
        .headers()
        .get(reqwest::header::CONTENT_DISPOSITION)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_filename_from_disposition);
    let mime = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(';').next().unwrap_or(s).trim().to_string())
        .unwrap_or_else(|| "application/octet-stream".into());

    let bytes = match resp.bytes().await {
        Ok(b) => b.to_vec(),
        Err(e) => {
            return Outcome::Unavailable {
                reason: format!("gdrive body: {e}"),
            };
        }
    };

    // Sometimes Google returns 200 with an HTML interstitial (e.g. the
    // virus-scan confirmation for big files, or a soft auth wall). Heuristic:
    // if mime is text/html and the body contains a sign-in form, treat as
    // needs_auth.
    if mime.starts_with("text/html") {
        let snippet = std::str::from_utf8(&bytes[..bytes.len().min(2048)]).unwrap_or("");
        let lc = snippet.to_ascii_lowercase();
        if lc.contains("sign in") || lc.contains("signin") || lc.contains("accounts.google.com") {
            return Outcome::NeedsAuth {
                provider: gd.kind.provider_label().into(),
            };
        }
    }

    let mut extraction = Extraction {
        schema_version: Extraction::CURRENT_SCHEMA_VERSION,
        source_url: source_url.to_string(),
        extractor: "gdrive".into(),
        extractor_version: None,
        title: title.clone().or_else(|| Some(format!("Drive {} ({})", gdrive_kind_label(gd.kind), gd.id))),
        author: None,
        published_at: None,
        content_type: Some(gd.kind.content_type()),
        language: None,
        duration_secs: None,
        description: None,
        body: None,
        transcript: None,
        labels: vec![],
        state: None,
        metrics: None,
        comments: vec![],
        thumbnail: None,
        attached: vec![],
        raw: Some(serde_json::json!({
            "gdrive": {
                "id": gd.id,
                "kind": gdrive_kind_label(gd.kind),
                "export_url": endpoint,
                "content_type_header": mime,
                "content_disposition_filename": title.clone(),
            }
        })),
    };

    // Text-shaped exports: body = decoded text, no attachment.
    // Binary exports: attached blob (subject to MAX_MEDIA_BYTES).
    let is_text = matches!(gd.kind, GDriveKind::Document | GDriveKind::Spreadsheet);
    if is_text {
        match String::from_utf8(bytes) {
            Ok(s) => extraction.body = Some(s),
            Err(e) => {
                return Outcome::Unavailable {
                    reason: format!("gdrive body utf8: {e}"),
                };
            }
        }
    } else {
        if (bytes.len() as u64) > Extraction::MAX_MEDIA_BYTES {
            return Outcome::Unavailable {
                reason: format!(
                    "gdrive {} > {} byte cap; manual fetch required",
                    bytes.len(),
                    Extraction::MAX_MEDIA_BYTES
                ),
            };
        }
        let digest = hash_bytes(&bytes);
        let bytes_len = bytes.len() as u64;
        if let Err(e) = store_blob(blobs, &digest, &bytes) {
            return Outcome::Unavailable {
                reason: format!("gdrive blob store: {e:#}"),
            };
        }
        let kind = match gd.kind {
            GDriveKind::Presentation => AttachmentKind::Image, // PDF closest to image semantically
            GDriveKind::File => match mime.split('/').next() {
                Some("image") => AttachmentKind::Image,
                Some("audio") => AttachmentKind::Audio,
                Some("video") => AttachmentKind::Video,
                _ => AttachmentKind::Image, // PDFs / generic binary land here
            },
            _ => unreachable!(),
        };
        extraction.attached.push(Attachment {
            kind,
            blob: digest,
            bytes: bytes_len,
            mime,
            is_thumbnail: false,
        });
    }

    match store_extraction(blobs, &extraction) {
        Ok((md, json)) => Outcome::Triaged {
            blob: Some(md),
            blob_json: Some(json),
        },
        Err(e) => Outcome::Unavailable {
            reason: format!("blob store: {e:#}"),
        },
    }
}

fn gdrive_kind_label(k: GDriveKind) -> &'static str {
    match k {
        GDriveKind::Document => "document",
        GDriveKind::Spreadsheet => "spreadsheet",
        GDriveKind::Presentation => "presentation",
        GDriveKind::File => "file",
    }
}

/// Parse a `filename` (or `filename*`) parameter out of a
/// Content-Disposition header. Handles the two forms:
///   - `attachment; filename="My Doc.md"`
///   - `attachment; filename*=UTF-8''My%20Doc.md`
///
/// Returns the filename stem (without extension) since Google's exports
/// always append a known suffix (`.md`, `.csv`, `.pdf`, ...) we'd rather
/// strip.
fn parse_filename_from_disposition(header: &str) -> Option<String> {
    // Prefer filename* (RFC 5987) when present -- it carries the original
    // Unicode filename; the unstarred `filename` is a fallback that may have
    // been lossily transliterated.
    let raw = header
        .split(';')
        .map(|p| p.trim())
        .find_map(|p| p.strip_prefix("filename*="))
        .map(|v| {
            // Form: UTF-8''percent-encoded-name
            v.split_once("''")
                .map(|(_charset, name)| percent_decode(name))
                .unwrap_or_else(|| v.to_string())
        })
        .or_else(|| {
            header
                .split(';')
                .map(|p| p.trim())
                .find_map(|p| p.strip_prefix("filename="))
                .map(|v| v.trim_matches('"').to_string())
        })?;
    // Strip the extension Google appends.
    let stem = raw.rsplit_once('.').map(|(a, _)| a.to_string()).unwrap_or(raw);
    if stem.is_empty() { None } else { Some(stem) }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(b) = u8::from_str_radix(hex, 16) {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod gdrive_tests {
    use super::*;

    #[test]
    fn parses_document() {
        let r = parse_gdrive_url("https://docs.google.com/document/d/ABC123/edit").unwrap();
        assert_eq!(r.id, "ABC123");
        assert_eq!(r.kind, GDriveKind::Document);
    }

    #[test]
    fn parses_spreadsheet() {
        let r = parse_gdrive_url(
            "https://docs.google.com/spreadsheets/d/XYZ_long-id.ok/edit#gid=0",
        )
        .unwrap();
        assert_eq!(r.id, "XYZ_long-id.ok");
        assert_eq!(r.kind, GDriveKind::Spreadsheet);
    }

    #[test]
    fn parses_presentation_with_query() {
        let r = parse_gdrive_url(
            "https://docs.google.com/presentation/d/PID42/edit?slide=42",
        )
        .unwrap();
        assert_eq!(r.id, "PID42");
        assert_eq!(r.kind, GDriveKind::Presentation);
    }

    #[test]
    fn parses_file_d_form() {
        let r = parse_gdrive_url("https://drive.google.com/file/d/FILEID/view").unwrap();
        assert_eq!(r.id, "FILEID");
        assert_eq!(r.kind, GDriveKind::File);
    }

    #[test]
    fn parses_open_query_form() {
        let r = parse_gdrive_url("https://drive.google.com/open?id=OPENID&authuser=0").unwrap();
        assert_eq!(r.id, "OPENID");
        assert_eq!(r.kind, GDriveKind::File);
    }

    #[test]
    fn rejects_folder_url() {
        assert!(parse_gdrive_url("https://drive.google.com/drive/folders/FID").is_none());
    }

    #[test]
    fn rejects_unrelated_host() {
        assert!(parse_gdrive_url("https://example.com/document/d/ABC/edit").is_none());
        assert!(parse_gdrive_url("https://github.com/owner/repo/issues/1").is_none());
    }

    #[test]
    fn rejects_drive_home() {
        assert!(parse_gdrive_url("https://drive.google.com/").is_none());
        assert!(parse_gdrive_url("https://docs.google.com/").is_none());
    }

    #[test]
    fn export_url_per_kind() {
        let doc = GDriveRef { id: "X".into(), kind: GDriveKind::Document };
        assert_eq!(
            gdrive_export_url(&doc),
            "https://docs.google.com/document/d/X/export?format=md"
        );
        let sheet = GDriveRef { id: "Y".into(), kind: GDriveKind::Spreadsheet };
        assert_eq!(
            gdrive_export_url(&sheet),
            "https://docs.google.com/spreadsheets/d/Y/export?format=csv"
        );
        let slides = GDriveRef { id: "Z".into(), kind: GDriveKind::Presentation };
        assert_eq!(
            gdrive_export_url(&slides),
            "https://docs.google.com/presentation/d/Z/export/pdf"
        );
        let file = GDriveRef { id: "F".into(), kind: GDriveKind::File };
        assert_eq!(
            gdrive_export_url(&file),
            "https://drive.google.com/uc?id=F&export=download"
        );
    }

    #[test]
    fn parses_filename_from_disposition_plain() {
        assert_eq!(
            parse_filename_from_disposition("attachment; filename=\"My Doc.md\""),
            Some("My Doc".into())
        );
    }

    #[test]
    fn parses_filename_from_disposition_rfc5987() {
        assert_eq!(
            parse_filename_from_disposition(
                "attachment; filename*=UTF-8''My%20Project%20Notes.csv"
            ),
            Some("My Project Notes".into())
        );
    }

    #[test]
    fn parses_filename_prefers_starred() {
        // Starred should win over the legacy `filename` when both present.
        assert_eq!(
            parse_filename_from_disposition(
                "attachment; filename=\"fallback.csv\"; filename*=UTF-8''Real%20Name.csv"
            ),
            Some("Real Name".into())
        );
    }
}

// ---------------------------------------------------------------------------
// Google Drive MCP client (auth bridge for private content)
// ---------------------------------------------------------------------------

/// Resolve which command the daemon should spawn for the Drive MCP server,
/// based on env vars. **MCP is preferred by default** -- on every daemon
/// startup we try to spawn the server. If it can't be reached (npx missing,
/// OAuth credentials not set up, server crashes during initialize), the
/// caller catches that failure and the daemon silently falls back to the
/// public-export gdrive path.
///
/// - `THOUGHTS_MCP_GDRIVE_CMD`: full argv as whitespace-separated tokens.
///   When set (non-empty), this is what the daemon spawns. Lets you point
///   at any compatible MCP server -- the upstream
///   `@modelcontextprotocol/server-gdrive` is *deprecated* and a community
///   replacement is the future-proof option.
/// - `THOUGHTS_MCP_GDRIVE`: opt-OUT switch. Values `0`, `false`, `no`,
///   `off` (case-insensitive) disable MCP entirely so Drive URLs always go
///   through the public-export path. Any other value (including unset)
///   keeps the default of "try MCP first."
///
/// Returns `Some(argv)` to attempt spawning, or `None` to skip MCP entirely.
/// Pure resolution of the gdrive MCP command from its two inputs: the
/// `THOUGHTS_MCP_GDRIVE` opt-out flag and the optional
/// `THOUGHTS_MCP_GDRIVE_CMD` override. Split out from env reading so the
/// precedence (opt-out > custom > default) is unit-testable without
/// mutating process environment.
///
/// Returns `None` when explicitly opted out, the parsed custom argv when a
/// non-blank override is set, otherwise the default npx invocation.
fn resolve_gdrive_mcp_cmd_from(flag: &str, custom_cmd: Option<&str>) -> Option<Vec<String>> {
    if matches!(flag.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off") {
        return None;
    }
    if let Some(s) = custom_cmd
        && !s.trim().is_empty()
    {
        let argv: Vec<String> = s.split_whitespace().map(str::to_owned).collect();
        if !argv.is_empty() {
            return Some(argv);
        }
    }
    Some(vec![
        "npx".into(),
        "-y".into(),
        "@modelcontextprotocol/server-gdrive".into(),
    ])
}

fn resolve_gdrive_mcp_cmd() -> Option<Vec<String>> {
    let flag = std::env::var("THOUGHTS_MCP_GDRIVE").unwrap_or_default();
    let custom = std::env::var("THOUGHTS_MCP_GDRIVE_CMD").ok();
    resolve_gdrive_mcp_cmd_from(&flag, custom.as_deref())
}

/// Spawn the configured Drive MCP server and complete the JSON-RPC
/// initialize handshake. The returned `RunningService` stays alive for the
/// daemon's lifetime; cleanup is implicit at process exit when the child's
/// stdio pipes close.
///
/// First-run auth is *not* automated here -- the user is expected to have
/// already completed the server's OAuth handshake interactively (the legacy
/// `@modelcontextprotocol/server-gdrive` requires running it once with the
/// `auth` argument). If credentials are missing the server will fail to
/// start and we surface the error so the daemon falls back to the
/// public-export gdrive path.
async fn spawn_gdrive_mcp(
    argv: &[String],
) -> eyre::Result<rmcp::service::RunningService<rmcp::service::RoleClient, ()>> {
    use rmcp::ServiceExt;
    use rmcp::transport::TokioChildProcess;

    let (program, rest) = argv
        .split_first()
        .ok_or_else(|| eyre::eyre!("empty mcp gdrive command"))?;
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(rest);
    // Point the server at our stable keys/credentials paths so it doesn't
    // hunt for `gcp-oauth.keys.json` inside its (volatile) npx cache dir.
    cmd.env("GDRIVE_OAUTH_PATH", gdrive_oauth_keys_path());
    cmd.env("GDRIVE_CREDENTIALS_PATH", gdrive_credentials_path());
    let transport = TokioChildProcess::new(cmd)
        .map_err(|e| eyre::eyre!("spawn {program}: {e}"))?;
    let svc = ()
        .serve(transport)
        .await
        .map_err(|e| eyre::eyre!("mcp initialize: {e}"))?;
    Ok(svc)
}

async fn fetch_gdrive_mcp(
    mcp: &rmcp::service::RunningService<rmcp::service::RoleClient, ()>,
    source_url: &str,
    gd: &GDriveRef,
    blobs: &Path,
) -> Outcome {
    use rmcp::model::{ReadResourceRequestParam, ResourceContents};

    // The official server exposes file content via the `gdrive:///<file_id>`
    // URI scheme; binary files come back base64 with a `blob` field, text /
    // exported-Doc content comes back as `text`.
    let uri = format!("gdrive:///{}", gd.id);
    let result = mcp
        .peer()
        .read_resource(ReadResourceRequestParam { uri: uri.clone() })
        .await;
    let resp = match result {
        Ok(r) => r,
        Err(e) => return classify_mcp_gdrive_error(e),
    };

    // Pull out the first content entry. The MCP spec allows multiple
    // (multi-page exports etc.); the gdrive server returns one per file.
    let Some(content) = resp.contents.into_iter().next() else {
        return Outcome::Unavailable {
            reason: "gdrive-mcp: empty resource response".into(),
        };
    };

    let (text_body, blob_bytes, mime) = match content {
        ResourceContents::TextResourceContents {
            text, mime_type, ..
        } => (Some(text), None, mime_type),
        ResourceContents::BlobResourceContents {
            blob, mime_type, ..
        } => {
            // The blob field is base64-encoded per MCP spec.
            let decoded = match base64_decode(&blob) {
                Some(b) => b,
                None => {
                    return Outcome::Unavailable {
                        reason: "gdrive-mcp: blob base64 decode failed".into(),
                    };
                }
            };
            (None, Some(decoded), mime_type)
        }
    };
    let mime = mime.unwrap_or_else(|| "application/octet-stream".to_string());

    let mut extraction = Extraction {
        schema_version: Extraction::CURRENT_SCHEMA_VERSION,
        source_url: source_url.to_string(),
        extractor: "gdrive-mcp".into(),
        extractor_version: None,
        title: Some(format!("Drive {} ({})", gdrive_kind_label(gd.kind), gd.id)),
        author: None,
        published_at: None,
        content_type: Some(gd.kind.content_type()),
        language: None,
        duration_secs: None,
        description: None,
        body: None,
        transcript: None,
        labels: vec![],
        state: None,
        metrics: None,
        comments: vec![],
        thumbnail: None,
        attached: vec![],
        raw: Some(serde_json::json!({
            "gdrive_mcp": {
                "id": gd.id,
                "kind": gdrive_kind_label(gd.kind),
                "uri": uri,
                "mime": mime,
            }
        })),
    };

    if let Some(text) = text_body {
        extraction.body = Some(text);
    } else if let Some(bytes) = blob_bytes {
        if (bytes.len() as u64) > Extraction::MAX_MEDIA_BYTES {
            return Outcome::Unavailable {
                reason: format!(
                    "gdrive-mcp {} > {} byte cap",
                    bytes.len(),
                    Extraction::MAX_MEDIA_BYTES
                ),
            };
        }
        let digest = hash_bytes(&bytes);
        let bytes_len = bytes.len() as u64;
        if let Err(e) = store_blob(blobs, &digest, &bytes) {
            return Outcome::Unavailable {
                reason: format!("gdrive-mcp blob store: {e:#}"),
            };
        }
        let kind = match mime.split('/').next() {
            Some("image") => AttachmentKind::Image,
            Some("audio") => AttachmentKind::Audio,
            Some("video") => AttachmentKind::Video,
            _ => AttachmentKind::Image,
        };
        extraction.attached.push(Attachment {
            kind,
            blob: digest,
            bytes: bytes_len,
            mime,
            is_thumbnail: false,
        });
    }

    match store_extraction(blobs, &extraction) {
        Ok((md, json)) => Outcome::Triaged {
            blob: Some(md),
            blob_json: Some(json),
        },
        Err(e) => Outcome::Unavailable {
            reason: format!("blob store: {e:#}"),
        },
    }
}

fn classify_mcp_gdrive_error(err: rmcp::ServiceError) -> Outcome {
    let msg = err.to_string();
    let lc = msg.to_ascii_lowercase();
    if lc.contains("permission")
        || lc.contains("unauthorized")
        || lc.contains("forbidden")
        || lc.contains("not authenticated")
    {
        return Outcome::NeedsAuth {
            provider: "google_drive".into(),
        };
    }
    if lc.contains("not found") || lc.contains("404") {
        return Outcome::Dead {
            reason: format!("gdrive-mcp: {msg}"),
        };
    }
    Outcome::Unavailable {
        reason: format!("gdrive-mcp: {msg}"),
    }
}

/// Minimal base64 decoder. We avoid pulling in a dep for the one place
/// in the codebase that needs it -- MCP `BlobResourceContents.blob` is
/// always RFC 4648 standard base64 (no URL-safe variant).
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    const TABLE: [i8; 128] = {
        let mut t = [-1i8; 128];
        let mut i = 0u8;
        while i < 26 {
            t[(b'A' + i) as usize] = i as i8;
            t[(b'a' + i) as usize] = (26 + i) as i8;
            i += 1;
        }
        let mut j = 0u8;
        while j < 10 {
            t[(b'0' + j) as usize] = (52 + j) as i8;
            j += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t
    };
    let bytes: Vec<u8> = s
        .bytes()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if bytes.is_empty() {
        return Some(Vec::new());
    }
    let unpadded: Vec<u8> = bytes.iter().copied().filter(|c| *c != b'=').collect();
    let mut out = Vec::with_capacity(unpadded.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for c in unpadded {
        let v = if (c as usize) < 128 {
            TABLE[c as usize]
        } else {
            -1
        };
        if v < 0 {
            return None;
        }
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1u32 << bits) - 1;
        }
    }
    Some(out)
}

#[cfg(test)]
mod base64_tests {
    use super::base64_decode;

    #[test]
    fn empty() {
        assert_eq!(base64_decode(""), Some(Vec::new()));
    }

    #[test]
    fn aligned() {
        assert_eq!(base64_decode("Zm9vYmFy"), Some(b"foobar".to_vec()));
    }

    #[test]
    fn pad1() {
        assert_eq!(base64_decode("Zm9vYmE="), Some(b"fooba".to_vec()));
    }

    #[test]
    fn pad2() {
        assert_eq!(base64_decode("Zm9vYg=="), Some(b"foob".to_vec()));
    }

    #[test]
    fn whitespace_tolerated() {
        assert_eq!(base64_decode("Zm9v\nYmFy"), Some(b"foobar".to_vec()));
        assert_eq!(base64_decode(" Zm9v YmFy "), Some(b"foobar".to_vec()));
    }

    #[test]
    fn rejects_invalid_chars() {
        assert!(base64_decode("Z!9v").is_none());
    }

    #[test]
    fn binary_roundtrip() {
        // 0x00..=0x09 encoded.
        let raw: Vec<u8> = (0..=9u8).collect();
        let encoded = "AAECAwQFBgcICQ==";
        assert_eq!(base64_decode(encoded), Some(raw));
    }
}

#[cfg(test)]
mod triage_logic_tests {
    use super::*;
    use thoughts::parse_molecule;

    /// Fresh temp dir for one test. The caller **must** bind the returned
    /// `TempDir` to a local variable for the duration of the test — dropping
    /// it early deletes the directory.
    fn tmp_dir() -> tempfile::TempDir {
        tempfile::TempDir::new().expect("create temp dir")
    }

    fn raw_mol(source: &str, origin: Option<&str>) -> Molecule {
        Molecule {
            id: "01TESTMOLECULE0000000000TT".into(),
            captured_at: "2026-01-01T00:00:00Z".into(),
            source: source.into(),
            state: STATE_RAW.into(),
            content_type: Some("text".into()),
            origin: origin.map(str::to_string),
            blob: None,
            blob_json: None,
            original_name: None,
            tags: Vec::new(),
            generated_tags: Vec::new(),
            provider: None,
            attempts: None,
            last_error: None,
            last_attempt_at: None,
            first_attempt_at: None,
        }
    }

    // ---- URL dispatch parsing -------------------------------------------
    // Design decision: github issue/PR URLs are recognized (issues + pull,
    // www variant, query/fragment/trailing-slash tolerant); anything else
    // returns None so dispatch falls through to gdrive/yt-dlp/jina.
    #[test]
    fn parse_github_url_recognizes_issue_and_pr() {
        let i = parse_github_url("https://github.com/owner/repo/issues/42").unwrap();
        assert_eq!((i.owner.as_str(), i.repo.as_str(), i.number), ("owner", "repo", 42));
        assert_eq!(i.kind, GhKind::Issue);

        let p = parse_github_url("https://github.com/o/r/pull/7").unwrap();
        assert_eq!(p.kind, GhKind::Pr);
        assert_eq!(p.number, 7);
    }

    #[test]
    fn parse_github_url_tolerates_www_query_fragment_and_trailing_slash() {
        assert!(parse_github_url("https://www.github.com/o/r/issues/1").is_some());
        let q = parse_github_url("https://github.com/o/r/issues/42?foo=bar#frag").unwrap();
        assert_eq!(q.number, 42);
        let t = parse_github_url("https://github.com/o/r/issues/42/").unwrap();
        assert_eq!(t.number, 42);
    }

    #[test]
    fn parse_github_url_rejects_non_github_and_malformed() {
        assert!(parse_github_url("https://example.com/o/r/issues/1").is_none());
        assert!(parse_github_url("https://github.com/o/r").is_none()); // too few segments
        assert!(parse_github_url("https://github.com/o/r/wiki/1").is_none()); // not issues/pull
        assert!(parse_github_url("https://github.com/o/r/issues/abc").is_none()); // non-numeric
    }

    // ---- provider classification ----------------------------------------
    // Design decision: provider_for labels a molecule's origin host for the
    // needs_auth path (so the user knows which credential to fix).
    #[test]
    fn provider_for_labels_known_hosts() {
        assert_eq!(provider_for("https://drive.google.com/file/d/X/view"), "google_drive");
        assert_eq!(provider_for("https://github.com/o/r"), "github_private");
        assert_eq!(provider_for("https://www.tiktok.com/@u/video/1"), "tiktok");
        assert_eq!(provider_for("https://example.com/x"), "example.com");
        assert_eq!(provider_for("not a url"), "unknown");
    }

    // ---- yt-dlp whitelist ------------------------------------------------
    // Design decision: only an explicit host whitelist routes to yt-dlp;
    // everything else falls through to the Jina reader.
    #[test]
    fn yt_dlp_whitelist_matches_only_listed_hosts() {
        assert_eq!(yt_dlp_provider_for("https://www.youtube.com/watch?v=x"), Some("youtube"));
        assert_eq!(yt_dlp_provider_for("https://youtu.be/x"), Some("youtube"));
        assert_eq!(yt_dlp_provider_for("https://tiktok.com/@u/video/1"), Some("tiktok"));
        assert_eq!(yt_dlp_provider_for("https://x.com/u/status/1"), Some("twitter"));
        // Not whitelisted -> None (handled by Jina).
        assert_eq!(yt_dlp_provider_for("https://example.com/v"), None);
        assert_eq!(yt_dlp_provider_for("https://github.com/o/r"), None);
    }

    // ---- retry backoff schedule -----------------------------------------
    // Design decision: ready_for_retry gates retries on an exponential
    // backoff (10min * 2^(attempts-1)) capped at max_backoff; a fresh
    // molecule with no last_attempt_at is always ready.
    fn at(minutes_ago: i64) -> String {
        (OffsetDateTime::now_utc() - time::Duration::minutes(minutes_ago))
            .format(&Rfc3339)
            .unwrap()
    }

    #[test]
    fn ready_for_retry_fresh_molecule_is_ready() {
        let m = raw_mol("url", Some("https://example.com"));
        assert!(ready_for_retry(&m, Duration::from_secs(86_400)));
    }

    #[test]
    fn ready_for_retry_respects_exponential_window() {
        let mut m = raw_mol("url", Some("https://example.com"));
        m.attempts = Some(1); // base window = 10 min
        m.last_attempt_at = Some(at(5));
        assert!(!ready_for_retry(&m, Duration::from_secs(86_400)), "5min < 10min window");
        m.last_attempt_at = Some(at(20));
        assert!(ready_for_retry(&m, Duration::from_secs(86_400)), "20min > 10min window");
    }

    #[test]
    fn ready_for_retry_caps_at_max_backoff() {
        let mut m = raw_mol("url", Some("https://example.com"));
        m.attempts = Some(10); // uncapped window would be ~36 hours
        let cap = Duration::from_secs(3600); // 1 hour cap
        m.last_attempt_at = Some(at(30));
        assert!(!ready_for_retry(&m, cap), "30min < 1h cap");
        m.last_attempt_at = Some(at(120));
        assert!(ready_for_retry(&m, cap), "2h > 1h cap");
    }

    // ---- apply() state machine ------------------------------------------
    // Design decision: triage outcomes drive raw -> triaged / needs_auth /
    // dead / unavailable, and unavailable escalates to dead at max_attempts.
    fn apply_and_reload(outcome: Outcome, mut starting: Molecule, max_attempts: u32) -> Molecule {
        let _dir = tmp_dir();
        let dir = _dir.path();
        let path = dir.join(format!("{}.md", starting.id));
        starting.id = path.file_stem().unwrap().to_str().unwrap().to_string();
        apply(&path, starting, "body".into(), outcome, max_attempts).expect("apply");
        parse_molecule(&path).expect("reload").meta
    }

    #[test]
    fn triaged_outcome_clears_retry_bookkeeping() {
        let mut m = raw_mol("url", Some("https://example.com"));
        m.attempts = Some(2);
        m.first_attempt_at = Some("2026-01-01T00:00:00Z".into());
        m.last_error = Some("prior failure".into());
        let out = apply_and_reload(
            Outcome::Triaged { blob: Some("md-sha".into()), blob_json: Some("json-sha".into()) },
            m, 8,
        );
        assert_eq!(out.state, STATE_TRIAGED);
        assert_eq!(out.blob.as_deref(), Some("md-sha"));
        assert_eq!(out.blob_json.as_deref(), Some("json-sha"));
        assert!(out.attempts.is_none(), "attempts cleared on success");
        assert!(out.first_attempt_at.is_none(), "first_attempt_at cleared on success");
        assert!(out.last_error.is_none(), "last_error cleared on success");
        assert!(out.last_attempt_at.is_some(), "last_attempt_at stamped");
    }

    #[test]
    fn unavailable_first_attempt_sets_attempt_bookkeeping() {
        let out = apply_and_reload(
            Outcome::Unavailable { reason: "timeout".into() },
            raw_mol("url", Some("https://example.com")),
            8,
        );
        assert_eq!(out.state, STATE_UNAVAILABLE);
        assert_eq!(out.attempts, Some(1));
        assert!(out.first_attempt_at.is_some());
        assert_eq!(out.last_error.as_deref(), Some("timeout"));
    }

    #[test]
    fn unavailable_escalates_to_dead_at_max_attempts() {
        let mut m = raw_mol("url", Some("https://example.com"));
        m.attempts = Some(2); // this is the 3rd
        m.first_attempt_at = Some("2026-01-01T00:00:00Z".into());
        let out = apply_and_reload(Outcome::Unavailable { reason: "still down".into() }, m, 3);
        assert_eq!(out.attempts, Some(3));
        assert_eq!(out.state, STATE_DEAD, "promoted to dead once attempts >= max");
        assert_eq!(
            out.first_attempt_at.as_deref(),
            Some("2026-01-01T00:00:00Z"),
            "first_attempt_at preserved across escalation"
        );
    }

    #[test]
    fn needs_auth_outcome_records_provider() {
        let out = apply_and_reload(
            Outcome::NeedsAuth { provider: "github_private".into() },
            raw_mol("url", Some("https://github.com/o/r")),
            8,
        );
        assert_eq!(out.state, STATE_NEEDS_AUTH);
        assert_eq!(out.provider.as_deref(), Some("github_private"));
    }

    #[test]
    fn dead_outcome_records_reason() {
        let out = apply_and_reload(
            Outcome::Dead { reason: "404 gone".into() },
            raw_mol("url", Some("https://example.com")),
            8,
        );
        assert_eq!(out.state, STATE_DEAD);
        assert_eq!(out.last_error.as_deref(), Some("404 gone"));
    }

    // ---- gh failure classification --------------------------------------
    // Design decision: a private-repo auth failure surfaces as NeedsAuth
    // (so the molecule parks in needs_auth), while a 404 is a retryable
    // Unavailable, not a permanent Dead.
    #[test]
    fn classify_gh_failure_maps_auth_and_notfound() {
        let gh_ref = GhRef { owner: "o".into(), repo: "r".into(), kind: GhKind::Issue, number: 1 };
        assert!(matches!(
            classify_gh_failure(&gh_ref, GhRun::NeedsAuth("login required".into())),
            Outcome::NeedsAuth { .. }
        ));
        assert!(matches!(
            classify_gh_failure(&gh_ref, GhRun::NotFound("404".into())),
            Outcome::Unavailable { .. }
        ));
    }

    // ---- yt-dlp command construction ------------------------------------
    // Design decision: metadata is fetched with --dump-single-json
    // --skip-download (no actual media download), via `yt-dlp` directly or
    // `uvx yt-dlp` as a fallback; the target URL is always the last arg.
    #[test]
    fn ytdlp_argv_direct_invokes_yt_dlp_with_metadata_flags() {
        use thoughts::doctor::YtDlpMode;
        let argv = ytdlp_metadata_argv(YtDlpMode::Direct, "https://youtu.be/x");
        assert_eq!(
            argv,
            vec![
                "yt-dlp",
                "--dump-single-json",
                "--skip-download",
                "--no-warnings",
                "--no-call-home",
                "https://youtu.be/x",
            ]
        );
    }

    #[test]
    fn ytdlp_argv_uvx_prefixes_uvx_yt_dlp() {
        use thoughts::doctor::YtDlpMode;
        let argv = ytdlp_metadata_argv(YtDlpMode::Uvx, "https://youtu.be/x");
        assert_eq!(argv[0], "uvx");
        assert_eq!(argv[1], "yt-dlp");
        assert_eq!(argv.last().unwrap(), "https://youtu.be/x");
        // Same metadata flags as the direct path, just shifted by one.
        assert!(argv.contains(&"--dump-single-json".to_string()));
        assert!(argv.contains(&"--skip-download".to_string()));
    }

    #[test]
    fn ytdlp_argv_unavailable_is_empty() {
        use thoughts::doctor::YtDlpMode;
        assert!(ytdlp_metadata_argv(YtDlpMode::Unavailable, "https://youtu.be/x").is_empty());
    }

    // ---- yt-dlp stderr classification -----------------------------------
    // Design decision: yt-dlp failures map to the same triage outcomes as
    // other fetchers -- auth walls -> NeedsAuth, gone -> Dead, extractor
    // breakage / unknown -> retryable Unavailable.
    #[test]
    fn classify_ytdlp_stderr_auth_walls_need_auth() {
        let url = "https://youtu.be/x";
        for msg in [
            "ERROR: Private video. Sign in if you've been granted access",
            "ERROR: Sign in to confirm your age",
            "ERROR: This video is members-only",
            "ERROR: Video not available in your country",
        ] {
            assert!(
                matches!(classify_ytdlp_stderr(msg, url), Outcome::NeedsAuth { .. }),
                "expected NeedsAuth for {msg:?}"
            );
        }
    }

    #[test]
    fn classify_ytdlp_stderr_gone_is_dead() {
        let url = "https://youtu.be/x";
        for msg in [
            "ERROR: Video unavailable. This video has been removed",
            "ERROR: HTTP Error 404: Not Found",
        ] {
            assert!(
                matches!(classify_ytdlp_stderr(msg, url), Outcome::Dead { .. }),
                "expected Dead for {msg:?}"
            );
        }
    }

    #[test]
    fn classify_ytdlp_stderr_extractor_breakage_is_unavailable() {
        let url = "https://youtu.be/x";
        assert!(matches!(
            classify_ytdlp_stderr("ERROR: Unable to extract player response", url),
            Outcome::Unavailable { .. }
        ));
        // Unknown failures also retry rather than dying permanently.
        assert!(matches!(
            classify_ytdlp_stderr("ERROR: some brand new yt-dlp message", url),
            Outcome::Unavailable { .. }
        ));
    }

    // ---- gdrive MCP command resolution ----------------------------------
    // Design decision: gdrive MCP is opt-out (default on); an explicit
    // THOUGHTS_MCP_GDRIVE_CMD overrides the default npx invocation;
    // precedence is opt-out > custom > default.
    #[test]
    fn gdrive_cmd_opt_out_values_disable() {
        for flag in ["0", "false", "no", "off", "OFF", "Off"] {
            assert_eq!(resolve_gdrive_mcp_cmd_from(flag, None), None, "flag {flag:?}");
        }
    }

    #[test]
    fn gdrive_cmd_defaults_to_npx_when_on_and_no_override() {
        for flag in ["", "1", "on", "true", "yes"] {
            assert_eq!(
                resolve_gdrive_mcp_cmd_from(flag, None),
                Some(vec![
                    "npx".to_string(),
                    "-y".to_string(),
                    "@modelcontextprotocol/server-gdrive".to_string(),
                ]),
                "flag {flag:?}"
            );
        }
    }

    #[test]
    fn gdrive_cmd_custom_override_is_parsed_into_argv() {
        assert_eq!(
            resolve_gdrive_mcp_cmd_from("", Some("my-server --port 7 --flag")),
            Some(vec![
                "my-server".to_string(),
                "--port".to_string(),
                "7".to_string(),
                "--flag".to_string(),
            ])
        );
    }

    #[test]
    fn gdrive_cmd_blank_override_falls_back_to_default() {
        // Whitespace-only or empty override is ignored, not treated as a
        // command with zero args.
        let default = Some(vec![
            "npx".to_string(),
            "-y".to_string(),
            "@modelcontextprotocol/server-gdrive".to_string(),
        ]);
        assert_eq!(resolve_gdrive_mcp_cmd_from("", Some("   ")), default);
        assert_eq!(resolve_gdrive_mcp_cmd_from("", Some("")), default);
    }

    #[test]
    fn gdrive_cmd_opt_out_beats_custom_override() {
        // Precedence: opt-out wins even if a custom command is also set.
        assert_eq!(resolve_gdrive_mcp_cmd_from("off", Some("my-server")), None);
    }

    // ---- atomization: triaged -> atomized ----------------------------------
    // Design decisions:
    // - FakeExtractor is injected in tests; no LLM / network needed.
    // - triaged molecule -> atomized + atom files written with provenance.
    // - THOUGHTS_ENRICH=0 (resolve_enrich_flag) parks molecules at triaged.
    // - Extractor failure maps to Unavailable with backoff bookkeeping.
    // - Re-extraction is skipped when the source blob SHA has not changed
    //   (sentinel-file approach).

    /// Build a minimal `Ctx` with the given extractor for test use.
    fn test_ctx(extractor: impl AtomExtractor + 'static) -> Ctx {
        use thoughts::embedding::FakeEmbedder;
        Ctx {
            client: reqwest::Client::new(),
            max_backoff: Duration::from_secs(86_400),
            max_attempts: 8,
            jina_key: None,
            yt_dlp_mode: thoughts::doctor::YtDlpMode::Unavailable,
            mcp_gdrive: None,
            extractor: std::sync::Arc::new(extractor),
            embedder: std::sync::Arc::new(DualEmbedder {
                primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
                secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
            }),
            index: std::sync::Arc::new(InMemoryIndex::new()),
            last_relink_at: tokio::sync::Mutex::new(None),
            relink_interval_secs: None,
        }
    }

    /// Create a molecule at `triaged` state in `dir` and return its path.
    fn triaged_mol_in(dir: &std::path::Path) -> (std::path::PathBuf, Molecule) {
        let mut m = raw_mol("manual", None);
        m.state = STATE_TRIAGED.into();
        let path = dir.join(format!("{}.md", m.id));
        thoughts::write_molecule(&path, &m, "body text. second sentence.").unwrap();
        (path, m)
    }

    #[tokio::test]
    async fn triaged_molecule_atomizes_with_fake_extractor() {
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");
        let (path, mol) = triaged_mol_in(dir);
        let ctx = test_ctx(thoughts::extraction::FakeExtractor);

        let outcome = atomize_molecule(&ctx, &mol, "body text. second sentence.", &blobs, &atoms).await;

        // The outcome must be Atomized.
        let atom_count = match outcome {
            Outcome::Atomized { atom_count } => atom_count,
            other => panic!("expected Atomized, got {other:?}"),
        };
        assert!(atom_count >= 1, "expected at least one atom from 'body text. second sentence.'");

        // Atom .md files must exist in atoms_dir.
        let entries: Vec<_> = std::fs::read_dir(&atoms)
            .expect("atoms dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("md"))
            .collect();
        assert_eq!(entries.len(), atom_count, "atom file count mismatch");

        // Each atom file must have the right provenance.
        for entry in &entries {
            let parsed = thoughts::parse_atom(&entry.path()).expect("parse atom");
            assert_eq!(parsed.meta.molecule_id, mol.id, "parent backlink");
            assert_eq!(parsed.meta.extractor, "FakeExtractor");
            assert_eq!(parsed.meta.prompt_version, PROMPT_VERSION);
            assert!(!parsed.meta.created_at.is_empty());
        }

        // apply() must write the molecule to atomized state.
        apply(&path, mol, "body text. second sentence.".into(),
              Outcome::Atomized { atom_count }, 8).unwrap();
        let reloaded = parse_molecule(&path).unwrap().meta;
        assert_eq!(reloaded.state, STATE_ATOMIZED);
        assert!(reloaded.last_attempt_at.is_some());
        assert!(reloaded.attempts.is_none(), "attempts cleared on atomized");
        assert!(reloaded.last_error.is_none(), "last_error cleared on atomized");
    }

    #[test]
    fn enrich_disabled_parks_at_triaged() {
        // When resolve_enrich_flag returns false, the tick loop skips triaged
        // molecules. We test the pure flag-resolution function directly
        // (the tick dispatch is covered by integration-level reasoning).
        use thoughts::extraction::resolve_enrich_flag;
        assert!(!resolve_enrich_flag("0"), "0 disables enrichment");
        assert!(!resolve_enrich_flag("false"), "false disables enrichment");
        assert!(!resolve_enrich_flag("off"), "off disables enrichment");
        // Default (empty = unset) keeps enrichment on.
        assert!(resolve_enrich_flag(""), "empty enables enrichment by default");
    }

    #[tokio::test]
    async fn extractor_failure_produces_unavailable() {
        /// An extractor that always fails.
        struct FailExtractor;
        impl AtomExtractor for FailExtractor {
            fn extract<'a>(
                &'a self,
                _molecule: &'a Molecule,
                _body: &'a str,
                _extraction: Option<&'a Extraction>,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<thoughts::extraction::AtomDraft>>> + Send + 'a>> {
                Box::pin(async { eyre::bail!("simulated extractor failure") })
            }
            fn extractor_name(&self) -> &'static str { "fail" }
            fn model_name(&self) -> String { "none".to_string() }
        }

        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");
        let (path, mol) = triaged_mol_in(dir);
        let ctx = test_ctx(FailExtractor);

        let outcome = atomize_molecule(&ctx, &mol, "body text. second sentence.", &blobs, &atoms).await;
        assert!(
            matches!(outcome, Outcome::Unavailable { .. }),
            "expected Unavailable, got {outcome:?}"
        );

        // apply() should use existing backoff machinery.
        apply(&path, mol, "body".into(), outcome, 8).unwrap();
        let reloaded = parse_molecule(&path).unwrap().meta;
        assert_eq!(reloaded.state, STATE_UNAVAILABLE);
        assert_eq!(reloaded.attempts, Some(1), "first attempt recorded");
        assert!(reloaded.first_attempt_at.is_some());
        assert!(reloaded.last_error.as_deref().unwrap_or("").contains("extractor"));
    }

    #[tokio::test]
    async fn extractor_failure_escalates_to_dead_at_max_attempts() {
        struct FailExtractor;
        impl AtomExtractor for FailExtractor {
            fn extract<'a>(
                &'a self,
                _molecule: &'a Molecule,
                _body: &'a str,
                _extraction: Option<&'a Extraction>,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<thoughts::extraction::AtomDraft>>> + Send + 'a>> {
                Box::pin(async { eyre::bail!("still failing") })
            }
            fn extractor_name(&self) -> &'static str { "fail" }
            fn model_name(&self) -> String { "none".to_string() }
        }

        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");
        let (path, mut mol) = triaged_mol_in(dir);
        mol.attempts = Some(7); // next attempt is the 8th (max)
        mol.first_attempt_at = Some("2026-01-01T00:00:00Z".into());
        thoughts::write_molecule(&path, &mol, "body").unwrap();

        let ctx = test_ctx(FailExtractor);
        let outcome = atomize_molecule(&ctx, &mol, "body", &blobs, &atoms).await;
        apply(&path, mol, "body".into(), outcome, 8).unwrap();

        let reloaded = parse_molecule(&path).unwrap().meta;
        assert_eq!(reloaded.state, STATE_DEAD, "should escalate to dead at max attempts");
        assert_eq!(reloaded.attempts, Some(8));
    }

    #[tokio::test]
    async fn re_extraction_skipped_when_blob_unchanged() {
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");

        // Give the molecule a blob SHA so should_skip_extraction can match it.
        let mut m = raw_mol("manual", None);
        m.state = STATE_TRIAGED.into();
        m.blob = Some("deadbeef1234".into());
        let path = dir.join(format!("{}.md", m.id));
        thoughts::write_molecule(&path, &m, "body").unwrap();

        // Write a sentinel as if a prior extraction run already completed.
        std::fs::create_dir_all(&atoms).unwrap();
        std::fs::write(atoms.join(format!("{}.done", m.id)), "deadbeef1234").unwrap();

        let ctx = test_ctx(thoughts::extraction::FakeExtractor);
        let outcome = atomize_molecule(&ctx, &m, "body", &blobs, &atoms).await;

        // Must be Atomized (skip path) without writing new atom files.
        assert!(
            matches!(outcome, Outcome::Atomized { .. }),
            "expected Atomized skip, got {outcome:?}"
        );
        // No new .md atom files should have been written (skip path returns
        // immediately without calling the extractor).
        let md_count = std::fs::read_dir(&atoms).unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("md"))
            .count();
        assert_eq!(md_count, 0, "no atoms written when blob unchanged");
    }

    #[tokio::test]
    async fn re_extraction_runs_when_blob_changes() {
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");

        let mut m = raw_mol("manual", None);
        m.state = STATE_TRIAGED.into();
        m.blob = Some("newblobsha".into());
        let path = dir.join(format!("{}.md", m.id));
        thoughts::write_molecule(&path, &m, "old content. new content.").unwrap();

        // Sentinel from a PRIOR blob SHA (different from current).
        std::fs::create_dir_all(&atoms).unwrap();
        std::fs::write(atoms.join(format!("{}.done", m.id)), "oldblobsha").unwrap();

        let ctx = test_ctx(thoughts::extraction::FakeExtractor);
        let outcome = atomize_molecule(&ctx, &m, "old content. new content.", &blobs, &atoms).await;

        // Must run the extractor (new blob) -> Atomized with atoms written.
        let atom_count = match outcome {
            Outcome::Atomized { atom_count } => atom_count,
            other => panic!("expected Atomized, got {other:?}"),
        };
        assert!(atom_count >= 1, "extractor should have run for new blob");
    }

    #[tokio::test]
    async fn empty_body_and_no_extraction_yields_zero_atoms() {
        // BUG 1 regression: a molecule with source="manual" and an empty body
        // must produce ZERO atoms, not atoms derived from "manual" (the source label).
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");

        let mut m = raw_mol("manual", None);
        m.state = STATE_TRIAGED.into();
        let path = dir.join(format!("{}.md", m.id));
        // Write with empty body.
        thoughts::write_molecule(&path, &m, "").unwrap();

        let ctx = test_ctx(thoughts::extraction::FakeExtractor);
        // Pass the empty body explicitly (as the caller would after parsing).
        let outcome = atomize_molecule(&ctx, &m, "", &blobs, &atoms).await;

        let atom_count = match outcome {
            Outcome::Atomized { atom_count } => atom_count,
            other => panic!("expected Atomized, got {other:?}"),
        };
        assert_eq!(atom_count, 0, "empty body + no extraction must yield zero atoms");

        // No atom .md files should have been written.
        let md_count = std::fs::read_dir(&atoms)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("md"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(md_count, 0, "no atom files must be written for empty body");
    }

    #[tokio::test]
    async fn real_body_extracts_atoms_from_body_text() {
        // BUG 1 regression: a molecule with a real body must extract atoms from
        // that body, not from source/origin metadata.
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let blobs = dir.join("blobs");

        let mut m = raw_mol("manual", None);
        m.state = STATE_TRIAGED.into();
        let body = "I think async Rust is underrated. The borrow checker eliminates data races.";
        let path = dir.join(format!("{}.md", m.id));
        thoughts::write_molecule(&path, &m, body).unwrap();

        let ctx = test_ctx(thoughts::extraction::FakeExtractor);
        let outcome = atomize_molecule(&ctx, &m, body, &blobs, &atoms).await;

        let atom_count = match outcome {
            Outcome::Atomized { atom_count } => atom_count,
            other => panic!("expected Atomized, got {other:?}"),
        };
        assert!(atom_count >= 1, "real body must yield at least one atom");

        // Atom text must come from the body, not from metadata like "manual".
        let entries: Vec<_> = std::fs::read_dir(&atoms)
            .expect("atoms dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("md"))
            .collect();
        for entry in &entries {
            let parsed = thoughts::parse_atom(&entry.path()).expect("parse atom");
            assert_ne!(
                parsed.meta.text.trim(), "manual",
                "atom text must not be the source metadata value"
            );
            assert!(
                parsed.meta.text.contains("Rust")
                    || parsed.meta.text.contains("async")
                    || parsed.meta.text.contains("borrow")
                    || parsed.meta.text.contains("data races"),
                "atom text must come from body: {:?}",
                parsed.meta.text
            );
        }
    }

    // ---- linking: atomized -> linked --------------------------------------
    // Design decisions:
    // - atomized molecule + FakeEmbedder -> Linked + nodes in index.
    // - Linking failure (embedder error) -> Unavailable with backoff.
    // - THOUGHTS_ENRICH=0 parks at atomized (same flag as extraction opt-out).
    // - apply() transitions molecule to linked state.

    /// Create an atomized molecule in `dir` with atom files in `atoms_dir`.
    fn atomized_mol_in(
        dir: &std::path::Path,
        atoms_dir: &std::path::Path,
    ) -> (std::path::PathBuf, Molecule) {
        let mut m = raw_mol("manual", None);
        m.state = STATE_ATOMIZED.into();
        let path = dir.join(format!("{}.md", m.id));
        thoughts::write_molecule(&path, &m, "linked body text.").unwrap();
        // Write one atom belonging to this molecule.
        let atom = thoughts::Atom {
            id: ulid::Ulid::new().to_string(),
            molecule_id: m.id.clone(),
            source_blob_sha: None,
            text: "test claim from atomized molecule".into(),
            kind: thoughts::Kind::Claim,
            tags: vec![],
            extractor: "fake".into(),
            prompt_version: "v1".into(),
            model: "fake".into(),
            embedding_model: None,
            created_at: "2026-01-01T00:00:00Z".into(),
        };
        thoughts::write_atom(atoms_dir, &atom).unwrap();
        (path, m)
    }

    #[tokio::test]
    async fn atomized_molecule_links_with_fake_embedder() {
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let (path, mol) = atomized_mol_in(dir, &atoms);
        let ctx = test_ctx(thoughts::extraction::FakeExtractor);

        let outcome = do_link_molecule(&ctx, &mol, "linked body text.", &atoms).await;

        let node_count = match outcome {
            Outcome::Linked { node_count } => node_count,
            other => panic!("expected Linked, got {other:?}"),
        };
        // 1 atom + 1 molecule = 2 nodes.
        assert_eq!(node_count, 2, "1 atom + 1 molecule = 2 nodes");

        // apply() must write the molecule to linked state.
        apply(&path, mol, "linked body text.".into(),
              Outcome::Linked { node_count }, 8).unwrap();
        let reloaded = parse_molecule(&path).unwrap().meta;
        assert_eq!(reloaded.state, STATE_LINKED);
        assert!(reloaded.last_attempt_at.is_some());
        assert!(reloaded.attempts.is_none(), "attempts cleared on linked");
        assert!(reloaded.last_error.is_none(), "last_error cleared on linked");
    }

    #[tokio::test]
    async fn link_failure_produces_unavailable() {
        use thoughts::embedding::FakeEmbedder;
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let (path, mol) = atomized_mol_in(dir, &atoms);

        // Both primary and secondary fail -> secondary must succeed, primary may fail.
        // To force a link failure, we can make the secondary embedder fail
        // (secondary must never fail in production, but this tests the Unavailable path).
        let ctx = Ctx {
            client: reqwest::Client::new(),
            max_backoff: Duration::from_secs(86_400),
            max_attempts: 8,
            jina_key: None,
            yt_dlp_mode: thoughts::doctor::YtDlpMode::Unavailable,
            mcp_gdrive: None,
            extractor: std::sync::Arc::new(thoughts::extraction::FakeExtractor),
            embedder: std::sync::Arc::new(DualEmbedder {
                primary: Box::new(FakeEmbedder::always_failing("bad-primary")),
                secondary: Box::new(FakeEmbedder::always_failing("bad-secondary")),
            }),
            index: std::sync::Arc::new(InMemoryIndex::new()),
            last_relink_at: tokio::sync::Mutex::new(None),
            relink_interval_secs: None,
        };

        let outcome = do_link_molecule(&ctx, &mol, "body", &atoms).await;
        assert!(
            matches!(outcome, Outcome::Unavailable { .. }),
            "secondary embedder failure must produce Unavailable: {outcome:?}"
        );

        apply(&path, mol, "body".into(), outcome, 8).unwrap();
        let reloaded = parse_molecule(&path).unwrap().meta;
        assert_eq!(reloaded.state, STATE_UNAVAILABLE);
        assert_eq!(reloaded.attempts, Some(1));
    }

    #[tokio::test]
    async fn linked_nodes_appear_in_index() {
        let _dir = tmp_dir();
        let dir = _dir.path();
        let atoms = dir.join("atoms");
        let (_, mol) = atomized_mol_in(dir, &atoms);
        let ctx = test_ctx(thoughts::extraction::FakeExtractor);

        let outcome = do_link_molecule(&ctx, &mol, "linked body text.", &atoms).await;
        assert!(matches!(outcome, Outcome::Linked { .. }), "expected Linked: {outcome:?}");

        // The molecule node must exist in the index.
        let mol_node_id = format!("molecule:{}", mol.id);
        let node = ctx.index.get_node(&mol_node_id).await.unwrap();
        assert!(node.is_some(), "molecule node must be in the index after linking");
        let node = node.unwrap();
        // Both spaces must be populated (FakeEmbedder never fails).
        assert!(node.primary_vec.is_some(), "primary vec must be present");
        assert!(!node.secondary_vec.is_empty(), "secondary vec must be present");
    }

    #[tokio::test]
    async fn linked_outcome_clears_retry_bookkeeping() {
        let mut m = raw_mol("manual", None);
        m.state = STATE_ATOMIZED.into();
        m.attempts = Some(2);
        m.first_attempt_at = Some("2026-01-01T00:00:00Z".into());
        m.last_error = Some("prior failure".into());
        let out = apply_and_reload(Outcome::Linked { node_count: 3 }, m, 8);
        assert_eq!(out.state, STATE_LINKED);
        assert!(out.attempts.is_none(), "attempts cleared on linked");
        assert!(out.first_attempt_at.is_none(), "first_attempt_at cleared on linked");
        assert!(out.last_error.is_none(), "last_error cleared on linked");
        assert!(out.last_attempt_at.is_some(), "last_attempt_at stamped");
    }
}

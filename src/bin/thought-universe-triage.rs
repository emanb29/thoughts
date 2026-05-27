use std::path::Path;
use std::time::Duration;

use clap::Parser;
use eyre::{Context, Result};
use reqwest::{StatusCode, redirect::Policy};
use thoughts::{
    Molecule, blobs_dir, hash_bytes, now_rfc3339_seconds, parse_molecule, scan_molecules,
    store_blob, thoughts_dir, write_molecule,
};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::time::{MissedTickBehavior, interval};

const STATE_RAW: &str = "raw";
const STATE_TRIAGED: &str = "triaged";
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
    Triaged { blob: Option<String> },
    NeedsAuth { provider: String },
    /// Definitively gone -- no retry. Used only when the source explicitly
    /// says so (direct 404/410 on the target) or the molecule itself is
    /// malformed beyond repair.
    Dead { reason: String },
    /// Transient or ambiguous failure -- retry with backoff. Promoted to
    /// `Dead` once attempts exceeds `--max-attempts`.
    Unavailable { reason: String },
}

struct Ctx {
    client: reqwest::Client,
    max_backoff: Duration,
    max_attempts: u32,
    /// Optional Jina Reader API key. We try anonymous first to preserve the
    /// key's token quota; only fall back to the key when the anonymous request
    /// is rejected for rate-limit or payment reasons.
    jina_key: Option<String>,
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
    if jina_key.is_some() {
        eprintln!("triage: JINA_API_KEY present (fallback for rate-limit / payment failures)");
    }
    let ctx = Ctx {
        client,
        max_backoff: Duration::from_secs(cli.max_backoff),
        max_attempts: cli.max_attempts,
        jina_key,
    };

    if cli.once {
        return tick(&ctx).await;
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

async fn tick(ctx: &Ctx) -> Result<()> {
    let root = thoughts_dir();
    let paths = scan_molecules(&root)?;
    let blobs = blobs_dir(&root);
    let mut acted = 0usize;
    for path in paths {
        let parsed = match parse_molecule(&path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("triage: skip {}: {e:#}", path.display());
                continue;
            }
        };
        let actionable = matches!(
            parsed.meta.state.as_str(),
            STATE_RAW | STATE_UNAVAILABLE
        );
        if !actionable {
            continue;
        }
        if !ready_for_retry(&parsed.meta, ctx.max_backoff) {
            continue;
        }
        let outcome = process(ctx, &parsed.meta, &blobs).await;
        apply(&path, parsed.meta, parsed.body, outcome, ctx.max_attempts)?;
        acted += 1;
    }
    if acted > 0 {
        eprintln!("triage: tick acted on {acted} molecule(s)");
    }
    Ok(())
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
                Outcome::Triaged { blob: None }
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
            fetch_url(ctx, url, blobs).await
        }
        "manual" | "clipboard" | "voice" | "agent" => Outcome::Triaged { blob: None },
        other => Outcome::Unavailable {
            reason: format!("unknown source: {other}"),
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
        let digest = hash_bytes(&resp.body);
        if let Err(e) = store_blob(blobs, &digest, &resp.body) {
            return Outcome::Unavailable {
                reason: format!("blob store: {e:#}"),
            };
        }
        return Outcome::Triaged { blob: Some(digest) };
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
    match outcome {
        Outcome::Triaged { blob } => {
            meta.state = STATE_TRIAGED.into();
            if let Some(b) = blob {
                meta.blob = Some(b);
            }
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
            meta.attempts = None;
            meta.first_attempt_at = None;
            meta.provider = None;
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
    eprintln!(
        "triage: {} -> {}{}",
        meta.id,
        meta.state,
        meta.attempts
            .map(|n| format!(" (attempt {n})"))
            .unwrap_or_default()
    );
    Ok(())
}

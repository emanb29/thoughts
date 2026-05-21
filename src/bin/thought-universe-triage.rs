use std::path::Path;
use std::time::Duration;

use eyre::{Context, Result};
use clap::Parser;
use reqwest::{StatusCode, redirect::Policy};
use thoughts::{
    Molecule, blobs_dir, hash_bytes, now_rfc3339_seconds, parse_molecule, scan_molecules,
    store_blob, thoughts_dir, write_molecule,
};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::time::{MissedTickBehavior, interval};

#[derive(Parser)]
#[command(name = "thought-universe-triage", about = "Thought-universe triage daemon", version)]
struct Cli {
    /// Run a single tick and exit instead of looping forever.
    #[arg(long)]
    once: bool,
    /// Tick interval in seconds.
    #[arg(long, default_value_t = 60)]
    interval: u64,
    /// Cap on backoff between retries, in seconds.
    #[arg(long, default_value_t = 3600)]
    max_backoff: u64,
    /// HTTP fetch timeout, in seconds.
    #[arg(long, default_value_t = 30)]
    fetch_timeout: u64,
}

#[derive(Debug)]
enum Outcome {
    Triaged { blob: Option<String> },
    NeedsAuth { provider: String },
    Dead { reason: String },
    Backoff { reason: String },
}

struct Ctx {
    client: reqwest::Client,
    max_backoff: Duration,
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

    let ctx = Ctx {
        client,
        max_backoff: Duration::from_secs(cli.max_backoff),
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
        if parsed.meta.state != "raw" {
            continue;
        }
        if !ready_for_retry(&parsed.meta, ctx.max_backoff) {
            continue;
        }
        let outcome = process(ctx, &parsed.meta, &blobs).await;
        apply(&path, parsed.meta, parsed.body, outcome)?;
        acted += 1;
    }
    if acted > 0 {
        eprintln!("triage: tick acted on {acted} molecule(s)");
    }
    Ok(())
}

fn ready_for_retry(meta: &Molecule, max_backoff: Duration) -> bool {
    let Some(last) = meta.last_attempt_at.as_deref() else {
        return true;
    };
    let Ok(last_at) = OffsetDateTime::parse(last, &Rfc3339) else {
        return true;
    };
    let attempts = meta.attempts.unwrap_or(0);
    let backoff_secs = 60u64.saturating_mul(1u64 << attempts.min(12));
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
        other => Outcome::Backoff {
            reason: format!("unknown source: {other}"),
        },
    }
}

async fn fetch_url(ctx: &Ctx, url: &str, blobs: &Path) -> Outcome {
    let resp = match ctx.client.get(url).send().await {
        Ok(r) => r,
        Err(e) => {
            return Outcome::Backoff {
                reason: format!("send error: {e}"),
            };
        }
    };
    let status = resp.status();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Outcome::NeedsAuth {
            provider: provider_for(url),
        };
    }
    if status == StatusCode::NOT_FOUND || status == StatusCode::GONE {
        return Outcome::Dead {
            reason: format!("HTTP {status}"),
        };
    }
    if status.is_server_error() {
        return Outcome::Backoff {
            reason: format!("HTTP {status}"),
        };
    }
    if !status.is_success() {
        return Outcome::Backoff {
            reason: format!("unexpected HTTP {status}"),
        };
    }
    let bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            return Outcome::Backoff {
                reason: format!("body read: {e}"),
            };
        }
    };
    let digest = hash_bytes(&bytes);
    if let Err(e) = store_blob(blobs, &digest, &bytes) {
        return Outcome::Backoff {
            reason: format!("blob store: {e:#}"),
        };
    }
    Outcome::Triaged { blob: Some(digest) }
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

fn apply(path: &Path, mut meta: Molecule, body: String, outcome: Outcome) -> Result<()> {
    let now = now_rfc3339_seconds()?;
    match outcome {
        Outcome::Triaged { blob } => {
            meta.state = "triaged".into();
            if let Some(b) = blob {
                meta.blob = Some(b);
            }
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
            meta.attempts = None;
            meta.provider = None;
        }
        Outcome::NeedsAuth { provider } => {
            meta.state = "needs_auth".into();
            meta.provider = Some(provider);
            meta.last_attempt_at = Some(now);
            meta.last_error = None;
        }
        Outcome::Dead { reason } => {
            meta.state = "dead".into();
            meta.last_attempt_at = Some(now);
            meta.last_error = Some(reason);
        }
        Outcome::Backoff { reason } => {
            meta.attempts = Some(meta.attempts.unwrap_or(0).saturating_add(1));
            meta.last_attempt_at = Some(now);
            meta.last_error = Some(reason);
        }
    }
    write_molecule(path, &meta, &body)?;
    eprintln!("triage: {} -> {}", meta.id, meta.state);
    Ok(())
}

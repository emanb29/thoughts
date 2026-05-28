use std::io::{self, Read};
use std::path::Path;

use eyre::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use thoughts::{
    Molecule, Parsed, blobs_dir, copy_to_blob, now_rfc3339_seconds, parse_molecule,
    scan_molecules, thoughts_dir, write_molecule,
};
use ulid::Ulid;

#[derive(Parser)]
#[command(name = "t", about = "Drop thoughts into the universe", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Capture a new molecule into the inbox.
    Add {
        /// Thought text, URL, or (with --source file) a file path. If omitted, read from stdin.
        target: Option<String>,
        /// Where the thought came from. Auto-detected as `url` for http(s) targets; otherwise `manual`.
        #[arg(long, value_enum)]
        source: Option<Source>,
        /// Optional origin override (URL, file path, voice-note path, etc.).
        #[arg(long)]
        origin: Option<String>,
        /// Optional commentary stored as the molecule body for url/file captures.
        #[arg(long)]
        note: Option<String>,
    },
    /// List molecules in the thought universe, newest first.
    ///
    /// With a prefix, lists only molecules whose ULID starts with it.
    #[command(name = "ls", visible_alias = "list")]
    List {
        /// Optional ULID prefix to filter by.
        prefix: Option<String>,
    },
    /// Check that external tools (gh, yt-dlp, ffmpeg) are installed and
    /// authenticated. Prints status and OS-specific install suggestions
    /// for anything missing.
    Doctor,
    /// Interactively run the auth flow for every dependency that needs it
    /// (currently gh and the Google Drive MCP server). Skips tools that
    /// are already authenticated.
    #[command(name = "auth-all")]
    AuthAll,
}

#[derive(Copy, Clone, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Source {
    Manual,
    Clipboard,
    Voice,
    Url,
    File,
    Agent,
}

impl Source {
    fn as_str(self) -> &'static str {
        match self {
            Source::Manual => "manual",
            Source::Clipboard => "clipboard",
            Source::Voice => "voice",
            Source::Url => "url",
            Source::File => "file",
            Source::Agent => "agent",
        }
    }
}

fn is_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://")
}

/// Recognize the canonical GitHub reference form `owner/repo#N` and expand it
/// into a full URL. Returns `None` if `s` doesn't match the shape.
///
/// We always expand to `/issues/N`; GitHub web auto-redirects to `/pull/N`
/// if the number turns out to be a PR, and the triage daemon's gh dispatch
/// tries both kinds when fetching.
fn canonicalize_github_ref(s: &str) -> Option<String> {
    let (owner_repo, num) = s.split_once('#')?;
    let (owner, repo) = owner_repo.split_once('/')?;
    let valid_ident = |x: &str| {
        !x.is_empty()
            && x.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    };
    if !valid_ident(owner) || !valid_ident(repo) {
        return None;
    }
    if num.is_empty() || !num.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(format!("https://github.com/{owner}/{repo}/issues/{num}"))
}

fn read_stdin() -> Result<String> {
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .context("reading thought from stdin")?;
    Ok(buf)
}

fn add(
    target: Option<String>,
    source: Option<Source>,
    origin: Option<String>,
    note: Option<String>,
) -> Result<()> {
    let target = match target {
        Some(s) => s,
        None => read_stdin()?,
    };
    let target = target.trim().to_string();
    eyre::ensure!(!target.is_empty(), "refusing to capture empty thought");

    // If the user typed the canonical GitHub form (owner/repo#N), expand it
    // into a URL but remember the original for the molecule body so `t ls`
    // preview shows what the user actually typed.
    let (target, canonical_input) = match canonicalize_github_ref(&target) {
        Some(url) => (url, Some(target)),
        None => (target, None),
    };

    let source = source.unwrap_or_else(|| {
        if is_url(&target) {
            Source::Url
        } else {
            Source::Manual
        }
    });

    let root = thoughts_dir();
    let blobs = blobs_dir(&root);

    let (body, origin, blob, original_name) = match source {
        Source::File => {
            let path = Path::new(&target);
            eyre::ensure!(
                path.is_file(),
                "--source file expects an existing file path, got: {}",
                target
            );
            let abs = std::fs::canonicalize(path)
                .with_context(|| format!("resolving {}", path.display()))?;
            let digest = copy_to_blob(&blobs, &abs)?;
            let name = abs
                .file_name()
                .and_then(|s| s.to_str())
                .map(str::to_owned);
            let body = note.unwrap_or_default();
            let origin = origin.or_else(|| abs.to_str().map(str::to_owned));
            (body, origin, Some(digest), name)
        }
        Source::Url => {
            let body = note
                .or(canonical_input)
                .unwrap_or_else(|| target.clone());
            let origin = origin.or_else(|| Some(target.clone()));
            (body, origin, None, None)
        }
        _ => (note.unwrap_or(target), origin, None, None),
    };

    let id = Ulid::new().to_string();
    let captured_at = now_rfc3339_seconds()?;

    let molecule = Molecule {
        id: id.clone(),
        captured_at,
        source: source.as_str().to_string(),
        state: "raw".to_string(),
        content_type: Some("text".to_string()),
        origin,
        blob,
        blob_json: None,
        original_name,
        tags: Vec::new(),
        provider: None,
        attempts: None,
        last_error: None,
        last_attempt_at: None,
        first_attempt_at: None,
    };

    let inbox = root.join("inbox");
    let path = inbox.join(format!("{id}.md"));
    write_molecule(&path, &molecule, &body)?;
    println!("{}", path.display());
    Ok(())
}

fn preview(parsed: &Parsed) -> String {
    let pick = match parsed.meta.source.as_str() {
        "url" => parsed.meta.origin.clone().unwrap_or_default(),
        "file" => {
            let name = parsed.meta.original_name.as_deref().unwrap_or("?");
            let short = parsed
                .meta
                .blob
                .as_deref()
                .map(|s| &s[..s.len().min(8)])
                .unwrap_or("");
            format!("{name} [{short}]")
        }
        _ => parsed.body.lines().next().unwrap_or("").to_string(),
    };
    let pick = pick.trim();
    let max = 60;
    if pick.chars().count() > max {
        let truncated: String = pick.chars().take(max - 1).collect();
        format!("{truncated}…")
    } else {
        pick.to_string()
    }
}

fn list(prefix: Option<String>) -> Result<()> {
    let root = thoughts_dir();
    let mut paths = scan_molecules(&root)?;
    if let Some(pfx) = prefix.as_deref() {
        paths.retain(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|stem| stem.starts_with(pfx))
        });
    }
    paths.reverse();
    if paths.is_empty() {
        match prefix {
            Some(p) => eyre::bail!("no molecules in {} match {p:?}", root.display()),
            None => {
                eprintln!("(no molecules in {})", root.display());
                return Ok(());
            }
        }
    }
    for path in paths {
        let parsed = match parse_molecule(&path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("skip {}: {e:#}", path.display());
                continue;
            }
        };
        println!(
            "{}  {}  {:<8} {:<10} {}",
            parsed.meta.id,
            parsed.meta.captured_at,
            parsed.meta.source,
            parsed.meta.state,
            preview(&parsed),
        );
    }
    Ok(())
}

/// Print the prereq report and OS-specific install suggestions for any
/// missing tools.
fn doctor() -> Result<()> {
    use thoughts::doctor::{check_all, detect_os, install_suggestions, os_label, PrereqStatus};

    let prereqs = check_all();
    let os = detect_os();

    println!("Prereqs:");
    for p in &prereqs {
        let glyph = p.status.glyph();
        let version = p.version.as_deref().unwrap_or("");
        let note = match &p.status {
            PrereqStatus::Present => p
                .note
                .as_deref()
                .map(|n| n.to_string())
                .unwrap_or_default(),
            PrereqStatus::Missing => "not found".into(),
            PrereqStatus::Problem(s) => s.clone(),
        };
        println!("  {glyph} {:<8} {:<32} {note}", p.name, version);
        println!("    {}", p.purpose);
    }

    let missing: Vec<_> = prereqs
        .iter()
        .filter(|p| !p.status.is_ok())
        .collect();

    if missing.is_empty() {
        println!();
        println!("All prereqs ready.");
        return Ok(());
    }

    println!();
    println!("Suggested install for missing tools ({} detected):", os_label(os));
    for p in &missing {
        println!("  {}:", p.name);
        for line in install_suggestions(p.name, os) {
            println!("    {line}");
        }
    }
    Ok(())
}

/// Run each known auth flow sequentially, inheriting stdio so the user
/// can interact with each tool directly. Tools that are already authed
/// are skipped (gh's `auth status` check makes this reliable; the
/// gdrive-mcp server's `auth` subcommand is itself idempotent so we
/// always run it and let it short-circuit).
fn auth_all() -> Result<()> {
    use std::process::Command;

    println!("Running interactive auth for every dependency that needs it.\n");
    let mut ran = 0usize;
    let mut skipped = 0usize;
    let mut failed: Vec<&'static str> = Vec::new();

    // --- gh ---------------------------------------------------------------
    if !gh_already_authed() {
        println!("→ gh: launching `gh auth login --web`");
        match Command::new("gh").args(["auth", "login", "--web"]).status() {
            Ok(s) if s.success() => ran += 1,
            Ok(_) | Err(_) => failed.push("gh"),
        }
    } else {
        println!("✓ gh: already authenticated, skipping");
        skipped += 1;
    }
    println!();

    // --- gdrive-mcp -------------------------------------------------------
    // The legacy reference server's `auth` subcommand is idempotent (re-runs
    // are safe and short-circuit when creds are already fresh), so we don't
    // try to predict whether it's needed -- we just run it and let it
    // decide. The npm package is downloaded into the user's npx cache; the
    // server then opens a browser itself (or prints a URL we'd want to
    // hand to `doctor::open_url` if the server didn't).
    println!("→ gdrive-mcp: launching `npx -y @modelcontextprotocol/server-gdrive auth`");
    match Command::new("npx")
        .args(["-y", "@modelcontextprotocol/server-gdrive", "auth"])
        .status()
    {
        Ok(s) if s.success() => ran += 1,
        Ok(_) | Err(_) => failed.push("gdrive-mcp"),
    }

    println!();
    println!(
        "Done. {ran} flow{} ran, {skipped} skipped (already authed){}.",
        if ran == 1 { "" } else { "s" },
        if failed.is_empty() {
            String::new()
        } else {
            format!(", {} failed: {}", failed.len(), failed.join(", "))
        },
    );
    if !failed.is_empty() {
        eyre::bail!("auth-all: {} flow(s) failed", failed.len());
    }
    Ok(())
}

fn gh_already_authed() -> bool {
    std::process::Command::new("gh")
        .args(["auth", "status"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn main() -> Result<()> {
    color_eyre::install()?;
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Add {
            target,
            source,
            origin,
            note,
        } => add(target, source, origin, note),
        Cmd::List { prefix } => list(prefix),
        Cmd::Doctor => doctor(),
        Cmd::AuthAll => auth_all(),
    }
}

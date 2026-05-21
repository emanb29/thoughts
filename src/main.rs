use std::io::{self, Read};
use std::path::Path;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use thoughts::{
    Molecule, Parsed, blobs_dir, copy_to_blob, find_by_prefix, now_rfc3339_seconds, parse_molecule,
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
    List,
    /// Show a molecule by ID (full ULID or any unique prefix).
    Show {
        /// Molecule ID or prefix.
        id: String,
    },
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
    anyhow::ensure!(!target.is_empty(), "refusing to capture empty thought");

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
            anyhow::ensure!(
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
            let body = note.unwrap_or_else(|| target.clone());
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
        original_name,
        tags: Vec::new(),
        provider: None,
        attempts: None,
        last_error: None,
        last_attempt_at: None,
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

fn list() -> Result<()> {
    let root = thoughts_dir();
    let mut paths = scan_molecules(&root)?;
    paths.reverse();
    if paths.is_empty() {
        eprintln!("(no molecules in {})", root.display());
        return Ok(());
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

fn show(id: String) -> Result<()> {
    let root = thoughts_dir();
    let path = find_by_prefix(&root, &id)?;
    let parsed = parse_molecule(&path)?;
    println!("Path:           {}", parsed.path.display());
    println!("ID:             {}", parsed.meta.id);
    println!("Captured:       {}", parsed.meta.captured_at);
    println!("Source:         {}", parsed.meta.source);
    println!("State:          {}", parsed.meta.state);
    if let Some(ct) = &parsed.meta.content_type {
        println!("Content-Type:   {ct}");
    }
    if let Some(origin) = &parsed.meta.origin {
        println!("Origin:         {origin}");
    }
    if let Some(blob) = &parsed.meta.blob {
        println!("Blob:           {blob}");
    }
    if let Some(name) = &parsed.meta.original_name {
        println!("Original-Name:  {name}");
    }
    if let Some(provider) = &parsed.meta.provider {
        println!("Provider:       {provider}");
    }
    if let Some(attempts) = parsed.meta.attempts {
        println!("Attempts:       {attempts}");
    }
    if let Some(last_at) = &parsed.meta.last_attempt_at {
        println!("Last-Attempt:   {last_at}");
    }
    if let Some(err) = &parsed.meta.last_error {
        println!("Last-Error:     {err}");
    }
    if !parsed.meta.tags.is_empty() {
        println!("Tags:           {}", parsed.meta.tags.join(", "));
    }
    println!();
    let body = parsed.body.trim();
    if !body.is_empty() {
        println!("{body}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Add {
            target,
            source,
            origin,
            note,
        } => add(target, source, origin, note),
        Cmd::List => list(),
        Cmd::Show { id } => show(id),
    }
}

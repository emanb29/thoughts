use std::io::{self, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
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

#[derive(Serialize)]
struct Molecule<'a> {
    id: &'a str,
    captured_at: &'a str,
    source: Source,
    state: &'static str,
    content_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    origin: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blob: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    original_name: Option<&'a str>,
    tags: [&'static str; 0],
}

fn thoughts_dir() -> PathBuf {
    std::env::var_os("THOUGHTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME not set");
            PathBuf::from(home).join("thoughts")
        })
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

fn hash_and_store(src: &Path, blobs_dir: &Path) -> Result<String> {
    let mut file = std::fs::File::open(src)
        .with_context(|| format!("opening {}", src.display()))?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher).with_context(|| format!("hashing {}", src.display()))?;
    let digest = hex::encode(hasher.finalize());

    std::fs::create_dir_all(blobs_dir)
        .with_context(|| format!("creating {}", blobs_dir.display()))?;
    let dest = blobs_dir.join(&digest);
    if !dest.exists() {
        std::fs::copy(src, &dest)
            .with_context(|| format!("copying {} -> {}", src.display(), dest.display()))?;
    }
    Ok(digest)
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
    let blobs_dir = root.join("pool").join("blobs");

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
            let digest = hash_and_store(&abs, &blobs_dir)?;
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

    let now = OffsetDateTime::now_utc()
        .replace_nanosecond(0)
        .context("truncating captured_at to seconds")?;
    let id = Ulid::new().to_string();
    let captured_at = now.format(&Rfc3339).context("formatting captured_at")?;

    let molecule = Molecule {
        id: &id,
        captured_at: &captured_at,
        source,
        state: "raw",
        content_type: "text",
        origin: origin.as_deref(),
        blob: blob.as_deref(),
        original_name: original_name.as_deref(),
        tags: [],
    };
    let frontmatter = serde_yaml::to_string(&molecule).context("serializing frontmatter")?;

    let inbox = root.join("inbox");
    std::fs::create_dir_all(&inbox)
        .with_context(|| format!("creating {}", inbox.display()))?;
    let path = inbox.join(format!("{id}.md"));
    let contents = format!("---\n{frontmatter}---\n\n{body}\n");
    std::fs::write(&path, contents).with_context(|| format!("writing {}", path.display()))?;

    println!("{}", path.display());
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
    }
}

use std::io::{self, Read};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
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
        /// Thought text. If omitted, read from stdin.
        text: Option<String>,
        /// Where the thought came from.
        #[arg(long, value_enum, default_value_t = Source::Manual)]
        source: Source,
        /// Optional origin (URL, file path, voice-note path, etc.).
        #[arg(long)]
        origin: Option<String>,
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

fn add(text: Option<String>, source: Source, origin: Option<String>) -> Result<()> {
    let body = match text {
        Some(s) => s,
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("reading thought from stdin")?;
            buf
        }
    };
    let body = body.trim();
    anyhow::ensure!(!body.is_empty(), "refusing to capture empty thought");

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
        tags: [],
    };
    let frontmatter = serde_yaml::to_string(&molecule).context("serializing frontmatter")?;

    let inbox = thoughts_dir().join("inbox");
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
        Cmd::Add { text, source, origin } => add(text, source, origin),
    }
}

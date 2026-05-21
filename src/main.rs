use std::io::{self, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use gray_matter::Matter;
use gray_matter::engine::YAML;
use serde::{Deserialize, Serialize};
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

#[derive(Deserialize)]
struct MoleculeMeta {
    id: String,
    captured_at: String,
    source: String,
    state: String,
    #[serde(default)]
    content_type: Option<String>,
    #[serde(default)]
    origin: Option<String>,
    #[serde(default)]
    blob: Option<String>,
    #[serde(default)]
    original_name: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
}

fn thoughts_dir() -> PathBuf {
    std::env::var_os("THOUGHTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME not set");
            PathBuf::from(home).join("thoughts")
        })
}

fn molecule_dirs(root: &Path) -> Vec<PathBuf> {
    vec![root.join("inbox"), root.join("pool").join("molecules")]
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

struct Parsed {
    meta: MoleculeMeta,
    body: String,
    path: PathBuf,
}

fn parse_molecule(path: &Path) -> Result<Parsed> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let matter = Matter::<YAML>::new();
    let parsed = matter.parse(&raw);
    let fm = parsed
        .data
        .ok_or_else(|| anyhow::anyhow!("no frontmatter in {}", path.display()))?;
    let meta: MoleculeMeta = fm
        .deserialize()
        .with_context(|| format!("deserializing frontmatter in {}", path.display()))?;
    Ok(Parsed {
        meta,
        body: parsed.content,
        path: path.to_path_buf(),
    })
}

fn scan_molecules(root: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for dir in molecule_dirs(root) {
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&dir)
            .with_context(|| format!("reading {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("md") {
                out.push(path);
            }
        }
    }
    out.sort();
    out.reverse();
    Ok(out)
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
    let paths = scan_molecules(&root)?;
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

fn find_by_prefix(root: &Path, prefix: &str) -> Result<PathBuf> {
    let mut hits = Vec::new();
    for dir in molecule_dirs(root) {
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&dir)
            .with_context(|| format!("reading {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if stem.starts_with(prefix) {
                hits.push(path);
            }
        }
    }
    match hits.len() {
        0 => anyhow::bail!("no molecule matches {prefix:?}"),
        1 => Ok(hits.pop().unwrap()),
        n => {
            let names: Vec<_> = hits
                .iter()
                .filter_map(|p| p.file_stem()?.to_str().map(str::to_owned))
                .collect();
            anyhow::bail!("{n} molecules match {prefix:?}: {}", names.join(", "));
        }
    }
}

fn show(id: String) -> Result<()> {
    let root = thoughts_dir();
    let path = find_by_prefix(&root, &id)?;
    let parsed = parse_molecule(&path)?;
    println!("Path:          {}", parsed.path.display());
    println!("ID:            {}", parsed.meta.id);
    println!("Captured:      {}", parsed.meta.captured_at);
    println!("Source:        {}", parsed.meta.source);
    println!("State:         {}", parsed.meta.state);
    if let Some(ct) = &parsed.meta.content_type {
        println!("Content-Type:  {ct}");
    }
    if let Some(origin) = &parsed.meta.origin {
        println!("Origin:        {origin}");
    }
    if let Some(blob) = &parsed.meta.blob {
        println!("Blob:          {blob}");
    }
    if let Some(name) = &parsed.meta.original_name {
        println!("Original-Name: {name}");
    }
    if !parsed.meta.tags.is_empty() {
        println!("Tags:          {}", parsed.meta.tags.join(", "));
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

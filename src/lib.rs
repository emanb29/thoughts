use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use gray_matter::Matter;
use gray_matter::engine::YAML;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Molecule {
    pub id: String,
    pub captured_at: String,
    pub source: String,
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_name: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempts: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_attempt_at: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Parsed {
    pub meta: Molecule,
    pub body: String,
    pub path: PathBuf,
}

pub fn thoughts_dir() -> PathBuf {
    std::env::var_os("THOUGHTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME not set");
            PathBuf::from(home).join("thoughts")
        })
}

pub fn molecule_dirs(root: &Path) -> Vec<PathBuf> {
    vec![root.join("inbox"), root.join("pool").join("molecules")]
}

pub fn blobs_dir(root: &Path) -> PathBuf {
    root.join("pool").join("blobs")
}

pub fn now_rfc3339_seconds() -> Result<String> {
    let now = OffsetDateTime::now_utc()
        .replace_nanosecond(0)
        .context("truncating timestamp to seconds")?;
    now.format(&Rfc3339).context("formatting timestamp")
}

pub fn hash_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn hash_file(src: &Path) -> Result<String> {
    let mut file = std::fs::File::open(src)
        .with_context(|| format!("opening {}", src.display()))?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher).with_context(|| format!("hashing {}", src.display()))?;
    Ok(hex::encode(hasher.finalize()))
}

pub fn store_blob(blobs_dir: &Path, digest: &str, bytes: &[u8]) -> Result<()> {
    std::fs::create_dir_all(blobs_dir)
        .with_context(|| format!("creating {}", blobs_dir.display()))?;
    let dest = blobs_dir.join(digest);
    if !dest.exists() {
        std::fs::write(&dest, bytes).with_context(|| format!("writing {}", dest.display()))?;
    }
    Ok(())
}

pub fn copy_to_blob(blobs_dir: &Path, src: &Path) -> Result<String> {
    let digest = hash_file(src)?;
    std::fs::create_dir_all(blobs_dir)
        .with_context(|| format!("creating {}", blobs_dir.display()))?;
    let dest = blobs_dir.join(&digest);
    if !dest.exists() {
        std::fs::copy(src, &dest)
            .with_context(|| format!("copying {} -> {}", src.display(), dest.display()))?;
    }
    Ok(digest)
}

pub fn parse_molecule(path: &Path) -> Result<Parsed> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let matter = Matter::<YAML>::new();
    let parsed = matter.parse(&raw);
    let fm = parsed
        .data
        .ok_or_else(|| anyhow::anyhow!("no frontmatter in {}", path.display()))?;
    let meta: Molecule = fm
        .deserialize()
        .with_context(|| format!("deserializing frontmatter in {}", path.display()))?;
    Ok(Parsed {
        meta,
        body: parsed.content,
        path: path.to_path_buf(),
    })
}

pub fn write_molecule(path: &Path, meta: &Molecule, body: &str) -> Result<()> {
    let frontmatter = serde_yaml::to_string(meta).context("serializing frontmatter")?;
    let trimmed = body.trim_end();
    let contents = if trimmed.is_empty() {
        format!("---\n{frontmatter}---\n")
    } else {
        format!("---\n{frontmatter}---\n\n{trimmed}\n")
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(path, contents).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

pub fn scan_molecules(root: &Path) -> Result<Vec<PathBuf>> {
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
    Ok(out)
}

pub fn find_by_prefix(root: &Path, prefix: &str) -> Result<PathBuf> {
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

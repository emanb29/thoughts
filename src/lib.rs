pub mod doctor;

use std::io;
use std::path::{Path, PathBuf};

use eyre::{Context, Result};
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
    /// SHA-256 of the primary content blob. For URL captures after
    /// extraction this is the markdown rendering of [`Extraction`]; for file
    /// captures it's the file contents copied at capture time; for plain
    /// text captures it's absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
    /// SHA-256 of the structured JSON [`Extraction`] blob, when the URL
    /// went through an extractor. Absent for file / text captures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob_json: Option<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_attempt_at: Option<String>,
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
    vec![root.join("inbox"), root.join("universe").join("molecules")]
}

pub fn blobs_dir(root: &Path) -> PathBuf {
    root.join("universe").join("blobs")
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
        .ok_or_else(|| eyre::eyre!("no frontmatter in {}", path.display()))?;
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


// ===========================================================================
// Extractor output schema (v1)
// ===========================================================================
//
// The triage daemon dispatches URL molecules to one of several extractors
// (`gh`, `jina`, `yt-dlp`, ...). Each extractor produces an `Extraction`
// value. The struct itself is the spec -- every field documents what it
// means, when it's populated, and which extractors fill it. Downstream
// (Tier 1 Haiku atom extraction) consumes `Extraction` and never needs to
// know which extractor produced it.
//
// The extractor is responsible for two artifacts per molecule, both stored
// as content-addressed blobs:
//
//   1. `extractor_data.json` -- serde_json::to_vec(&extraction)
//   2. `extractor_data.md`   -- extraction.to_markdown()
//
// The molecule frontmatter gains two fields linking to these blobs:
//   blob:      <sha256 of markdown>   (the "primary" blob; same field as today)
//   blob_json: <sha256 of json>       (new; the structured fallback)
//
// Schema versioning is explicit so we can evolve the shape without breaking
// older molecules' on-disk artifacts.

/// Canonical output shape every extractor produces for a fetched URL.
///
/// Any field not documented as "always populated" is best-effort: extractors
/// fill what they know and leave the rest `None` / empty. Tier 1 must handle
/// missing fields gracefully -- a molecule with only `title` and `body` is
/// still useful.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Extraction {
    /// Schema version. Bump when the shape changes incompatibly. Always 1
    /// for now.
    pub schema_version: u32,

    /// The URL the molecule originally pointed at (i.e. `molecule.origin`).
    /// Always populated.
    pub source_url: String,

    /// Which extractor produced this record (`gh`, `jina`, `yt-dlp`, ...).
    /// Always populated.
    pub extractor: String,

    /// Extractor-tool version when known (`gh 2.79.0`, `yt-dlp 2025.10.01`,
    /// Jina returns no version so this is empty for Jina). Captured for
    /// forensics when an extractor's output shape shifts under us.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extractor_version: Option<String>,

    /// Human-facing title. Almost always populated for non-trivial pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,

    /// Author / uploader / issue-opener. All sub-fields are optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<Author>,

    /// When the source content was published. RFC3339, UTC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub published_at: Option<String>,

    /// What kind of thing this is. Drives downstream rendering / Tier 1
    /// prompting choices. See [`ContentType`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_type: Option<ContentType>,

    /// ISO 639-1 language code for `body` / `transcript` when the extractor
    /// reports it. yt-dlp returns this for caption tracks; gh and Jina
    /// generally leave it unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,

    /// Duration in seconds. Populated for `video` and `podcast_episode`
    /// content; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_secs: Option<u64>,

    /// Short summary blurb. Often the social-card description or the
    /// platform-provided synopsis. Distinct from `body`, which is the full
    /// content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// The main content -- issue/PR body, article text, post text, etc.
    /// For video without captions this may be the description repeated;
    /// for audio without notes it may be empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,

    /// Closed-caption / subtitle text when available. Concatenated lines,
    /// not timestamped (Tier 1 doesn't need timing). Populated by yt-dlp
    /// for sources with auto- or human-uploaded captions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,

    /// Tags / labels / categories from the source system. Empty when none.
    #[serde(default)]
    pub labels: Vec<String>,

    /// State from the source system when applicable (`OPEN`, `CLOSED`,
    /// `MERGED` for gh; nothing meaningful for Jina; `live`, `ended` for
    /// some yt-dlp sources). Lowercased by extractors when there's a
    /// natural canonical form, raw-from-source otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,

    /// Engagement metrics where available. See [`Metrics`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,

    /// Comment thread when the extractor can fetch it cheaply (inline with
    /// the main fetch). Always captured when available; absent (empty Vec)
    /// when the source has no comments or the extractor would need extra
    /// calls.
    #[serde(default)]
    pub comments: Vec<Comment>,

    /// SHA-256 digest of the thumbnail / preview image blob, if one was
    /// fetched and stored. Pairs with an [`Attachment`] entry in
    /// `attached` that has `is_thumbnail: true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thumbnail: Option<String>,

    /// Media files (images, audio, video) fetched and stored in the blob
    /// store alongside the extraction itself. Subject to the 2MB-per-file
    /// cap; oversized media is referenced via URL inside `raw` instead.
    #[serde(default)]
    pub attached: Vec<Attachment>,

    /// Full extractor-specific dump (yt-dlp `--dump-single-json` output,
    /// gh `--json` output, etc.). Preserved for forensics and for cases
    /// where Tier 1 wants a field the schema doesn't lift to the top
    /// level. Opaque to the rest of the system.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

/// Author / uploader / issue-opener identity. All fields optional because
/// different sources expose different subsets (gh has handle + url but no
/// display name; some Jina extractions have only a name; etc.).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Author {
    /// Display name ("Linus Torvalds").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Handle / username / login (`torvalds` on github, `@user` on x).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle: Option<String>,
    /// Profile URL when the source exposes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// Source-system content kind. The set is intentionally small and stable;
/// the catch-all `Other` carries a free-form label for things we haven't
/// formalized yet (extractors should still try to use a known variant when
/// one fits).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentType {
    /// GitHub issue (or anything semantically like one).
    Issue,
    /// GitHub pull request.
    Pr,
    /// Web article / blog post / docs page.
    Article,
    /// Video on a streaming platform (YouTube, Vimeo, TikTok, etc.).
    Video,
    /// Social media post (X tweet, Reddit submission, etc.).
    Post,
    /// Podcast episode page or feed item.
    PodcastEpisode,
    /// Music track (SoundCloud, Spotify, etc.).
    MusicTrack,
    /// Anything else; extractor supplies a free-form label.
    Other(String),
}

/// Engagement metrics scraped opportunistically. Every field is optional;
/// an empty `Metrics` (`{}`) is meaningful only as "extractor tried but
/// returned nothing", which is why the field is itself `Option<Metrics>`
/// at the top level rather than always-present.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Metrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub views: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub likes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comments_count: Option<u64>,
    /// Source-specific extras (retweets, shares, dislikes-where-visible,
    /// reactions-by-emoji, etc.). Free-form to avoid bloating the typed
    /// surface.
    #[serde(default)]
    pub other: std::collections::BTreeMap<String, u64>,
}

/// A single comment / reply / reaction-with-text from the source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comment {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<Author>,
    pub body: String,
    /// RFC3339 UTC when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posted_at: Option<String>,
    /// Deep link to the comment when the source exposes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// A media file stored in the blob store, attached to an extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attachment {
    pub kind: AttachmentKind,
    /// SHA-256 hex of the blob in `$THOUGHTS_DIR/universe/blobs/`.
    pub blob: String,
    /// Size in bytes. Always present so consumers can decide whether to
    /// pull the blob into memory.
    pub bytes: u64,
    /// MIME type from the source's `Content-Type` or from extractor
    /// metadata (`image/jpeg`, `audio/mpeg`, `video/mp4`).
    pub mime: String,
    /// True iff this attachment is the molecule's representative
    /// thumbnail. At most one attachment per extraction should be the
    /// thumbnail; the same `blob` also appears in
    /// [`Extraction::thumbnail`].
    #[serde(default)]
    pub is_thumbnail: bool,
}

/// Media kind. Drives display + atom extraction decisions downstream.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    Image,
    Audio,
    Video,
}

impl Extraction {
    /// The schema version this build emits. All freshly-produced
    /// `Extraction` values should carry this in `schema_version`.
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;

    /// Maximum media size (bytes) that an extractor should download into
    /// the blob store. Anything larger should be referenced by URL inside
    /// `raw` instead.
    pub const MAX_MEDIA_BYTES: u64 = 2 * 1024 * 1024;

    /// Render this extraction as markdown using the canonical convention.
    /// The output of this method IS the markdown spec -- downstream tools
    /// should consume this verbatim rather than build their own renderer.
    ///
    /// Convention (sections appear only when the corresponding field is
    /// populated; sections are separated by a blank line):
    ///
    /// ```text
    /// # <title>                       (if title)
    ///
    /// **Author:** <name> (@handle)    (if author has name or handle)
    /// **Published:** <published_at>   (if published_at)
    /// **Source:** <source_url>        (always)
    /// **Type:** <content_type>        (if content_type)
    /// **State:** <state>              (if state)
    /// **Duration:** <mm:ss>           (if duration_secs)
    /// **Language:** <code>            (if language)
    /// **Labels:** a, b, c             (if labels non-empty)
    /// **Metrics:** views 1k, likes 23 (if metrics)
    ///
    /// ## Description                  (if description)
    /// <description>
    ///
    /// ## Body                         (if body)
    /// <body>
    ///
    /// ## Transcript                   (if transcript)
    /// <transcript>
    ///
    /// ## Comments                     (if comments non-empty)
    /// ### <author or "anon"> -- <posted_at>
    /// <body>
    /// ...
    /// ```
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        if let Some(title) = &self.title {
            out.push_str(&format!("# {title}\n\n"));
        }
        // Metadata block: each field on its own line, no blank line between
        // them. `**Source:**` is always present, so the block always exists
        // and we always close it with a blank line.
        if let Some(a) = &self.author
            && (a.name.is_some() || a.handle.is_some())
        {
            let s = match (&a.name, &a.handle) {
                (Some(n), Some(h)) => format!("{n} (@{h})"),
                (Some(n), None) => n.clone(),
                (None, Some(h)) => format!("@{h}"),
                _ => unreachable!(),
            };
            out.push_str(&format!("**Author:** {s}\n"));
        }
        if let Some(p) = &self.published_at {
            out.push_str(&format!("**Published:** {p}\n"));
        }
        out.push_str(&format!("**Source:** {}\n", self.source_url));
        if let Some(ct) = &self.content_type {
            out.push_str(&format!("**Type:** {}\n", content_type_label(ct)));
        }
        if let Some(state) = &self.state {
            out.push_str(&format!("**State:** {state}\n"));
        }
        if let Some(dur) = self.duration_secs {
            out.push_str(&format!("**Duration:** {}\n", fmt_duration(dur)));
        }
        if let Some(lang) = &self.language {
            out.push_str(&format!("**Language:** {lang}\n"));
        }
        if !self.labels.is_empty() {
            out.push_str(&format!("**Labels:** {}\n", self.labels.join(", ")));
        }
        if let Some(t) = &self.thumbnail {
            out.push_str(&format!("**Thumbnail:** {t}\n"));
        }
        if let Some(m) = &self.metrics
            && let Some(s) = fmt_metrics(m)
        {
            out.push_str(&format!("**Metrics:** {s}\n"));
        }
        out.push('\n');
        if let Some(desc) = &self.description {
            out.push_str("## Description\n\n");
            out.push_str(desc.trim());
            out.push_str("\n\n");
        }
        if let Some(body) = &self.body {
            out.push_str("## Body\n\n");
            out.push_str(body.trim());
            out.push_str("\n\n");
        }
        if let Some(t) = &self.transcript {
            out.push_str("## Transcript\n\n");
            out.push_str(t.trim());
            out.push_str("\n\n");
        }
        if !self.comments.is_empty() {
            out.push_str("## Comments\n\n");
            for c in &self.comments {
                let who = c
                    .author
                    .as_ref()
                    .and_then(|a| a.handle.clone().or_else(|| a.name.clone()))
                    .unwrap_or_else(|| "anon".into());
                let when = c.posted_at.as_deref().unwrap_or("");
                let sep = if when.is_empty() { "" } else { " -- " };
                out.push_str(&format!("### {who}{sep}{when}\n\n"));
                out.push_str(c.body.trim());
                out.push_str("\n\n");
            }
        }
        out.trim_end().to_string() + "\n"
    }
}

fn content_type_label(ct: &ContentType) -> String {
    match ct {
        ContentType::Issue => "issue".into(),
        ContentType::Pr => "pr".into(),
        ContentType::Article => "article".into(),
        ContentType::Video => "video".into(),
        ContentType::Post => "post".into(),
        ContentType::PodcastEpisode => "podcast_episode".into(),
        ContentType::MusicTrack => "music_track".into(),
        ContentType::Other(s) => s.clone(),
    }
}

fn fmt_duration(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

fn fmt_metrics(m: &Metrics) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(v) = m.views {
        parts.push(format!("views {}", short_count(v)));
    }
    if let Some(v) = m.likes {
        parts.push(format!("likes {}", short_count(v)));
    }
    if let Some(v) = m.comments_count {
        parts.push(format!("comments {}", short_count(v)));
    }
    for (k, v) in &m.other {
        parts.push(format!("{k} {}", short_count(*v)));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

fn short_count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}b", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.1}m", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

/// Serialize an extraction twice and store both blobs in the content-
/// addressed store. Returns `(markdown_blob_sha, json_blob_sha)`.
///
/// The markdown blob is the primary `Molecule.blob`; the JSON blob is
/// stored alongside as `Molecule.blob_json` and is the structured
/// fallback Tier 1 can fall back on when it wants typed access to a
/// field the markdown convention doesn't expose.
pub fn store_extraction(blobs_dir: &Path, extraction: &Extraction) -> Result<(String, String)> {
    let json = serde_json::to_vec_pretty(extraction).context("serializing extraction json")?;
    let json_digest = hash_bytes(&json);
    store_blob(blobs_dir, &json_digest, &json)?;

    let md = extraction.to_markdown().into_bytes();
    let md_digest = hash_bytes(&md);
    store_blob(blobs_dir, &md_digest, &md)?;

    Ok((md_digest, json_digest))
}

#[cfg(test)]
mod schema_tests {
    use super::*;

    #[test]
    fn markdown_skips_empty_sections() {
        let e = Extraction {
            schema_version: 1,
            source_url: "https://example.com/x".into(),
            extractor: "jina".into(),
            extractor_version: None,
            title: Some("hello".into()),
            author: None,
            published_at: None,
            content_type: None,
            language: None,
            duration_secs: None,
            description: None,
            body: Some("body text".into()),
            transcript: None,
            labels: vec![],
            state: None,
            metrics: None,
            comments: vec![],
            thumbnail: None,
            attached: vec![],
            raw: None,
        };
        let md = e.to_markdown();
        assert!(md.contains("# hello"), "title rendered");
        assert!(md.contains("**Source:** https://example.com/x"));
        assert!(md.contains("## Body"));
        assert!(md.contains("body text"));
        assert!(!md.contains("## Description"), "no description section when absent");
        assert!(!md.contains("## Transcript"), "no transcript section when absent");
        assert!(!md.contains("## Comments"), "no comments section when empty");
    }

    #[test]
    fn duration_format_with_and_without_hours() {
        assert_eq!(fmt_duration(45), "0:45");
        assert_eq!(fmt_duration(125), "2:05");
        assert_eq!(fmt_duration(3725), "1:02:05");
    }

    #[test]
    fn short_count_buckets() {
        assert_eq!(short_count(0), "0");
        assert_eq!(short_count(999), "999");
        assert_eq!(short_count(1_500), "1.5k");
        assert_eq!(short_count(2_300_000), "2.3m");
        assert_eq!(short_count(4_500_000_000), "4.5b");
    }

    #[test]
    fn full_extraction_round_trip_through_serde() {
        let e = Extraction {
            schema_version: Extraction::CURRENT_SCHEMA_VERSION,
            source_url: "https://github.com/tokio-rs/tokio/issues/1".into(),
            extractor: "gh".into(),
            extractor_version: Some("gh 2.79.0".into()),
            title: Some("Fix spelling mistake".into()),
            author: Some(Author {
                name: None,
                handle: Some("Ported".into()),
                url: None,
            }),
            published_at: None,
            content_type: Some(ContentType::Pr),
            language: None,
            duration_secs: None,
            description: None,
            body: Some("Removed an extra 'a'.".into()),
            transcript: None,
            labels: vec![],
            state: Some("merged".into()),
            metrics: Some(Metrics {
                views: None,
                likes: None,
                comments_count: Some(1),
                other: Default::default(),
            }),
            comments: vec![],
            thumbnail: None,
            attached: vec![],
            raw: None,
        };
        let json = serde_json::to_string(&e).expect("serialize");
        let back: Extraction = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.source_url, e.source_url);
        assert_eq!(back.extractor, "gh");
        assert!(matches!(back.content_type, Some(ContentType::Pr)));
        assert_eq!(back.state.as_deref(), Some("merged"));
    }
}

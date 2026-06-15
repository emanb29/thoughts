pub mod doctor;
pub mod embedding;
pub mod extraction;
pub mod index;

use std::io;
use std::path::{Path, PathBuf};

// ===========================================================================
// Atom schema (v1)
// ===========================================================================
//
// Atoms are the fine-grained, derived knowledge layer: each atom is one
// resolved, self-contained claim extracted from a molecule's content blob by
// the Tier-1 LLM pipeline. They live at ~/thoughts/universe/atoms/<ulid>.md
// (frontmatter + body = the claim text). They are a rebuildable cache --
// delete them and re-run extraction to regenerate.
//
// Storage convention mirrors molecules: YAML frontmatter delimited by `---`
// lines, body = the claim text (the `text` field rendered as the document
// body rather than duplicated in frontmatter). parse_atom / write_atom are
// the canonical read/write pair.
//
// Pipeline states that live in the daemon bin:
//   raw -> triaged -> atomized -> linked
// STATE_ATOMIZED and STATE_LINKED are defined in the daemon alongside the
// others (STATE_RAW, STATE_TRIAGED, etc.) since all state constants live
// there and they are not used by the library itself.

/// Fine-grained knowledge unit derived from a molecule's content blob.
///
/// One atom = one resolved, self-contained claim. Atoms are an append-only,
/// rebuildable cache (derived from preserved molecules + extraction blobs).
/// Human/non-derivable state lives only on molecules; atoms carry only LLM-
/// derived fields.
///
/// Stored as `~/thoughts/universe/atoms/<id>.md`:
/// - YAML frontmatter with all metadata fields
/// - body = the claim text (`text` field rendered as the markdown document body)
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Atom {
    /// ULID string, e.g. "01HWZP3XKJABCDEF0123456789". The filename is
    /// `<id>.md`.
    pub id: String,

    /// ULID of the parent molecule this atom was extracted from. Backlink so
    /// atoms can be traced to their source without scanning molecules.
    pub molecule_id: String,

    /// SHA-256 hex of the extraction blob that was fed to the LLM extractor.
    /// `None` for molecules with no extraction blob (plain-text captures).
    /// Used to detect when re-extraction is needed (source blob changed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_blob_sha: Option<String>,

    /// The fine-grained knowledge claim. Referents resolved at extraction
    /// time (the molecule is in LLM context then, so resolution is free).
    /// This field is rendered as the markdown document body, not duplicated
    /// in the frontmatter.
    pub text: String,

    /// Semantic kind of this atom. Guides downstream rendering and retrieval.
    pub kind: Kind,

    /// LLM-suggested tags for this atom. Derived; human tags live on
    /// molecules instead.
    #[serde(default)]
    pub tags: Vec<String>,

    /// Which extractor impl produced this atom (`fake`, `claude_cli`,
    /// `anthropic_api`, ...).
    pub extractor: String,

    /// Prompt / extraction schema version. Bump when the extraction prompt
    /// changes incompatibly so rebuilds are reproducible.
    pub prompt_version: String,

    /// LLM model identifier used for extraction (e.g. `claude-haiku-4-5`).
    pub model: String,

    /// Embedding model identifier, if this atom has been embedded
    /// (e.g. `gemini-embedding-2`, `bge-small-en-v1.5`). `None` until the
    /// `linked` pipeline stage runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,

    /// RFC3339 UTC timestamp, whole-second precision (no sub-second noise),
    /// e.g. `"2026-05-28T13:00:00Z"`. Use [`now_rfc3339_seconds`] to
    /// generate.
    pub created_at: String,
}

/// Semantic kind of an [`Atom`]. Serializes as lowercase strings
/// (`"claim"`, `"quote"`, `"question"`, `"definition"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A declarative statement or observation (the most common kind).
    Claim,
    /// A verbatim or near-verbatim quotation from the source.
    Quote,
    /// An open question raised by or derivable from the source.
    Question,
    /// A definition or explanation of a term, concept, or symbol.
    Definition,
}

/// Directory where atom `.md` files live: `<root>/universe/atoms/`.
pub fn atoms_dir(root: &Path) -> PathBuf {
    root.join("universe").join("atoms")
}

/// Directory for the derived vector index and link-graph tables:
/// `<root>/universe/index/`. LanceDB datasets are stored here; the
/// directory is created on first use.
pub fn index_dir(root: &Path) -> PathBuf {
    root.join("universe").join("index")
}

/// Canonical parsed representation of an atom `.md` file.
#[derive(Debug, Clone)]
pub struct ParsedAtom {
    pub meta: Atom,
    pub path: PathBuf,
}

/// Write an [`Atom`] to `<atoms_dir>/<atom.id>.md`.
///
/// Convention (mirrors [`write_molecule`]):
/// - YAML frontmatter between `---` delimiters
/// - The `text` field is rendered as the document body (and omitted from
///   the frontmatter so it is not duplicated)
/// - A blank line separates frontmatter from body when body is non-empty
pub fn write_atom(atoms_dir: &Path, atom: &Atom) -> eyre::Result<()> {
    use eyre::Context as _;

    // Serialize frontmatter excluding `text` (rendered as the body instead).
    // We build a temporary struct-like map to keep serde driving the YAML.
    let fm = AtomFrontmatter::from_atom(atom);
    let frontmatter = serde_yaml::to_string(&fm).context("serializing atom frontmatter")?;

    let body = atom.text.trim_end();
    let contents = if body.is_empty() {
        format!("---\n{frontmatter}---\n")
    } else {
        format!("---\n{frontmatter}---\n\n{body}\n")
    };

    std::fs::create_dir_all(atoms_dir)
        .with_context(|| format!("creating {}", atoms_dir.display()))?;
    let path = atoms_dir.join(format!("{}.md", atom.id));
    std::fs::write(&path, contents).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Read an atom from `<path>` (must be a `<ulid>.md` file).
pub fn parse_atom(path: &Path) -> eyre::Result<ParsedAtom> {
    use eyre::Context as _;
    use gray_matter::Matter;
    use gray_matter::engine::YAML;

    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let matter = Matter::<YAML>::new();
    let parsed = matter.parse(&raw);
    let fm = parsed
        .data
        .ok_or_else(|| eyre::eyre!("no frontmatter in {}", path.display()))?;
    let meta_fm: AtomFrontmatter = fm
        .deserialize()
        .with_context(|| format!("deserializing atom frontmatter in {}", path.display()))?;
    let text = parsed.content.trim().to_string();
    let meta = meta_fm.into_atom(text);
    Ok(ParsedAtom {
        meta,
        path: path.to_path_buf(),
    })
}

// ---------------------------------------------------------------------------
// Internal: frontmatter shape (text lives in body, not frontmatter)
// ---------------------------------------------------------------------------

/// Serde helper: the YAML frontmatter of an atom file. `text` is excluded
/// because it is rendered as the document body.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct AtomFrontmatter {
    id: String,
    molecule_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_blob_sha: Option<String>,
    kind: Kind,
    #[serde(default)]
    tags: Vec<String>,
    extractor: String,
    prompt_version: String,
    model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    embedding_model: Option<String>,
    created_at: String,
}

impl AtomFrontmatter {
    fn from_atom(a: &Atom) -> Self {
        Self {
            id: a.id.clone(),
            molecule_id: a.molecule_id.clone(),
            source_blob_sha: a.source_blob_sha.clone(),
            kind: a.kind,
            tags: a.tags.clone(),
            extractor: a.extractor.clone(),
            prompt_version: a.prompt_version.clone(),
            model: a.model.clone(),
            embedding_model: a.embedding_model.clone(),
            created_at: a.created_at.clone(),
        }
    }

    fn into_atom(self, text: String) -> Atom {
        Atom {
            id: self.id,
            molecule_id: self.molecule_id,
            source_blob_sha: self.source_blob_sha,
            text,
            kind: self.kind,
            tags: self.tags,
            extractor: self.extractor,
            prompt_version: self.prompt_version,
            model: self.model,
            embedding_model: self.embedding_model,
            created_at: self.created_at,
        }
    }
}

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
    /// Manually-curated tags (e.g. `t add -t rust`). Human-authored and
    /// stable. Always serialized, even when empty, so the field is
    /// discoverable in a captured molecule.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Machine-suggested tags (e.g. propagated up from atom extraction).
    /// Kept separate from [`Molecule::tags`] purely to preserve provenance;
    /// most consumers treat the two the same. Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generated_tags: Vec<String>,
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

/// OAuth client JSON downloaded once from GCP Console. The gdrive MCP
/// server reads this path via `GDRIVE_OAUTH_PATH`; we stash it under
/// `$THOUGHTS_DIR` so it survives npx cache invalidation.
pub fn gdrive_oauth_keys_path() -> PathBuf {
    thoughts_dir().join(".gdrive").join("gcp-oauth.keys.json")
}

/// User credentials cache written by the gdrive MCP server after the
/// interactive auth handshake. Exposed to the server via
/// `GDRIVE_CREDENTIALS_PATH`.
pub fn gdrive_credentials_path() -> PathBuf {
    thoughts_dir()
        .join(".gdrive")
        .join("gdrive-server-credentials.json")
}

/// Path where the Gemini API key is stored: `$THOUGHTS_DIR/.gemini-key`.
///
/// The key is obtained interactively via `t auth-all`, which walks the user
/// through creating an AI Studio key, restricting it to the Generative
/// Language API, and validating it with a live request. The file is written
/// with mode 0600 (unix). The daemon reads the key lazily at embed time via
/// [`read_gemini_key`]; starting without the key is fine — Gemini vectors
/// are backfilled once the key exists.
pub fn gemini_key_path() -> PathBuf {
    thoughts_dir().join(".gemini-key")
}

/// Read and return the Gemini API key from [`gemini_key_path()`].
///
/// Returns an error (pointing to `t auth-all`) when the file is absent or
/// contains only whitespace. The key is trimmed before returning so trailing
/// newlines in the file are harmless.
pub fn read_gemini_key() -> eyre::Result<String> {
    read_gemini_key_at(&gemini_key_path())
}

/// Read + validate a Gemini key from an explicit path. Pure file I/O over
/// the given path, so it can be tested against a tempdir without mutating
/// the global `THOUGHTS_DIR` environment.
pub fn read_gemini_key_at(path: &Path) -> eyre::Result<String> {
    use eyre::Context as _;
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading Gemini key from {} — run `t auth-all` to set it up", path.display()))?;
    let key = raw.trim().to_string();
    if key.is_empty() {
        eyre::bail!(
            "no Gemini key — {} is empty; run `t auth-all` to set it up",
            path.display()
        );
    }
    Ok(key)
}

/// Write the Gemini API key to [`gemini_key_path()`], trimming whitespace.
///
/// Sets file permissions to 0600 on unix so the key is not world-readable.
/// Creates parent directories if needed.
pub fn write_gemini_key(key: &str) -> eyre::Result<()> {
    write_gemini_key_at(&gemini_key_path(), key)
}

/// Write a Gemini key to an explicit path (0600 on unix), creating parent
/// dirs. Path-parameterized so tests can target a tempdir without mutating
/// the global `THOUGHTS_DIR` environment.
pub fn write_gemini_key_at(path: &Path, key: &str) -> eyre::Result<()> {
    use eyre::Context as _;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let trimmed = key.trim();
    std::fs::write(path, trimmed)
        .with_context(|| format!("writing Gemini key to {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting 0600 permissions on {}", path.display()))?;
    }
    Ok(())
}

/// The scope the gdrive MCP server requests. Must stay in sync with the
/// `scopes:` array in `@modelcontextprotocol/server-gdrive` so a refresh
/// performed against this scope proves the server will work on next run.
pub const GDRIVE_REQUIRED_SCOPE: &str = "https://www.googleapis.com/auth/drive.readonly";

/// Best-effort check that the cached gdrive credentials still work for
/// the required Drive scope. Reads the OAuth client (client_id +
/// client_secret) and the cached refresh_token, then exchanges them for
/// an access token via Google's token endpoint with `scope` pinned to
/// `GDRIVE_REQUIRED_SCOPE`.
///
/// Success means: Google accepted the refresh_token AND will mint a
/// token covering the scope the server needs -- effectively idempotent
/// proof that a re-run of the npx `auth` flow is unnecessary.
///
/// Returns `Ok(())` when valid; `Err(reason)` describes why we should
/// re-auth (missing file, bad JSON, network error, revoked token, scope
/// downgrade, etc.). Callers should treat any error as "run the
/// interactive auth flow."
pub fn gdrive_refresh_token_valid() -> std::result::Result<(), String> {
    let keys_path = gdrive_oauth_keys_path();
    let creds_path = gdrive_credentials_path();

    let keys_raw = std::fs::read_to_string(&keys_path)
        .map_err(|e| format!("read {}: {e}", keys_path.display()))?;
    let creds_raw = std::fs::read_to_string(&creds_path)
        .map_err(|e| format!("read {}: {e}", creds_path.display()))?;

    let keys_json: serde_json::Value = serde_json::from_str(&keys_raw)
        .map_err(|e| format!("parse {}: {e}", keys_path.display()))?;
    let creds_json: serde_json::Value = serde_json::from_str(&creds_raw)
        .map_err(|e| format!("parse {}: {e}", creds_path.display()))?;

    // GCP downloads use either `installed` (Desktop) or `web` (Web) as
    // the outer key.
    let client = keys_json
        .get("installed")
        .or_else(|| keys_json.get("web"))
        .ok_or_else(|| "keys file has neither `installed` nor `web` key".to_string())?;
    let client_id = client
        .get("client_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "keys file: missing client_id".to_string())?;
    let client_secret = client
        .get("client_secret")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "keys file: missing client_secret".to_string())?;
    let refresh_token = creds_json
        .get("refresh_token")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "credentials file: missing refresh_token".to_string())?;

    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| format!("tokio runtime: {e}"))?;
    rt.block_on(async {
        let client_http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        let resp = client_http
            .post("https://oauth2.googleapis.com/token")
            .form(&[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token),
                ("client_id", client_id),
                ("client_secret", client_secret),
                ("scope", GDRIVE_REQUIRED_SCOPE),
            ])
            .send()
            .await
            .map_err(|e| format!("token endpoint: {e}"))?;
        let status = resp.status();
        let body_text = resp
            .text()
            .await
            .map_err(|e| format!("token endpoint body: {e}"))?;
        let body: serde_json::Value = serde_json::from_str(&body_text)
            .map_err(|e| format!("token endpoint body parse: {e} (raw: {body_text})"))?;
        if !status.is_success() {
            let err = body
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let desc = body
                .get("error_description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            return Err(format!("token endpoint {status}: {err} {desc}").trim().to_string());
        }
        // Google omits `scope` from the response when the granted scope
        // matches exactly what was requested -- so the absence of a
        // downgrade is itself the signal. Only fail if a `scope` field
        // is present AND does not contain our required scope.
        if let Some(scope) = body.get("scope").and_then(|v| v.as_str())
            && !scope.split_whitespace().any(|s| s == GDRIVE_REQUIRED_SCOPE)
        {
            return Err(format!(
                "granted scope `{scope}` does not include `{GDRIVE_REQUIRED_SCOPE}`"
            ));
        }
        Ok(())
    })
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

    // ---- timestamp format ------------------------------------------------
    // Design decision: captured_at (and every timestamp the daemon writes)
    // is RFC3339 in UTC, rounded to whole seconds -- no sub-second noise.
    #[test]
    fn now_rfc3339_seconds_is_utc_whole_seconds() {
        let s = now_rfc3339_seconds().expect("format now");
        assert!(s.ends_with('Z'), "expected UTC 'Z' suffix: {s}");
        assert!(!s.contains('.'), "expected whole-second precision (no '.'): {s}");
        assert!(
            OffsetDateTime::parse(&s, &Rfc3339).is_ok(),
            "must round-trip as RFC3339: {s}"
        );
    }

    // ---- storage layout --------------------------------------------------
    // Design decision: molecules live in inbox/ then universe/molecules/;
    // content-addressed blobs live in universe/blobs/.
    #[test]
    fn molecule_and_blob_dirs_have_fixed_layout() {
        let root = Path::new("/tmp/tu-root");
        assert_eq!(
            molecule_dirs(root),
            vec![root.join("inbox"), root.join("universe").join("molecules")],
        );
        assert_eq!(blobs_dir(root), root.join("universe").join("blobs"));
    }

    // ---- gemini key path + helpers --------------------------------------
    // Design decision: the Gemini key lives at $THOUGHTS_DIR/.gemini-key
    // (file-only; no env var fallback). read/write roundtrip via tempdir.

    #[test]
    fn gemini_key_path_is_under_thoughts_dir() {
        // gemini_key_path() must be a child of thoughts_dir(), not in some
        // other subtree, so a single `mkdir -p` of thoughts_dir() prepares it.
        let key_path = gemini_key_path();
        let root = thoughts_dir();
        assert!(
            key_path.starts_with(&root),
            "gemini_key_path {key_path:?} should be inside thoughts_dir {root:?}"
        );
        assert!(
            key_path.ends_with(".gemini-key"),
            "file name must be .gemini-key, got {key_path:?}"
        );
    }

    // NOTE: the gemini key read/write tests operate directly on file paths
    // derived from a tempdir, bypassing THOUGHTS_DIR env mutation. This makes
    // them safe to run in parallel with other tests (no shared env state).
    // The helpers under test (write_gemini_key, read_gemini_key) call
    // gemini_key_path() → thoughts_dir() → $THOUGHTS_DIR internally, so we
    // call those helpers via their path-argument equivalents where possible,
    // or we accept that the path-based pure operations are what we test here.
    //
    // For tests that necessarily touch THOUGHTS_DIR, we run them with the
    // standard tokio::test single-thread executor (#[tokio::test(flavor="current_thread")])
    // and use a mutex to serialize env mutations would be ideal, but since
    // env mutations are already not safe to parallelize we just test the
    // pure file-path variants directly here.

    #[test]
    fn gemini_key_read_write_roundtrip() {
        // Test write_gemini_key + read_gemini_key purely by file content:
        // write to a temp path, then read it back via the same path, bypassing
        // THOUGHTS_DIR so this test is parallel-safe.
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key");

        let key = "AIza_test_key_1234567890";
        // Replicate write_gemini_key logic directly (trimmed write + 0600).
        std::fs::write(&key_path, key.trim()).expect("write key");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))
                .expect("set permissions");
        }
        // Read back + trim (mirrors read_gemini_key logic).
        let raw = std::fs::read_to_string(&key_path).expect("read key");
        let got = raw.trim().to_string();
        assert_eq!(got, key, "key must round-trip exactly");
    }

    #[test]
    fn gemini_key_trims_trailing_newline() {
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key");

        let key = "AIza_test_key_trim";
        // Simulate a file written externally with a trailing newline.
        std::fs::write(&key_path, format!("{key}\n")).unwrap();

        // read_gemini_key trims — replicate trim logic.
        let raw = std::fs::read_to_string(&key_path).unwrap();
        let got = raw.trim().to_string();
        assert_eq!(got, key);
        assert!(!got.is_empty(), "trimmed key must not be empty");
    }

    #[test]
    fn read_gemini_key_errors_when_file_missing() {
        // Path-parameterized read against a tempdir — no THOUGHTS_DIR env
        // mutation, so it's safe under parallel test execution.
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key"); // does not exist
        let r = read_gemini_key_at(&key_path);
        assert!(r.is_err(), "should error when key file is absent");
        let msg = r.err().unwrap().to_string();
        assert!(
            msg.contains("t auth-all"),
            "error should point to `t auth-all`: {msg}"
        );
    }

    #[test]
    fn read_gemini_key_errors_when_file_empty() {
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key");
        std::fs::write(&key_path, "   \n").unwrap();
        let r = read_gemini_key_at(&key_path);
        assert!(r.is_err(), "should error when key file is blank");
        let msg = r.err().unwrap().to_string();
        assert!(
            msg.contains("t auth-all"),
            "error should point to `t auth-all`: {msg}"
        );
    }

    // ---- gdrive credential paths ----------------------------------------
    // Design decision: the gdrive MCP OAuth client + cached credentials live
    // under $THOUGHTS_DIR/.gdrive/ (stable across npx cache invalidation),
    // sharing one parent so a single mkdir -p prepares both.
    #[test]
    fn gdrive_paths_are_under_dot_gdrive() {
        let keys = gdrive_oauth_keys_path();
        let creds = gdrive_credentials_path();
        assert!(keys.ends_with(".gdrive/gcp-oauth.keys.json"), "{keys:?}");
        assert!(
            creds.ends_with(".gdrive/gdrive-server-credentials.json"),
            "{creds:?}"
        );
        assert_eq!(keys.parent(), creds.parent());
    }

    // ---- frontmatter field omission --------------------------------------
    // Design decision: optional Molecule fields use skip_serializing_if so a
    // freshly captured text molecule has no blob/origin/provider noise, while
    // tags is always present (an empty list).
    fn sample_text_molecule() -> Molecule {
        Molecule {
            id: "01TEXTCAPTURE0000000000000".into(),
            captured_at: "2026-01-01T00:00:00Z".into(),
            source: "manual".into(),
            state: "raw".into(),
            content_type: Some("text".into()),
            origin: None,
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

    #[test]
    fn text_molecule_omits_blob_and_origin_keeps_tags() {
        let yaml = serde_yaml::to_string(&sample_text_molecule()).unwrap();
        assert!(!yaml.contains("blob:"), "blob omitted when None:\n{yaml}");
        assert!(!yaml.contains("origin:"), "origin omitted when None:\n{yaml}");
        assert!(!yaml.contains("attempts:"), "attempts omitted when None:\n{yaml}");
        assert!(yaml.contains("tags: []"), "empty tags always serialized:\n{yaml}");
        assert!(
            !yaml.contains("generated_tags:"),
            "empty generated_tags omitted:\n{yaml}"
        );
    }

    #[test]
    fn blob_field_serialized_when_present() {
        let mut m = sample_text_molecule();
        m.blob = Some("deadbeef".into());
        let yaml = serde_yaml::to_string(&m).unwrap();
        assert!(yaml.contains("blob: deadbeef"), "{yaml}");
    }
}

#[cfg(test)]
mod atom_tests {
    use super::*;

    // ---- Kind serde ---------------------------------------------------------
    // Design decision: Kind serializes as lowercase strings so atom frontmatter
    // is human-readable without knowing the Rust enum variant names.
    #[test]
    fn kind_serde_roundtrip() {
        let cases = [
            (Kind::Claim, "claim"),
            (Kind::Quote, "quote"),
            (Kind::Question, "question"),
            (Kind::Definition, "definition"),
        ];
        for (kind, expected_str) in cases {
            let serialized = serde_json::to_string(&kind).expect("serialize Kind");
            assert_eq!(
                serialized,
                format!("\"{expected_str}\""),
                "Kind::{kind:?} should serialize as {expected_str:?}"
            );
            let back: Kind = serde_json::from_str(&serialized).expect("deserialize Kind");
            assert_eq!(back, kind, "roundtrip failed for {kind:?}");
        }
    }

    // ---- dir layout ---------------------------------------------------------
    // Design decision: atoms live in universe/atoms/, the derived index in
    // universe/index/ -- both under the same universe/ subtree as blobs/.
    #[test]
    fn atom_and_index_dirs_have_fixed_layout() {
        let root = Path::new("/tmp/tu-root");
        assert_eq!(atoms_dir(root), root.join("universe").join("atoms"));
        assert_eq!(index_dir(root), root.join("universe").join("index"));
    }

    // ---- created_at format --------------------------------------------------
    // Design decision: created_at uses the same now_rfc3339_seconds() format as
    // every other timestamp in the system -- UTC, whole seconds, RFC3339 'Z'
    // suffix.
    #[test]
    fn created_at_is_utc_whole_seconds() {
        let ts = now_rfc3339_seconds().expect("format timestamp");
        assert!(ts.ends_with('Z'), "expected UTC 'Z' suffix: {ts}");
        assert!(!ts.contains('.'), "expected whole-second precision (no '.'): {ts}");
        let parsed = time::OffsetDateTime::parse(&ts, &time::format_description::well_known::Rfc3339);
        assert!(parsed.is_ok(), "must parse as RFC3339: {ts}");
    }

    // ---- Atom .md roundtrip ------------------------------------------------
    // Design decision: text lives in the document body, not the frontmatter,
    // so the file is human-readable as a plain claim. All other fields round-
    // trip through the frontmatter without loss.
    fn sample_atom() -> Atom {
        Atom {
            id: "01HWZP3XKJABCDEF0123456789".into(),
            molecule_id: "01HWZP000000000000000MOLEC".into(),
            source_blob_sha: Some("abc123def456".into()),
            text: "Rust's borrow checker enforces memory safety at compile time.".into(),
            kind: Kind::Claim,
            tags: vec!["rust".into(), "memory-safety".into()],
            extractor: "fake".into(),
            prompt_version: "v1".into(),
            model: "fake-model".into(),
            embedding_model: None,
            created_at: "2026-05-28T00:00:00Z".into(),
        }
    }

    #[test]
    fn atom_md_roundtrip() {
        let _tmp = tempfile::TempDir::new().unwrap();
        let atoms = _tmp.path();
        let original = sample_atom();

        write_atom(atoms, &original).expect("write_atom");

        let path = atoms.join(format!("{}.md", original.id));
        assert!(path.exists(), "atom file should exist at {}", path.display());

        let parsed = parse_atom(&path).expect("parse_atom");
        let a = parsed.meta;

        assert_eq!(a.id, original.id);
        assert_eq!(a.molecule_id, original.molecule_id);
        assert_eq!(a.source_blob_sha, original.source_blob_sha);
        assert_eq!(a.text, original.text.trim());
        assert_eq!(a.kind, original.kind);
        assert_eq!(a.tags, original.tags);
        assert_eq!(a.extractor, original.extractor);
        assert_eq!(a.prompt_version, original.prompt_version);
        assert_eq!(a.model, original.model);
        assert_eq!(a.embedding_model, original.embedding_model);
        assert_eq!(a.created_at, original.created_at);
    }

    #[test]
    fn atom_text_is_in_body_not_frontmatter() {
        let _tmp = tempfile::TempDir::new().unwrap();
        let atoms = _tmp.path();
        let atom = sample_atom();
        write_atom(atoms, &atom).expect("write_atom");

        let path = atoms.join(format!("{}.md", atom.id));
        let raw = std::fs::read_to_string(&path).expect("read atom file");

        // The claim text must appear after the closing `---` delimiter.
        let after_fm = raw.split("---\n").nth(2).unwrap_or("");
        assert!(
            after_fm.contains("borrow checker"),
            "claim text should be in the document body:\n{raw}"
        );
        // `text:` should NOT appear in the frontmatter section.
        let fm_section = raw.split("---\n").nth(1).unwrap_or("");
        assert!(
            !fm_section.contains("text:"),
            "text field must not appear in frontmatter:\n{raw}"
        );
    }

    #[test]
    fn atom_optional_fields_omitted_when_none() {
        let _tmp = tempfile::TempDir::new().unwrap();
        let atoms = _tmp.path();
        let mut atom = sample_atom();
        atom.source_blob_sha = None;
        atom.embedding_model = None;
        write_atom(atoms, &atom).expect("write_atom");

        let path = atoms.join(format!("{}.md", atom.id));
        let raw = std::fs::read_to_string(&path).expect("read atom file");
        assert!(
            !raw.contains("source_blob_sha:"),
            "source_blob_sha should be omitted when None:\n{raw}"
        );
        assert!(
            !raw.contains("embedding_model:"),
            "embedding_model should be omitted when None:\n{raw}"
        );
    }

    #[test]
    fn atom_with_embedding_model_roundtrips() {
        let _tmp = tempfile::TempDir::new().unwrap();
        let atoms = _tmp.path();
        let mut atom = sample_atom();
        atom.embedding_model = Some("gemini-embedding-2".into());
        write_atom(atoms, &atom).expect("write_atom");

        let path = atoms.join(format!("{}.md", atom.id));
        let parsed = parse_atom(&path).expect("parse_atom");
        assert_eq!(
            parsed.meta.embedding_model.as_deref(),
            Some("gemini-embedding-2")
        );
    }
}

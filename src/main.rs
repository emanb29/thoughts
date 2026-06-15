use std::io::{self, Read};
use std::path::{Path, PathBuf};

use eyre::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use thoughts::{
    Molecule, Parsed, blobs_dir, copy_to_blob, gdrive_credentials_path, gdrive_oauth_keys_path,
    gdrive_refresh_token_valid, gemini_key_path, now_rfc3339_seconds, parse_molecule,
    read_gemini_key, scan_molecules, thoughts_dir, write_gemini_key, write_molecule,
};
use thoughts::embedding::DualEmbedder;
use thoughts::index::{IndexStore, LanceDbIndex, rebuild_index_from_atoms};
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
    #[command(visible_alias = "save")]
    Add {
        /// Thought text, URL, or (with --source file) a file path. Bare words
        /// are joined with spaces, so `t add my thought` == `t add 'my thought'`.
        /// If omitted, read from stdin.
        target: Vec<String>,
        /// Where the thought came from. Auto-detected as `url` for http(s) targets; otherwise `manual`.
        #[arg(long, value_enum)]
        source: Option<Source>,
        /// Optional origin override (URL, file path, voice-note path, etc.).
        #[arg(long)]
        origin: Option<String>,
        /// Optional commentary stored as the molecule body for url/file captures.
        #[arg(long)]
        note: Option<String>,
        /// Tag the molecule. Repeatable (`-t a -t b`) and comma-separated
        /// (`-t a,b`) both work; tags are trimmed and de-duplicated.
        #[arg(long = "tag", short = 't', value_delimiter = ',')]
        tag: Vec<String>,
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
    /// Regenerate the derived vector index (both embedding spaces + link graph)
    /// from canonical atom .md files WITHOUT re-running the LLM extractor.
    ///
    /// Use this after changing the embedding model or atom granularity/prompt:
    /// the design principle is "model change = rebuild, not migration".
    /// The atom .md files are the source of truth; the index is a derived,
    /// rebuildable cache.
    ///
    /// Steps: scan atoms dir, re-embed via DualEmbedder, upsert all nodes,
    /// then run a full clean link rebuild (bounded diversity-pruned out-degree).
    Rebuild,
    /// Run one on-demand triage round (drain all actionable molecules through
    /// all pipeline phases) with rich progress output. Equivalent to starting
    /// the daemon with `--once`, but friendlier for interactive use.
    Triage,
    /// Find molecules and atoms related to a concept (semantic kNN over the
    /// embedding index). The concept is embedded with Gemini when reachable
    /// (the multimodal primary space), otherwise the local text-only fallback;
    /// results are the nearest nodes by cosine similarity. (Concept-tier
    /// "particles" are not built yet, so this searches atoms + molecules.)
    #[command(name = "search", visible_alias = "find")]
    Search {
        /// The concept to search for. Bare words are joined (like `t add`),
        /// so `t search machine learning` works without quotes.
        query: Vec<String>,
        /// Maximum number of results to return.
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Explore the knowledgebase without a query: cluster atoms + molecules by
    /// their similarity-link connected components (the "themes" that have
    /// emerged), largest first, each labeled by its members' most-common tags.
    Explore {
        /// Maximum number of clusters to show.
        #[arg(long, default_value_t = 20)]
        limit: usize,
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

/// Re-join the bare positional words clap collected for `t add` into a
/// single thought string. The shell has already done word-splitting and
/// expansion before we see `words`, so all we do is reconstruct the line
/// with single-space separators. An empty vec means nothing was passed,
/// which we signal as `None` so `add` falls back to reading stdin.
///
/// Note: this collapses any run of shell whitespace between words to one
/// space (`t add a    b` -> `"a b"`); that information is lost at the
/// shell boundary and cannot be recovered here. See `tests/add_cli.rs`
/// for the full set of shell-expansion behaviors this implies.
fn join_target(words: Vec<String>) -> Option<String> {
    if words.is_empty() {
        None
    } else {
        Some(words.join(" "))
    }
}

/// Clean up user-supplied tags: trim surrounding whitespace, drop empties,
/// and de-duplicate while preserving first-seen order. Comparison is
/// case-sensitive — tags are stored as the user wrote them. Pure.
fn normalize_tags(tags: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    tags.into_iter()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .filter(|t| seen.insert(t.clone()))
        .collect()
}

fn add(
    target: Option<String>,
    source: Option<Source>,
    origin: Option<String>,
    note: Option<String>,
    tags: Vec<String>,
) -> Result<()> {
    let tags = normalize_tags(tags);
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
        tags,
        generated_tags: Vec::new(),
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
/// are skipped: gh via `auth status`; gdrive via a refresh_token probe
/// against Google's token endpoint pinned to the Drive scope (the
/// reference server's `auth` subcommand is NOT idempotent on its own).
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
    // The legacy reference server's `auth` subcommand is NOT idempotent --
    // it unconditionally relaunches the interactive browser flow even when
    // a valid refresh_token already exists on disk. We enforce idempotence
    // ourselves: if we already have credentials that survive a refresh
    // against the required Drive scope, skip the npx call entirely.
    //
    // The server needs a GCP OAuth client JSON to even start the flow.
    // By default it looks for `gcp-oauth.keys.json` alongside its own
    // install dir (inside the npx cache, which is volatile), so we
    // redirect both the keys path and the credentials cache to a stable
    // location under `$THOUGHTS_DIR/.gdrive/` via the server's documented
    // env vars.
    let keys_path = gdrive_oauth_keys_path();
    let creds_path = gdrive_credentials_path();
    if !keys_path.exists() {
        // Both URLs are project-scoped; without a selected project the user
        // lands in GCP's project picker first, which is the right next step
        // anyway. We pop them in browser order so the visible tab is the
        // OAuth-client form.
        const DRIVE_API_URL: &str =
            "https://console.cloud.google.com/apis/library/drive.googleapis.com";
        const OAUTH_CLIENT_URL: &str =
            "https://console.cloud.google.com/apis/credentials/oauthclient";
        if let Some(parent) = keys_path.parent()
            && let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("    (warning: could not create {}: {e})", parent.display());
            }
        println!("✗ gdrive-mcp: OAuth client JSON not found at {}", keys_path.display());
        println!("    Opening GCP Console in your browser:");
        println!("      • Drive API enable:    {DRIVE_API_URL}");
        println!("      • OAuth client create: {OAUTH_CLIENT_URL}  (Application type: Desktop app)");
        thoughts::doctor::open_url(DRIVE_API_URL);
        thoughts::doctor::open_url(OAUTH_CLIENT_URL);
        println!("    Download the client JSON and save it as:");
        println!("        {}", keys_path.display());
        println!("    Then re-run `t auth-all`.");
        println!("    Skipping gdrive-mcp for now.");
        failed.push("gdrive-mcp");
    } else if creds_path.exists() {
        // Idempotence guard: probe the cached refresh_token against
        // Google's token endpoint, pinning the request to the scope the
        // server requires. If it returns a working access token, we know
        // the next daemon spawn will succeed and there's nothing for the
        // user to do.
        match gdrive_refresh_token_valid() {
            Ok(()) => {
                println!("✓ gdrive-mcp: cached credentials valid for {} ({}), skipping",
                    thoughts::GDRIVE_REQUIRED_SCOPE, creds_path.display());
                skipped += 1;
            }
            Err(reason) => {
                println!("→ gdrive-mcp: cached creds rejected ({reason}); re-running auth");
                if let Some(parent) = creds_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match Command::new("npx")
                    .args(["-y", "@modelcontextprotocol/server-gdrive", "auth"])
                    .env("GDRIVE_OAUTH_PATH", &keys_path)
                    .env("GDRIVE_CREDENTIALS_PATH", &creds_path)
                    .status()
                {
                    Ok(s) if s.success() => ran += 1,
                    Ok(_) | Err(_) => failed.push("gdrive-mcp"),
                }
            }
        }
    } else {
        if let Some(parent) = creds_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        println!("→ gdrive-mcp: launching `npx -y @modelcontextprotocol/server-gdrive auth`");
        println!("    GDRIVE_OAUTH_PATH={}", keys_path.display());
        println!("    GDRIVE_CREDENTIALS_PATH={}", creds_path.display());
        match Command::new("npx")
            .args(["-y", "@modelcontextprotocol/server-gdrive", "auth"])
            .env("GDRIVE_OAUTH_PATH", &keys_path)
            .env("GDRIVE_CREDENTIALS_PATH", &creds_path)
            .status()
        {
            Ok(s) if s.success() => ran += 1,
            Ok(_) | Err(_) => failed.push("gdrive-mcp"),
        }
    }

    // --- claude CLI -------------------------------------------------------
    // The claude CLI is used by ClaudeCliExtractor for Tier-1 atom extraction.
    // We can't run a real extraction as an auth check (cost + latency), so we
    // treat presence on PATH as sufficient. Auth is managed interactively by
    // the user via `claude login`; we just guide them to that command if it's
    // missing or if they want to re-auth.
    if claude_cli_on_path() {
        println!("✓ claude: CLI present; if you need to re-auth run `claude login` separately");
        skipped += 1;
    } else {
        println!("✗ claude: not found on PATH");
        println!("    Atom extraction requires the Claude CLI. Install it:");
        for line in thoughts::doctor::install_suggestions("claude", thoughts::doctor::detect_os()) {
            println!("    {line}");
        }
        println!("    Without `claude`, molecules park at `triaged` (opt out: THOUGHTS_ENRICH=0).");
        failed.push("claude");
    }
    println!();

    // --- Gemini API key ---------------------------------------------------
    // The key lives ONLY at $THOUGHTS_DIR/.gemini-key (no env var fallback).
    // Idempotence: if the file already exists AND the key inside validates
    // against the Gemini API, skip the interactive flow.
    let gemini_key_path = gemini_key_path();
    let already_valid = if thoughts::doctor::gemini_key_present() {
        // Quick live probe: try to embed a single short string.
        match read_gemini_key() {
            Ok(key) => validate_gemini_key_live(&key).is_ok(),
            Err(_) => false,
        }
    } else {
        false
    };

    if already_valid {
        println!("✓ gemini-key: key file present and validates, skipping ({})", gemini_key_path.display());
        skipped += 1;
    } else {
        match gemini_auth_interactive(&gemini_key_path) {
            Ok(()) => ran += 1,
            Err(e) => {
                eprintln!("✗ gemini-key: {e}");
                failed.push("gemini-key");
            }
        }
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

/// Interactive Gemini key setup for `t auth-all`.
///
/// Walks the user through:
///   1. Opening AI Studio to create the key.
///   2. Reminding them to restrict it (Generative Language API only).
///   3. Reading the key from stdin.
///   4. Validating it with a live Gemini API request (reject + do NOT save on failure).
///   5. Requiring an explicit "yes" confirmation that the key has been restricted.
///   6. Saving to the key file (0600).
///
/// # Honesty note
/// The key's restriction status cannot be verified server-side from the key
/// value alone. Enforcement here is guided steps, a mandatory "yes"
/// confirmation, and functional validation (proves the key works, not that
/// it's restricted). We document this honestly rather than pretending we can
/// detect it.
fn gemini_auth_interactive(key_path: &std::path::Path) -> eyre::Result<()> {
    use std::io::{BufRead, Write};

    const AISTUDIO_URL: &str = "https://aistudio.google.com/app/apikey";

    println!("→ gemini-key: interactive setup");
    println!();
    println!("  Step 1: Open Google AI Studio and create a new API key.");
    thoughts::doctor::open_url(AISTUDIO_URL);
    println!("    URL: {AISTUDIO_URL}");
    println!();
    println!("  Step 2: RESTRICT the key to 'Generative Language API' only.");
    println!("    In the key details, go to 'API restrictions' and select");
    println!("    'Restrict key' → choose 'Generative Language API'.");
    println!("    (We cannot verify restriction server-side; we rely on you to");
    println!("     confirm this step. A compromised unrestricted key is a bigger risk.)");
    println!();

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();

    // Step 3: read the key.
    print!("  Paste the API key here (then press Enter): ");
    stdout.lock().flush().ok();
    let mut key = String::new();
    stdin.lock().read_line(&mut key)?;
    let key = key.trim().to_string();
    if key.is_empty() {
        eyre::bail!("no key entered; re-run `t auth-all` when ready");
    }

    // Step 4: validate with a live request.
    println!();
    println!("  Validating key against Gemini API...");
    if let Err(why) = validate_gemini_key_live(&key) {
        eyre::bail!(
            "key validation failed against the Gemini API: {why}\n   \
             (check the key is correct/not revoked and that your account/tier \
             can access the embedding model, then re-run `t auth-all`)"
        );
    }
    println!("  ✓ Key authenticates successfully.");
    println!();

    // Step 5: require explicit restriction confirmation.
    // We are honest that we cannot read back the restriction status from the
    // key value; this step is a mandatory UX gate, not a technical check.
    println!("  IMPORTANT: Did you restrict the key to 'Generative Language API' only?");
    println!("  (A restricted key limits blast radius if the key is ever leaked.)");
    print!("  Type 'yes' to confirm restriction, or anything else to abort: ");
    stdout.lock().flush().ok();
    let mut confirm = String::new();
    stdin.lock().read_line(&mut confirm)?;
    let restriction_confirmed = matches!(confirm.trim().to_ascii_lowercase().as_str(), "yes" | "y");

    // Pure decision: saves only when both the key validates AND restriction is confirmed.
    if !should_save_key(/* validates= */ true, restriction_confirmed) {
        eyre::bail!(
            "key not saved — please restrict it to 'Generative Language API' \
             in AI Studio, then re-run `t auth-all`."
        );
    }

    // Step 6: persist.
    write_gemini_key(&key)?;
    println!("  ✓ Key saved to {}", key_path.display());
    Ok(())
}

/// Pure decision: should we persist the key given validation outcome and
/// restriction confirmation?
///
/// Both conditions must be true:
///   - `validates`: the key authenticated to the Gemini API (live probe passed).
///   - `restriction_confirmed`: the user explicitly confirmed the key is
///     restricted to "Generative Language API" only.
///
/// This cannot be a server-side check — the Gemini API does not expose the
/// key's restriction policy in its responses. Enforcement is: guided steps +
/// mandatory "yes" confirmation + functional validation. We document this
/// honestly rather than pretending we can detect it server-side.
pub fn should_save_key(validates: bool, restriction_confirmed: bool) -> bool {
    validates && restriction_confirmed
}

/// Validate a Gemini API key with a live embedding request.
///
/// Sends a minimal `embedContent` request against the configured embedding
/// model (see `GeminiEmbedder` for the wire protocol). Returns `Ok(())` on
/// HTTP 200 with a parseable body, or
/// `Err(reason)` carrying the real HTTP status + body snippet (or network
/// error) so failures are diagnosable. Proves the key is functional for that
/// model — NOT that it is restricted (the API doesn't expose that).
fn validate_gemini_key_live(key: &str) -> Result<(), String> {
    use thoughts::embedding::{GeminiEmbedder, build_gemini_request, parse_gemini_response};

    // Single source of truth — same model id GeminiEmbedder uses.
    let model = GeminiEmbedder::MODEL;
    let body = build_gemini_request(model, "ping");
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    );

    let rt = tokio::runtime::Runtime::new().map_err(|e| format!("tokio runtime: {e}"))?;
    rt.block_on(async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        let payload = serde_json::to_vec(&body).map_err(|e| format!("encode request: {e}"))?;
        let resp = client
            .post(&url)
            .header("x-goog-api-key", key)
            .header("content-type", "application/json")
            .body(payload)
            .send()
            .await
            .map_err(|e| format!("request to model `{model}`: {e}"))?;
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| format!("reading response: {e}"))?;
        if !status.is_success() {
            let snippet: String = String::from_utf8_lossy(&bytes).trim().chars().take(400).collect();
            return Err(format!("HTTP {status} from model `{model}`: {snippet}"));
        }
        parse_gemini_response(&bytes)
            .map(|_| ())
            .map_err(|e| format!("parsing embedding response: {e}"))
    })
}

fn gh_already_authed() -> bool {
    std::process::Command::new("gh")
        .args(["auth", "status"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Returns `true` when the `claude` CLI binary can be found on PATH.
/// Presence is sufficient to consider the auth flow "satisfied" for
/// `t auth-all`; interactive re-auth is `claude login` and is orthogonal.
fn claude_cli_on_path() -> bool {
    std::process::Command::new("claude")
        .arg("--version")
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
            tag,
        } => add(join_target(target), source, origin, note, tag),
        Cmd::List { prefix } => list(prefix),
        Cmd::Doctor => doctor(),
        Cmd::AuthAll => auth_all(),
        Cmd::Rebuild => rebuild(),
        Cmd::Triage => triage(),
        Cmd::Search { query, limit } => search(query, limit),
        Cmd::Explore { limit } => explore(limit),
    }
}

/// Compute the path of a sibling binary sitting next to `current_exe`.
///
/// Given the path of the currently-running executable (e.g. `/usr/local/bin/t`)
/// and the name of a sibling binary (e.g. `"thought-universe-triage"`), returns
/// `<parent-dir>/<name><EXE_SUFFIX>`. Pure: no filesystem access, no process
/// spawning — safe to unit-test with any fake path.
fn sibling_binary(current_exe: &Path, name: &str) -> PathBuf {
    let suffix = std::env::consts::EXE_SUFFIX; // ".exe" on Windows, "" elsewhere
    let filename = format!("{name}{suffix}");
    match current_exe.parent() {
        Some(dir) => dir.join(filename),
        None => PathBuf::from(filename),
    }
}

/// Run one on-demand triage round by delegating to the `thought-universe-triage`
/// daemon binary with `--once`. The sibling binary next to the current executable
/// is preferred; falls back to PATH resolution if not found there.
fn triage() -> Result<()> {
    use std::process::Command;

    let sibling = std::env::current_exe()
        .ok()
        .map(|exe| sibling_binary(&exe, "thought-universe-triage"));

    let program: std::ffi::OsString = match sibling {
        Some(ref p) if p.is_file() => p.as_os_str().to_owned(),
        _ => "thought-universe-triage".into(),
    };

    let status = Command::new(&program)
        .arg("--once")
        .status()
        .with_context(|| format!("launching {}", program.to_string_lossy()))?;

    if !status.success() {
        let code = status.code().unwrap_or(1);
        eyre::bail!("thought-universe-triage --once exited with code {code}");
    }
    Ok(())
}

/// Regenerate the derived vector index from canonical atom .md files.
///
/// This is a synchronous CLI command that:
/// 1. Builds a DualEmbedder (Gemini primary + local fastembed secondary).
/// 2. Scans all atom .md files under `~/thoughts/universe/atoms/`.
/// 3. Loads molecule body text for each unique parent molecule.
/// 4. Re-embeds everything via the DualEmbedder.
/// 5. Runs a full clean link rebuild (both spaces, bounded diversity-pruned).
///
/// Model/granularity changes are applied by running `t rebuild` after the
/// atoms have been updated — never by migrating the index.
///
/// Writes the persistent LanceDB index under `~/thoughts/universe/index/`
/// (the same store the daemon reads), so a rebuild regenerates the on-disk
/// index for real rather than a discarded in-memory one.
fn rebuild() -> Result<()> {
    let root = thoughts_dir();
    let atoms_dir = thoughts::atoms_dir(&root);

    eprintln!(
        "t rebuild: scanning atoms in {}",
        atoms_dir.display()
    );

    // Build a tokio runtime for the async embedding calls.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building tokio runtime for rebuild")?;

    rt.block_on(async move {
        let embedder = DualEmbedder {
            primary: Box::new(thoughts::embedding::GeminiEmbedder::default()),
            secondary: Box::new(
                thoughts::embedding::FastembedEmbedder::new(
                    thoughts::embedding::FastembedEmbedder::DEFAULT_MODEL,
                )
                .context("initialising local fastembed embedder")?,
            ),
        };
        let index: std::sync::Arc<dyn IndexStore> = std::sync::Arc::new(
            LanceDbIndex::open(thoughts::index_dir(&root)).context("opening LanceDB index")?,
        );

        // Molecule body text loader: parse the molecule .md on demand.
        let root2 = root.clone();
        let molecule_text_for = move |mol_id: &str| -> Option<String> {
            // Search inbox + universe/molecules for the molecule file.
            let candidate_dirs = thoughts::molecule_dirs(&root2);
            for dir in candidate_dirs {
                let path = dir.join(format!("{mol_id}.md"));
                if let Ok(parsed) = thoughts::parse_molecule(&path) {
                    return Some(parsed.body);
                }
            }
            None
        };

        let (atom_count, molecule_count, edge_count) = rebuild_index_from_atoms(
            &atoms_dir,
            &embedder,
            index.as_ref(),
            &molecule_text_for,
        )
        .await
        .context("rebuild_index_from_atoms")?;

        println!(
            "t rebuild: done — {atom_count} atom(s), {molecule_count} molecule(s), {edge_count} edge(s)"
        );
        Ok::<(), eyre::Report>(())
    })?;

    Ok(())
}

/// Semantic search: find the atoms/molecules nearest a concept.
///
/// Embeds the query with Gemini (the multimodal primary space) when reachable,
/// otherwise the local text-only fallback (per the dual-embedding design), then
/// runs a cosine kNN over the persistent LanceDB index. The search space MUST
/// match the embedder that produced the query vector (cross-model cosine is
/// meaningless). Each hit's display text is read from its canonical `.md`.
fn search(query_words: Vec<String>, limit: usize) -> Result<()> {
    use thoughts::embedding::{Embedder, EmbeddingSpace, FastembedEmbedder, GeminiEmbedder};

    let concept = query_words.join(" ").trim().to_string();
    eyre::ensure!(
        !concept.is_empty(),
        "search needs a concept, e.g. `t search machine learning`"
    );
    let limit = limit.max(1);
    let root = thoughts_dir();
    let atoms = thoughts::atoms_dir(&root);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building tokio runtime for search")?;

    rt.block_on(async move {
        let q = vec![concept.clone()];
        let gemini = GeminiEmbedder::default();
        let (space, qvec, space_label) = match gemini.embed(&q).await {
            Ok(mut v) if !v.is_empty() => {
                (EmbeddingSpace::Primary, v.remove(0), "gemini (primary)")
            }
            _ => {
                eprintln!("(gemini unavailable — searching the local text-only space)");
                let local = FastembedEmbedder::new(FastembedEmbedder::DEFAULT_MODEL)
                    .context("initialising local fallback embedder")?;
                let mut v = local.embed(&q).await.context("local embed of query")?;
                eyre::ensure!(!v.is_empty(), "local embedder returned no vector");
                (EmbeddingSpace::Secondary, v.remove(0), "local fastembed (fallback)")
            }
        };

        let index = thoughts::index::LanceDbIndex::open(thoughts::index_dir(&root))
            .context("opening LanceDB index")?;
        // exclude_id "" — the query is not itself a node in the index.
        let hits = index.knn(&qvec, space, limit, "").await.context("kNN query")?;

        if hits.is_empty() {
            println!(
                "No matches in the {space_label} space. Is the index built? Run `t triage` or `t rebuild`."
            );
            return Ok::<(), eyre::Report>(());
        }

        println!("Top {} for \"{concept}\"  [{space_label}]", hits.len());
        for (i, (id, sim)) in hits.iter().enumerate() {
            let (tier, ulid) = split_node_id(id).unwrap_or(("?", id.as_str()));
            match tier {
                "atom" => match thoughts::parse_atom(&atoms.join(format!("{ulid}.md"))) {
                    Ok(a) => {
                        println!("{:>2}. {sim:.3} [atom]     {}", i + 1, truncate(&a.meta.text, 100));
                        println!("        \u{21b3} from molecule {}", a.meta.molecule_id);
                    }
                    Err(_) => println!("{:>2}. {sim:.3} [atom]     (file {ulid} missing)", i + 1),
                },
                "molecule" => println!(
                    "{:>2}. {sim:.3} [molecule] {}",
                    i + 1,
                    truncate(&molecule_preview(&root, ulid), 100)
                ),
                other => println!("{:>2}. {sim:.3} [{other}] {ulid}", i + 1),
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// Split a node id (`"atom:<ulid>"` / `"molecule:<ulid>"`) into (tier, ulid).
fn split_node_id(id: &str) -> Option<(&str, &str)> {
    id.split_once(':')
}

/// One-line, length-bounded preview of a string (whitespace runs collapsed).
fn truncate(s: &str, max: usize) -> String {
    let one_line = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() <= max {
        one_line
    } else {
        let head: String = one_line.chars().take(max).collect();
        format!("{head}\u{2026}")
    }
}

/// Best-effort molecule body preview by ULID (searches inbox + universe).
fn molecule_preview(root: &Path, ulid: &str) -> String {
    for dir in thoughts::molecule_dirs(root) {
        if let Ok(parsed) = thoughts::parse_molecule(&dir.join(format!("{ulid}.md"))) {
            return parsed.body;
        }
    }
    format!("(molecule {ulid} missing)")
}

/// Explore the knowledgebase by clustering linked nodes (atoms + molecules)
/// into similarity-link connected components — the "themes" that have emerged.
/// Reads the link graph from the index, groups by connected component, and
/// prints each multi-node cluster (largest first) with a tag-derived theme.
fn explore(limit: usize) -> Result<()> {
    use std::collections::BTreeMap;
    use thoughts::embedding::EmbeddingSpace;

    let limit = limit.max(1);
    let root = thoughts_dir();
    let atoms_dir = thoughts::atoms_dir(&root);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building tokio runtime for explore")?;

    rt.block_on(async move {
        let index = thoughts::index::LanceDbIndex::open(thoughts::index_dir(&root))
            .context("opening LanceDB index")?;
        let nodes = index.list_all_nodes().await.context("listing index nodes")?;
        if nodes.is_empty() {
            println!("Knowledgebase is empty. Capture with `t add`, then `t triage`.");
            return Ok::<(), eyre::Report>(());
        }

        // Cluster within the space that has vectors: primary if any node has a
        // primary vector, else the local (secondary) fallback space.
        let space = if nodes.iter().any(|n| n.primary_vec.is_some()) {
            EmbeddingSpace::Primary
        } else {
            EmbeddingSpace::Secondary
        };

        let ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
        let mut edges: Vec<(String, String)> = Vec::new();
        for n in &nodes {
            for e in index.edges_from(&n.id, space).await.context("reading edges")? {
                edges.push((e.from_id, e.to_id));
            }
        }

        let mut comps = connected_components(&ids, &edges);
        comps.sort_by_key(|c| std::cmp::Reverse(c.len()));
        let singletons = comps.iter().filter(|c| c.len() == 1).count();
        let clusters: Vec<&Vec<String>> = comps.iter().filter(|c| c.len() >= 2).collect();

        if clusters.is_empty() {
            println!(
                "No clusters yet — {} node(s), none linked. Run `t triage`/`t rebuild` to build links, or capture more related thoughts.",
                ids.len()
            );
            return Ok(());
        }

        println!(
            "{} cluster(s) in the {} space (+{singletons} unlinked node(s)):",
            clusters.len(),
            space_name(space),
        );
        for (ci, comp) in clusters.iter().take(limit).enumerate() {
            let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut lines: Vec<String> = Vec::new();
            for id in comp.iter() {
                let (tier, ulid) = split_node_id(id).unwrap_or(("?", id.as_str()));
                match tier {
                    "atom" => {
                        if let Ok(a) = thoughts::parse_atom(&atoms_dir.join(format!("{ulid}.md"))) {
                            for t in &a.meta.tags {
                                *tag_counts.entry(t.clone()).or_default() += 1;
                            }
                            lines.push(format!("    [atom]     {}", truncate(&a.meta.text, 90)));
                        }
                    }
                    "molecule" => lines.push(format!(
                        "    [molecule] {}",
                        truncate(&molecule_preview(&root, ulid), 90)
                    )),
                    other => lines.push(format!("    [{other}] {ulid}")),
                }
            }
            let theme = top_tags(&tag_counts, 3);
            let theme_str = if theme.is_empty() {
                String::new()
            } else {
                format!("  \u{b7}  theme: {}", theme.join(", "))
            };
            println!("\nCluster {} \u{2014} {} nodes{theme_str}", ci + 1, comp.len());
            for l in lines.iter().take(12) {
                println!("{l}");
            }
            if lines.len() > 12 {
                println!("    \u{2026} and {} more", lines.len() - 12);
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// Group node ids into connected components over an undirected edge list
/// (union-find). Ids untouched by any edge form singleton components.
fn connected_components(ids: &[String], edges: &[(String, String)]) -> Vec<Vec<String>> {
    use std::collections::HashMap;
    let mut parent: HashMap<String, String> = ids.iter().map(|i| (i.clone(), i.clone())).collect();
    for (a, b) in edges {
        // Skip edges referencing ids not in the node set.
        if !parent.contains_key(a) || !parent.contains_key(b) {
            continue;
        }
        let ra = uf_find(&parent, a);
        let rb = uf_find(&parent, b);
        if ra != rb {
            parent.insert(ra, rb);
        }
    }
    let mut groups: HashMap<String, Vec<String>> = HashMap::new();
    for id in ids {
        let r = uf_find(&parent, id);
        groups.entry(r).or_default().push(id.clone());
    }
    groups.into_values().collect()
}

/// Union-find root lookup (no path compression — fine at personal scale).
fn uf_find(parent: &std::collections::HashMap<String, String>, x: &str) -> String {
    let mut cur = x.to_string();
    loop {
        match parent.get(&cur) {
            Some(p) if p != &cur => cur = p.clone(),
            _ => return cur,
        }
    }
}

/// Top-N tags by descending frequency (ties broken alphabetically).
fn top_tags(counts: &std::collections::BTreeMap<String, usize>, n: usize) -> Vec<String> {
    let mut v: Vec<(&String, &usize)> = counts.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    v.into_iter().take(n).map(|(t, _)| t.clone()).collect()
}

/// Human label for an embedding space (shown in `t explore`/`t search`).
fn space_name(space: thoughts::embedding::EmbeddingSpace) -> &'static str {
    use thoughts::embedding::EmbeddingSpace;
    match space {
        EmbeddingSpace::Primary => "gemini (primary)",
        EmbeddingSpace::Secondary => "local (fallback)",
    }
}

#[cfg(test)]
mod tag_helper_tests {
    use super::normalize_tags;

    fn v(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn trims_and_drops_empties() {
        assert_eq!(normalize_tags(v(&["  rust ", "", "  ", "idea"])), v(&["rust", "idea"]));
    }

    #[test]
    fn dedups_preserving_first_seen_order() {
        assert_eq!(normalize_tags(v(&["b", "a", "b", "a"])), v(&["b", "a"]));
    }

    #[test]
    fn case_sensitive_distinct() {
        assert_eq!(normalize_tags(v(&["Rust", "rust"])), v(&["Rust", "rust"]));
    }

    #[test]
    fn empty_input_yields_empty() {
        assert!(normalize_tags(Vec::new()).is_empty());
    }
}

#[cfg(test)]
mod explore_helper_tests {
    use super::{connected_components, top_tags};
    use std::collections::BTreeMap;

    fn s(x: &str) -> String {
        x.to_string()
    }

    #[test]
    fn connected_components_groups_linked_nodes() {
        let ids = vec![s("a"), s("b"), s("c"), s("d")];
        let edges = vec![(s("a"), s("b")), (s("b"), s("c"))];
        let mut comps = connected_components(&ids, &edges);
        comps.sort_by_key(|c| c.len());
        assert_eq!(comps.len(), 2, "expected {{d}} and {{a,b,c}}");
        assert_eq!(comps[0], vec![s("d")]);
        let mut big = comps[1].clone();
        big.sort();
        assert_eq!(big, vec![s("a"), s("b"), s("c")]);
    }

    #[test]
    fn top_tags_orders_by_frequency_then_alpha() {
        let mut c = BTreeMap::new();
        c.insert(s("rust"), 3);
        c.insert(s("design"), 1);
        c.insert(s("embeddings"), 3);
        assert_eq!(top_tags(&c, 2), vec![s("embeddings"), s("rust")]);
    }
}

#[cfg(test)]
mod search_helper_tests {
    use super::{split_node_id, truncate};

    #[test]
    fn split_node_id_parses_tier_and_ulid() {
        assert_eq!(split_node_id("atom:01ABC"), Some(("atom", "01ABC")));
        assert_eq!(split_node_id("molecule:01XYZ"), Some(("molecule", "01XYZ")));
        assert_eq!(split_node_id("nocolon"), None);
    }

    #[test]
    fn truncate_collapses_whitespace_and_bounds_length() {
        assert_eq!(truncate("  a\n b   c ", 100), "a b c");
        let long = "x".repeat(200);
        let t = truncate(&long, 10);
        assert_eq!(t.chars().count(), 11); // 10 chars + ellipsis
        assert!(t.ends_with('\u{2026}'));
    }
}

#[cfg(test)]
mod sibling_binary_tests {
    use super::sibling_binary;
    use std::path::{Path, PathBuf};

    #[test]
    fn sibling_is_in_same_dir_as_current_exe() {
        let exe = Path::new("/usr/local/bin/t");
        let got = sibling_binary(exe, "thought-universe-triage");
        let suffix = std::env::consts::EXE_SUFFIX;
        let expected = PathBuf::from(format!("/usr/local/bin/thought-universe-triage{suffix}"));
        assert_eq!(got, expected);
    }

    #[test]
    fn sibling_with_no_parent_uses_bare_name() {
        // Path with no parent component (edge case: bare filename).
        let exe = Path::new("t");
        let got = sibling_binary(exe, "thought-universe-triage");
        let suffix = std::env::consts::EXE_SUFFIX;
        assert_eq!(got, PathBuf::from(format!("thought-universe-triage{suffix}")));
    }
}

#[cfg(test)]
mod join_target_tests {
    use super::join_target;

    fn v(words: &[&str]) -> Vec<String> {
        words.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn empty_vec_is_none_for_stdin_fallback() {
        assert_eq!(join_target(Vec::new()), None);
    }

    #[test]
    fn single_word_passes_through() {
        assert_eq!(join_target(v(&["hello"])), Some("hello".to_string()));
    }

    #[test]
    fn bare_words_join_with_single_spaces() {
        assert_eq!(
            join_target(v(&["my", "thought", "like", "this"])),
            Some("my thought like this".to_string())
        );
    }

    #[test]
    fn already_quoted_single_arg_is_unchanged() {
        // The shell hands us one element for `t add 'my thought like this'`;
        // joining a one-element vec is a no-op, so the bare-word and quoted
        // forms produce identical thought text.
        assert_eq!(
            join_target(v(&["my thought like this"])),
            join_target(v(&["my", "thought", "like", "this"])),
        );
    }

    #[test]
    fn empty_string_words_still_count_as_present() {
        // An explicitly-passed empty arg (e.g. `t add ''`) is NOT the same
        // as passing nothing: it yields Some(""), not None. `add` then
        // rejects it downstream as an empty thought rather than reading stdin.
        assert_eq!(join_target(v(&[""])), Some(String::new()));
    }
}

#[cfg(test)]
mod github_ref_tests {
    use super::canonicalize_github_ref;

    // Design decision: `t add owner/repo#N` is shorthand that expands to a
    // full GitHub issues URL; the triage daemon then tries issue/pr both ways.
    #[test]
    fn expands_owner_repo_number_to_issues_url() {
        assert_eq!(
            canonicalize_github_ref("rust-lang/rust#123").as_deref(),
            Some("https://github.com/rust-lang/rust/issues/123"),
        );
    }

    #[test]
    fn allows_dots_dashes_underscores_in_owner_and_repo() {
        assert_eq!(
            canonicalize_github_ref("a.b-c/d_e.f#1").as_deref(),
            Some("https://github.com/a.b-c/d_e.f/issues/1"),
        );
    }

    #[test]
    fn rejects_missing_hash() {
        assert_eq!(canonicalize_github_ref("owner/repo"), None);
    }

    #[test]
    fn rejects_missing_slash() {
        assert_eq!(canonicalize_github_ref("ownerrepo#1"), None);
    }

    #[test]
    fn rejects_non_numeric_issue_number() {
        assert_eq!(canonicalize_github_ref("owner/repo#12a"), None);
        assert_eq!(canonicalize_github_ref("owner/repo#abc"), None);
    }

    #[test]
    fn rejects_empty_number() {
        assert_eq!(canonicalize_github_ref("owner/repo#"), None);
    }

    #[test]
    fn rejects_empty_owner_or_repo() {
        assert_eq!(canonicalize_github_ref("/repo#1"), None);
        assert_eq!(canonicalize_github_ref("owner/#1"), None);
    }

    #[test]
    fn a_full_url_is_not_treated_as_a_bare_ref() {
        // No `#`, and the `://` colon is not a valid ident char, so a real
        // URL falls through to normal url handling rather than expanding.
        assert_eq!(canonicalize_github_ref("https://github.com/o/r/issues/1"), None);
    }
}

#[cfg(test)]
mod should_save_key_tests {
    use super::should_save_key;

    // Truth table for the pure save decision.
    // Both `validates` AND `restriction_confirmed` must be true to save.
    // This is the minimal gate that (a) proves the key works and (b) enforces
    // the guided restriction step. Neither alone is sufficient.

    #[test]
    fn saves_when_both_true() {
        assert!(
            should_save_key(true, true),
            "key should be saved when it validates AND restriction is confirmed"
        );
    }

    #[test]
    fn does_not_save_when_not_validated() {
        assert!(
            !should_save_key(false, true),
            "key must not be saved when validation failed, even if restriction is confirmed"
        );
    }

    #[test]
    fn does_not_save_when_restriction_not_confirmed() {
        assert!(
            !should_save_key(true, false),
            "key must not be saved when restriction is not confirmed, even if it validates"
        );
    }

    #[test]
    fn does_not_save_when_both_false() {
        assert!(
            !should_save_key(false, false),
            "key must not be saved when both conditions are false"
        );
    }
}

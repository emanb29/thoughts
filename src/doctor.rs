//! Prereq diagnostics for the external tools the daemon shells out to.
//!
//! Each check tries to invoke the tool, captures its version line, and
//! classifies the result. None of these tools is strictly *required* for
//! the daemon to run (missing tools just route through fallbacks or
//! produce `unavailable` molecules), so missing prereqs are warnings,
//! never fatal.
//!
//! [`check_all`] is the entry point used by both the `t doctor`
//! subcommand and the daemon's startup banner.

use std::process::Command;

/// What we check on each prereq.
#[derive(Debug, Clone)]
pub struct Prereq {
    /// Tool name as displayed (`gh`, `yt-dlp`, `ffmpeg`).
    pub name: &'static str,
    /// Whether the check passed.
    pub status: PrereqStatus,
    /// First line of the tool's `--version` output when available.
    pub version: Option<String>,
    /// Short auxiliary note (e.g. `authenticated as ebgam`, `via uvx`).
    pub note: Option<String>,
    /// Short human description of what this tool is used for. Shown in
    /// `t doctor` output so the user understands what they're missing.
    pub purpose: &'static str,
}

#[derive(Debug, Clone)]
pub enum PrereqStatus {
    /// Found, working, ready to use.
    Present,
    /// Not on PATH (or equivalent).
    Missing,
    /// Found but in a state that needs attention (e.g. gh not authed).
    Problem(String),
}

impl PrereqStatus {
    pub fn glyph(&self) -> char {
        match self {
            PrereqStatus::Present => '\u{2713}', // ✓
            PrereqStatus::Missing => '\u{2717}', // ✗
            PrereqStatus::Problem(_) => '!',
        }
    }

    pub fn is_ok(&self) -> bool {
        matches!(self, PrereqStatus::Present)
    }
}

/// Run every check. Order: `gh`, `yt-dlp` (with `uv`/`uvx` fallback
/// awareness), `ffmpeg`, `gdrive-mcp` (presence of `npx` so we can
/// later spawn the MCP server -- auth status is probed only at daemon
/// startup since it requires actually talking to the server), `claude`
/// (for Tier-1 atom extraction), `gemini-key` (for primary embeddings).
pub fn check_all() -> Vec<Prereq> {
    vec![
        check_gh(),
        check_yt_dlp(),
        check_ffmpeg(),
        check_gdrive_mcp(),
        check_claude_cli(),
        check_gemini_key(),
    ]
}

/// Check whether the `claude` CLI is on PATH. This is the default LLM
/// backend used by [`ClaudeCliExtractor`] for Tier-1 atom extraction.
/// The check is presence-only: we don't run an actual extraction to verify
/// auth because that would incur cost and latency.
fn check_claude_cli() -> Prereq {
    let version = run_version("claude", &["--version"]);
    let (status, note) = match &version {
        Some(_) => (
            PrereqStatus::Present,
            Some("atom extractor ready".into()),
        ),
        None => (PrereqStatus::Missing, None),
    };
    Prereq {
        name: "claude",
        status,
        version,
        note,
        purpose: "Tier-1 LLM atom extraction (ClaudeCliExtractor default backend)",
    }
}

/// Check whether a Gemini API key file is present and non-empty at
/// `$THOUGHTS_DIR/.gemini-key`. The key is used for primary
/// `gemini-embedding-2` vectors; the local secondary (fastembed) always
/// runs and is used as a fallback when the key file is absent or the
/// service is unreachable.
pub fn check_gemini_key() -> Prereq {
    gemini_prereq(gemini_key_present(), &crate::gemini_key_path())
}

/// Build the `gemini-key` [`Prereq`] from a presence flag + the key path.
/// Pure (no env / no I/O) so the note wording can be tested directly.
fn gemini_prereq(present: bool, key_path: &std::path::Path) -> Prereq {
    let (status, note) = if present {
        (
            PrereqStatus::Present,
            Some(format!("key file present: {}", key_path.display())),
        )
    } else {
        (
            PrereqStatus::Missing,
            Some("local fastembed secondary still works; Gemini primary will be backfilled".into()),
        )
    };
    Prereq {
        name: "gemini-key",
        status,
        version: None,
        note,
        purpose: "primary Gemini embeddings (gemini-embedding-2); falls back to local fastembed",
    }
}

/// Returns `true` when `$THOUGHTS_DIR/.gemini-key` exists and contains a
/// non-empty (non-whitespace) key.
///
/// Extracted as a pure helper (file I/O only, no network) so it can be
/// tested in isolation via a THOUGHTS_DIR override pointing at a tempdir.
pub fn gemini_key_present() -> bool {
    gemini_key_present_at(&crate::gemini_key_path())
}

/// [`gemini_key_present`] against an explicit path — pure file I/O, so tests
/// can target a tempdir without mutating the global `THOUGHTS_DIR`.
pub fn gemini_key_present_at(path: &std::path::Path) -> bool {
    std::fs::read_to_string(path)
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
}

/// Static probe for the gdrive MCP server's prerequisites. We can't
/// actually spawn the server here (it's an async operation and might
/// require OAuth interaction on first run), so this only checks
/// whether `npx` is available -- the necessary runner for the npm-
/// distributed reference server. The daemon does the real probe at
/// startup.
fn check_gdrive_mcp() -> Prereq {
    let npx = run_version("npx", &["--version"]);
    let (status, note) = match npx {
        Some(_) => (
            PrereqStatus::Present,
            Some("npx present; daemon probes server at startup".into()),
        ),
        None => (PrereqStatus::Missing, None),
    };
    Prereq {
        name: "gdrive-mcp",
        status,
        version: npx,
        note,
        purpose: "Google Drive (public + private content via MCP)",
    }
}

fn check_gh() -> Prereq {
    let version = run_version("gh", &["--version"]);
    let (status, note) = match version {
        Some(_) => {
            let auth_ok = Command::new("gh")
                .args(["auth", "status"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if auth_ok {
                let login = Command::new("gh")
                    .args(["api", "user", "--jq", ".login"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .filter(|s| !s.is_empty());
                let note = login.map(|l| format!("authenticated as {l}"));
                (PrereqStatus::Present, note)
            } else {
                (
                    PrereqStatus::Problem("not authenticated; run `gh auth login`".into()),
                    None,
                )
            }
        }
        None => (PrereqStatus::Missing, None),
    };
    Prereq {
        name: "gh",
        status,
        version: run_version("gh", &["--version"]),
        note,
        purpose: "github issues / PRs (private repos via your gh auth)",
    }
}

/// How the daemon should invoke yt-dlp at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YtDlpMode {
    /// `yt-dlp ...` directly on PATH. Preferred when available.
    Direct,
    /// `uvx yt-dlp ...` via Astral's uv. Fallback when yt-dlp isn't
    /// directly installed but uv is.
    Uvx,
    /// Neither yt-dlp nor uv is present; the dispatcher should skip
    /// video/social URLs (they'll mark unavailable until the user
    /// installs one).
    Unavailable,
}

/// Probe which yt-dlp invocation path is usable on this host. Mirrors
/// the logic in [`check_yt_dlp`] but returns the actionable mode
/// instead of a display-shape `Prereq`.
pub fn yt_dlp_mode() -> YtDlpMode {
    if Command::new("yt-dlp")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return YtDlpMode::Direct;
    }
    if Command::new("uv")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return YtDlpMode::Uvx;
    }
    YtDlpMode::Unavailable
}

fn check_yt_dlp() -> Prereq {
    if let Some(v) = run_version("yt-dlp", &["--version"]) {
        return Prereq {
            name: "yt-dlp",
            status: PrereqStatus::Present,
            version: Some(v),
            note: Some("direct".into()),
            purpose: "video / social hosts (YouTube, TikTok, Vimeo, ...)",
        };
    }
    // Fall back to `uvx yt-dlp` when uv is available.
    if let Some(v) = run_version("uv", &["--version"]) {
        return Prereq {
            name: "yt-dlp",
            status: PrereqStatus::Present,
            version: Some(format!("via {v}")),
            note: Some("uvx".into()),
            purpose: "video / social hosts (YouTube, TikTok, Vimeo, ...)",
        };
    }
    Prereq {
        name: "yt-dlp",
        status: PrereqStatus::Missing,
        version: None,
        note: None,
        purpose: "video / social hosts (YouTube, TikTok, Vimeo, ...)",
    }
}

fn check_ffmpeg() -> Prereq {
    let v = run_version("ffmpeg", &["-version"]);
    Prereq {
        name: "ffmpeg",
        status: if v.is_some() {
            PrereqStatus::Present
        } else {
            PrereqStatus::Missing
        },
        version: v,
        note: None,
        purpose: "small-media downloads (yt-dlp uses ffmpeg for some formats)",
    }
}

fn run_version(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().next()?.trim();
    // Trim trailing noise: gh appends "(2025-09-23) https://...", uv
    // appends "(Homebrew 2026-04-15 ...)", ffmpeg appends "Copyright (c)...".
    let trimmed = line
        .split_once(" (")
        .map(|(head, _)| head)
        .unwrap_or(line)
        .trim_end_matches(" Copyright");
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

// ----- OS detection + install suggestions ----------------------------------

/// Coarse OS family for install suggestions. We don't need anything finer
/// than this.
#[derive(Debug, Clone, Copy)]
pub enum Os {
    Macos,
    Linux(LinuxFamily),
    Windows,
    Unknown,
}

#[derive(Debug, Clone, Copy)]
pub enum LinuxFamily {
    Debian,
    Fedora,
    Arch,
    Alpine,
    Other,
}

/// Detect host OS. Compile-time `cfg` for the major axes; Linux distro
/// family is read from `/etc/os-release` at runtime.
pub fn detect_os() -> Os {
    if cfg!(target_os = "macos") {
        Os::Macos
    } else if cfg!(target_os = "windows") {
        Os::Windows
    } else if cfg!(target_os = "linux") {
        Os::Linux(detect_linux_family())
    } else {
        Os::Unknown
    }
}

pub fn os_label(os: Os) -> String {
    match os {
        Os::Macos => "macOS".into(),
        Os::Linux(LinuxFamily::Debian) => "debian/ubuntu".into(),
        Os::Linux(LinuxFamily::Fedora) => "fedora/rhel".into(),
        Os::Linux(LinuxFamily::Arch) => "arch".into(),
        Os::Linux(LinuxFamily::Alpine) => "alpine".into(),
        Os::Linux(LinuxFamily::Other) => "linux".into(),
        Os::Windows => "windows".into(),
        Os::Unknown => "unknown OS".into(),
    }
}

fn detect_linux_family() -> LinuxFamily {
    let contents = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    let mut ids: Vec<String> = Vec::new();
    for line in contents.lines() {
        if let Some(v) = line.strip_prefix("ID=") {
            ids.push(v.trim_matches('"').to_ascii_lowercase());
        } else if let Some(v) = line.strip_prefix("ID_LIKE=") {
            for id in v.trim_matches('"').split_whitespace() {
                ids.push(id.to_ascii_lowercase());
            }
        }
    }
    for id in &ids {
        match id.as_str() {
            "debian" | "ubuntu" => return LinuxFamily::Debian,
            "fedora" | "rhel" | "centos" => return LinuxFamily::Fedora,
            "arch" => return LinuxFamily::Arch,
            "alpine" => return LinuxFamily::Alpine,
            _ => {}
        }
    }
    LinuxFamily::Other
}

/// Install commands for a given tool on the detected OS. Returns one or
/// more lines (most cases are a single command; a few include an
/// alternative).
pub fn install_suggestions(name: &str, os: Os) -> Vec<String> {
    match name {
        "gh" => match os {
            Os::Macos => vec!["brew install gh".into()],
            Os::Linux(LinuxFamily::Debian) => vec![
                "apt install gh".into(),
                "(or follow https://cli.github.com/ if your apt repo is stale)".into(),
            ],
            Os::Linux(LinuxFamily::Fedora) => vec!["dnf install gh".into()],
            Os::Linux(LinuxFamily::Arch) => vec!["pacman -S github-cli".into()],
            Os::Linux(LinuxFamily::Alpine) => vec!["apk add github-cli".into()],
            Os::Linux(LinuxFamily::Other) | Os::Unknown => {
                vec!["https://cli.github.com/".into()]
            }
            Os::Windows => vec!["winget install GitHub.cli".into()],
        },
        "yt-dlp" => {
            let mut out = match os {
                Os::Macos => vec!["brew install yt-dlp".into()],
                Os::Linux(LinuxFamily::Debian) => vec![
                    "apt install yt-dlp  # OR: pipx install yt-dlp (fresher upstream)".into(),
                ],
                Os::Linux(LinuxFamily::Fedora) => vec!["dnf install yt-dlp".into()],
                Os::Linux(LinuxFamily::Arch) => vec!["pacman -S yt-dlp".into()],
                Os::Linux(LinuxFamily::Alpine) => vec!["apk add yt-dlp".into()],
                Os::Linux(LinuxFamily::Other) | Os::Unknown => {
                    vec!["pipx install yt-dlp  # or: pip install --user yt-dlp".into()]
                }
                Os::Windows => vec!["winget install yt-dlp.yt-dlp".into()],
            };
            out.push(
                "alternatively, install `uv` (https://docs.astral.sh/uv/) and the daemon will fall back to `uvx yt-dlp`"
                    .into(),
            );
            out
        }
        "ffmpeg" => match os {
            Os::Macos => vec!["brew install ffmpeg".into()],
            Os::Linux(LinuxFamily::Debian) => vec!["apt install ffmpeg".into()],
            Os::Linux(LinuxFamily::Fedora) => vec!["dnf install ffmpeg".into()],
            Os::Linux(LinuxFamily::Arch) => vec!["pacman -S ffmpeg".into()],
            Os::Linux(LinuxFamily::Alpine) => vec!["apk add ffmpeg".into()],
            Os::Linux(LinuxFamily::Other) | Os::Unknown => {
                vec!["install ffmpeg via your package manager".into()]
            }
            Os::Windows => vec!["winget install Gyan.FFmpeg".into()],
        },
        "claude" => vec![
            "Install the Claude CLI: https://docs.anthropic.com/en/docs/claude-code".into(),
            "  macOS/Linux: npm install -g @anthropic-ai/claude-code".into(),
            "  then: claude login  (opens browser for Anthropic account auth)".into(),
            "Without `claude`, atom extraction is unavailable; molecules park at `triaged`.".into(),
            "Opt out of enrichment entirely: THOUGHTS_ENRICH=0".into(),
        ],
        "gemini-key" => {
            let key_path = crate::gemini_key_path();
            vec![
                "Run `t auth-all` for guided setup (opens AI Studio, validates key, saves restricted key).".into(),
                "  OR manually:".into(),
                "    1. Create a free key at: https://aistudio.google.com/app/apikey".into(),
                "    2. RESTRICT it to 'Generative Language API' only (API restrictions tab).".into(),
                format!("    3. Save the key to: {}", key_path.display()),
                format!("       (file must be readable, mode 0600 recommended)"),
                "Without the key, Gemini primary embeddings are skipped; dual-embedding falls back".into(),
                "  to the local fastembed secondary (bge-small-en-v1.5) for queries and linking.".into(),
                "  Gemini vectors are backfilled automatically once the key file exists.".into(),
                "Opt out of enrichment entirely: THOUGHTS_ENRICH=0".into(),
                "NOTE: building this project requires the protobuf compiler:".into(),
                "  apt install protobuf-compiler   # Debian/Ubuntu".into(),
                "  brew install protobuf           # macOS".into(),
            ]
        },
        "gdrive-mcp" => {
            let node_install = match os {
                Os::Macos => "brew install node",
                Os::Linux(LinuxFamily::Debian) => "apt install nodejs npm  # or use nvm",
                Os::Linux(LinuxFamily::Fedora) => "dnf install nodejs npm",
                Os::Linux(LinuxFamily::Arch) => "pacman -S nodejs npm",
                Os::Linux(LinuxFamily::Alpine) => "apk add nodejs npm",
                Os::Linux(LinuxFamily::Other) | Os::Unknown => "install Node.js (provides npx)",
                Os::Windows => "winget install OpenJS.NodeJS",
            };
            let keys = crate::gdrive_oauth_keys_path();
            vec![
                format!("{node_install}  # for `npx`"),
                "OAuth client JSON: create at https://console.cloud.google.com/apis/credentials".into(),
                "  → Desktop app credentials + enable Drive API; download and save as:".into(),
                format!("       {}", keys.display()),
                "first-time auth: `t auth-all`  (or `npx -y @modelcontextprotocol/server-gdrive auth`)".into(),
                "the daemon attempts MCP by default; auth failure silently falls back to public-export.".into(),
                "opt out: THOUGHTS_MCP_GDRIVE=0  (forces the public-export path)".into(),
                "swap servers: THOUGHTS_MCP_GDRIVE_CMD=\"<command and args>\"".into(),
                "NOTE: @modelcontextprotocol/server-gdrive is deprecated upstream. Integration uses".into(),
                "the standard MCP resources API (gdrive:///<file_id>), so any compatible server works.".into(),
            ]
        }
        _ => vec![],
    }
}

/// One-line summary suitable for the daemon's startup banner.
/// Format: `gh ✓(authed) | yt-dlp ✓(direct) | ffmpeg ✗(missing)`
pub fn startup_summary(prereqs: &[Prereq]) -> String {
    prereqs
        .iter()
        .map(|p| {
            let suffix = match &p.status {
                PrereqStatus::Present => p
                    .note
                    .as_deref()
                    .map(|n| format!("({n})"))
                    .unwrap_or_default(),
                PrereqStatus::Missing => "(missing)".into(),
                PrereqStatus::Problem(s) => format!("(! {s})"),
            };
            format!("{} {}{}", p.name, p.status.glyph(), suffix)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

// ----- Platform-aware browser opener ---------------------------------------

/// Open a URL in the user's default browser, using the platform-appropriate
/// command. Falls back to printing the URL when no opener is known or the
/// spawn fails -- worst case the user copies and pastes.
///
/// WSL is detected separately from plain Linux because xdg-open in WSL
/// either doesn't exist or tries to open a non-existent Linux GUI. We
/// prefer `wslview` (provided by wslu) and fall back to `cmd.exe /c start`
/// for environments without it.
pub fn open_url(url: &str) -> bool {
    use std::process::{Command, Stdio};
    let attempts: Vec<(&str, Vec<&str>)> = match detect_browser_platform() {
        BrowserPlatform::Macos => vec![("open", vec![url])],
        BrowserPlatform::Windows => vec![("cmd", vec!["/c", "start", "", url])],
        BrowserPlatform::Wsl => vec![
            ("wslview", vec![url]),
            ("cmd.exe", vec!["/c", "start", "", url]),
        ],
        BrowserPlatform::Linux => vec![("xdg-open", vec![url])],
        BrowserPlatform::Unknown => vec![],
    };
    for (program, args) in attempts {
        // Detach the opener's stdio. On WSL, spawning cmd.exe/wslview with
        // inherited handles makes the interop call block until the Windows
        // side finishes launching the browser (tab appears "after a long
        // wait") and ties up the controlling terminal, wedging the next
        // stdin read. Null stdio makes the launch truly fire-and-forget.
        match Command::new(program)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(_) => return true,
            Err(_) => continue,
        }
    }
    eprintln!("(no browser opener available -- open this URL manually: {url})");
    false
}

#[derive(Debug, Clone, Copy)]
pub enum BrowserPlatform {
    Macos,
    Linux,
    Wsl,
    Windows,
    Unknown,
}

pub fn detect_browser_platform() -> BrowserPlatform {
    if cfg!(target_os = "macos") {
        return BrowserPlatform::Macos;
    }
    if cfg!(target_os = "windows") {
        return BrowserPlatform::Windows;
    }
    if cfg!(target_os = "linux") {
        if is_wsl() {
            return BrowserPlatform::Wsl;
        }
        return BrowserPlatform::Linux;
    }
    BrowserPlatform::Unknown
}

fn is_wsl() -> bool {
    if std::env::var("WSL_INTEROP").is_ok() || std::env::var("WSL_DISTRO_NAME").is_ok() {
        return true;
    }
    std::fs::read_to_string("/proc/version")
        .map(|s| {
            let lc = s.to_ascii_lowercase();
            lc.contains("microsoft") || lc.contains("wsl")
        })
        .unwrap_or(false)
}

// ----- Unit tests ----------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // install_suggestions: claude --------------------------------------------

    #[test]
    fn claude_suggestions_are_non_empty_on_all_os_variants() {
        let oses = [
            Os::Macos,
            Os::Linux(LinuxFamily::Debian),
            Os::Linux(LinuxFamily::Fedora),
            Os::Linux(LinuxFamily::Arch),
            Os::Linux(LinuxFamily::Alpine),
            Os::Linux(LinuxFamily::Other),
            Os::Windows,
            Os::Unknown,
        ];
        for os in oses {
            let suggestions = install_suggestions("claude", os);
            assert!(
                !suggestions.is_empty(),
                "expected suggestions for claude on {:?}",
                os
            );
        }
    }

    #[test]
    fn claude_suggestions_mention_login() {
        let suggestions = install_suggestions("claude", Os::Macos);
        let all = suggestions.join(" ");
        assert!(
            all.contains("login"),
            "expected 'login' guidance in claude suggestions: {all}"
        );
    }

    #[test]
    fn claude_suggestions_mention_enrich_opt_out() {
        let suggestions = install_suggestions("claude", Os::Macos);
        let all = suggestions.join(" ");
        assert!(
            all.contains("THOUGHTS_ENRICH"),
            "expected THOUGHTS_ENRICH opt-out mention in claude suggestions: {all}"
        );
    }

    // install_suggestions: gemini-key ----------------------------------------

    #[test]
    fn gemini_key_suggestions_are_non_empty_on_all_os_variants() {
        let oses = [
            Os::Macos,
            Os::Linux(LinuxFamily::Debian),
            Os::Linux(LinuxFamily::Other),
            Os::Windows,
            Os::Unknown,
        ];
        for os in oses {
            let suggestions = install_suggestions("gemini-key", os);
            assert!(
                !suggestions.is_empty(),
                "expected suggestions for gemini-key on {:?}",
                os
            );
        }
    }

    #[test]
    fn gemini_key_suggestions_mention_aistudio() {
        let suggestions = install_suggestions("gemini-key", Os::Macos);
        let all = suggestions.join(" ");
        assert!(
            all.contains("aistudio.google.com"),
            "expected AI Studio URL in gemini-key suggestions: {all}"
        );
    }

    #[test]
    fn gemini_key_suggestions_mention_fastembed_fallback() {
        let suggestions = install_suggestions("gemini-key", Os::Macos);
        let all = suggestions.join(" ");
        assert!(
            all.contains("fastembed"),
            "expected fastembed fallback mention in gemini-key suggestions: {all}"
        );
    }

    #[test]
    fn gemini_key_suggestions_mention_protoc() {
        let suggestions = install_suggestions("gemini-key", Os::Macos);
        let all = suggestions.join(" ");
        assert!(
            all.contains("protobuf"),
            "expected protobuf compiler note in gemini-key suggestions: {all}"
        );
    }

    // gemini_key_present -----------------------------------------------------
    // gemini_key_present() now reads $THOUGHTS_DIR/.gemini-key (no env vars).
    // Tests use a tempdir override via THOUGHTS_DIR.

    // These use gemini_key_present_at against a tempdir path — no THOUGHTS_DIR
    // env mutation, so they're safe under parallel test execution.
    #[test]
    fn gemini_key_absent_when_file_missing() {
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key"); // does not exist
        assert!(!gemini_key_present_at(&key_path), "false when key file does not exist");
    }

    #[test]
    fn gemini_key_present_when_file_has_content() {
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key");
        std::fs::write(&key_path, "AIza_test_key").unwrap();
        assert!(gemini_key_present_at(&key_path), "true when key file has content");
    }

    #[test]
    fn gemini_key_absent_when_file_is_blank() {
        let tmp = tempfile::TempDir::new().unwrap();
        let key_path = tmp.path().join(".gemini-key");
        std::fs::write(&key_path, "  \n").unwrap();
        assert!(!gemini_key_present_at(&key_path), "false when key file is blank");
    }

    // check_all cardinality --------------------------------------------------

    #[test]
    fn check_all_includes_claude_and_gemini_entries() {
        let prereqs = check_all();
        let names: Vec<_> = prereqs.iter().map(|p| p.name).collect();
        assert!(
            names.contains(&"claude"),
            "check_all should include 'claude' prereq; got: {names:?}"
        );
        assert!(
            names.contains(&"gemini-key"),
            "check_all should include 'gemini-key' prereq; got: {names:?}"
        );
    }

    // check_claude_cli -------------------------------------------------------

    #[test]
    fn claude_prereq_has_correct_purpose() {
        let p = check_claude_cli();
        assert_eq!(p.name, "claude");
        assert!(
            p.purpose.contains("atom"),
            "purpose should mention atom extraction: {}",
            p.purpose
        );
    }

    // check_gemini_key -------------------------------------------------------

    #[test]
    fn gemini_prereq_has_correct_purpose() {
        let p = check_gemini_key();
        assert_eq!(p.name, "gemini-key");
        assert!(
            p.purpose.contains("Gemini"),
            "purpose should mention Gemini: {}",
            p.purpose
        );
    }

    #[test]
    fn gemini_prereq_missing_has_fallback_note() {
        // Pure: build the "missing" prereq directly, no env / no file.
        let p = gemini_prereq(false, std::path::Path::new("/nonexistent/.gemini-key"));
        assert!(matches!(p.status, PrereqStatus::Missing));
        let note = p.note.unwrap_or_default();
        assert!(
            note.contains("fastembed") || note.contains("fallback"),
            "missing gemini-key note should mention fallback: {note}"
        );
    }
}

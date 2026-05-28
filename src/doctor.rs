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
/// startup since it requires actually talking to the server).
pub fn check_all() -> Vec<Prereq> {
    vec![
        check_gh(),
        check_yt_dlp(),
        check_ffmpeg(),
        check_gdrive_mcp(),
    ]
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
    use std::process::Command;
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
        match Command::new(program).args(&args).spawn() {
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

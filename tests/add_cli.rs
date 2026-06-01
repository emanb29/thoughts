//! Characterization tests for `t add`'s bare-word capture.
//!
//! `t add my thought like this` is equivalent to `t add 'my thought like
//! this'` because clap collects the bare positional words and we re-join
//! them with single spaces (see `join_target` in `main.rs`).
//!
//! The crucial consequence: dropping the quotes means the **shell** parses
//! the thought before `t` ever runs. These tests pin down exactly what the
//! shell does to common metacharacters, so the footguns are documented and
//! regressions are caught. They invoke the real binary through `bash -c`
//! with the same word-splitting/expansion an interactive shell performs.
//!
//! Behaviors intentionally NOT executed here (documented for completeness):
//!   - Backtick `` `cmd` `` and `$(cmd)` run a command — code execution.
//!   - `;` `&` `|` `>` `<` split/redirect the command entirely.
//!   - `!` history expansion is INTERACTIVE-only; it does not fire under
//!     `bash -c`, but WILL rewrite `wow!!` / `bug !foo` in an interactive
//!     prompt.
//!   - zsh differs in two notable ways: an unmatched glob (`*.nope`) is a
//!     hard "no matches found" error (bash passes it through literally),
//!     and `#` comments are off by default at an interactive zsh prompt
//!     unless INTERACTIVE_COMMENTS is set.

use std::path::PathBuf;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_t");

/// Fresh, unique temp dir for one test's `THOUGHTS_DIR`.
///
/// Returns the `TempDir` handle — the caller **must** bind it to a local
/// variable for the duration of the test, or the directory is deleted
/// immediately when the `TempDir` drops.
fn fresh_thoughts_dir() -> tempfile::TempDir {
    tempfile::TempDir::new().expect("create temp thoughts dir")
}

/// Run `t add <fragment>` *through bash* (so the shell expands it exactly
/// as the user's interactive shell would), with an optional working
/// directory for glob tests. Returns the body of the single molecule that
/// got written.
fn capture_body(fragment: &str, cwd: Option<&std::path::Path>) -> String {
    let root = fresh_thoughts_dir();
    // Single-quote the binary path (it never contains a single quote) so a
    // path with spaces wouldn't split; the fragment is intentionally left
    // unquoted so the shell processes it.
    let script = format!("'{BIN}' add {fragment}");
    let mut cmd = Command::new("bash");
    cmd.arg("-c").arg(&script).env("THOUGHTS_DIR", root.path());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().expect("spawn bash");
    assert!(
        out.status.success(),
        "`bash -c {script:?}` failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    read_only_body(root.path())
}

/// Return the path of the single `.md` file under `<root>/inbox`, asserting
/// there is exactly one.
fn read_only_path(root: &std::path::Path) -> PathBuf {
    let inbox = root.join("inbox");
    let mut files: Vec<_> = std::fs::read_dir(&inbox)
        .expect("read inbox")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    assert_eq!(files.len(), 1, "expected exactly one molecule in {inbox:?}");
    files.remove(0)
}

/// Read the single `.md` molecule under `<root>/inbox` and return its body
/// (everything after the YAML frontmatter), trimmed.
fn read_only_body(root: &std::path::Path) -> String {
    let inbox = root.join("inbox");
    let mut files: Vec<_> = std::fs::read_dir(&inbox)
        .expect("read inbox")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    assert_eq!(files.len(), 1, "expected exactly one molecule in {inbox:?}");
    let content = std::fs::read_to_string(files.remove(0)).expect("read molecule");
    // Format: "---\n<yaml>---\n\n<body>\n". Split on the frontmatter fence;
    // the body is the third chunk.
    let parts: Vec<&str> = content.splitn(3, "---\n").collect();
    assert_eq!(parts.len(), 3, "molecule missing frontmatter fences:\n{content}");
    parts[2].trim().to_string()
}

#[test]
fn bare_words_join_into_one_thought() {
    assert_eq!(capture_body("my thought like this", None), "my thought like this");
}

#[test]
fn bare_and_quoted_forms_are_identical() {
    let bare = capture_body("my thought like this", None);
    let quoted = capture_body("'my thought like this'", None);
    assert_eq!(bare, quoted);
}

#[test]
fn runs_of_whitespace_collapse_to_one_space() {
    // The shell word-splits on runs of whitespace; we re-join with single
    // spaces, so the original spacing/tabs are not preserved.
    assert_eq!(capture_body("my    thought\tlike  this", None), "my thought like this");
}

#[test]
fn brace_expansion_multiplies_words() {
    assert_eq!(capture_body("pick {a,b,c} one", None), "pick a b c one");
}

#[test]
fn unset_dollar_var_silently_vanishes() {
    // `$5` (and any unset var) expands to nothing and, being unquoted,
    // produces NO word -- so the surrounding text closes up. This is the
    // most dangerous footgun: silent loss with no error.
    assert_eq!(capture_body("the cost is $5 today", None), "the cost is today");
}

#[test]
fn set_dollar_var_expands_to_its_value() {
    let home = std::env::var("HOME").expect("HOME set in test env");
    let body = capture_body("my home is $HOME ok", None);
    assert_eq!(body, format!("my home is {home} ok"));
    assert!(!body.contains("$HOME"));
}

#[test]
fn tilde_expands_to_home() {
    let home = std::env::var("HOME").expect("HOME set in test env");
    let body = capture_body("see ~/notes today", None);
    assert_eq!(body, format!("see {home}/notes today"));
}

#[test]
fn hash_starts_a_comment_and_drops_the_rest() {
    // Non-interactive bash treats `#` at a word boundary as a comment, so
    // everything from `#` onward is discarded before `t` sees it.
    assert_eq!(capture_body("note about thing #5 is wrong", None), "note about thing");
}

#[test]
fn unmatched_glob_passes_through_literally_in_bash() {
    // bash (nullglob off) leaves an unmatched glob as the literal text.
    // NOTE: zsh would instead abort with "no matches found".
    let dir = fresh_thoughts_dir(); // empty dir -> nothing for the glob to match
    assert_eq!(capture_body("nothing here *.nopezzz end", Some(dir.path())), "nothing here *.nopezzz end");
}

#[test]
fn matching_glob_expands_to_filenames() {
    // When the glob DOES match files in the shell's cwd, those filenames
    // replace the pattern -- so your "thought" becomes a directory listing.
    let dir = fresh_thoughts_dir();
    std::fs::write(dir.path().join("alpha.glob"), "").unwrap();
    std::fs::write(dir.path().join("beta.glob"), "").unwrap();
    assert_eq!(capture_body("files *.glob here", Some(dir.path())), "files alpha.glob beta.glob here");
}

#[test]
fn molecule_filename_is_26char_ulid_dot_md() {
    // Arrange: write one molecule via `t add`.
    let root = fresh_thoughts_dir();
    let out = Command::new(BIN)
        .args(["add", "filename format test"])
        .env("THOUGHTS_DIR", root.path())
        .output()
        .expect("spawn t add");
    assert!(
        out.status.success(),
        "`t add` failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Act: retrieve the written file path.
    let path = read_only_path(root.path());

    // Assert extension is exactly "md".
    assert_eq!(
        path.extension().and_then(|e| e.to_str()),
        Some("md"),
        "expected .md extension, got {:?}",
        path.extension()
    );

    // Assert stem is exactly 26 ASCII alphanumeric characters (ULID encoding).
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("file stem is valid UTF-8");
    assert_eq!(
        stem.len(),
        26,
        "expected 26-char ULID stem, got {:?} (len {})",
        stem,
        stem.len()
    );
    assert!(
        stem.chars().all(|c| c.is_ascii_alphanumeric()),
        "ULID stem must be ASCII alphanumeric, got {:?}",
        stem
    );

    // Assert the printed path on stdout also ends with the same "<stem>.md".
    let printed = String::from_utf8_lossy(&out.stdout);
    let printed = printed.trim();
    assert!(
        printed.ends_with(&format!("{stem}.md")),
        "`t add` stdout should end with `{stem}.md`, got {printed:?}"
    );
}

// ---------------------------------------------------------------------------
// Direct-binary captures (no shell). These exercise frontmatter contents,
// source detection, flags, stdin, and the blob store — invoking `t` via
// Command::new(BIN) so shell expansion is irrelevant.
// ---------------------------------------------------------------------------

/// Run `t add <args>` directly (no shell), optionally feeding stdin, and
/// assert success. Returns the written molecule's full file content.
fn run_add(args: &[&str], stdin: Option<&str>) -> String {
    use std::io::Write;
    use std::process::Stdio;
    let root = fresh_thoughts_dir();
    let mut cmd = Command::new(BIN);
    cmd.arg("add").args(args).env("THOUGHTS_DIR", root.path());
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    }
    cmd.stdout(Stdio::null());
    let mut child = cmd.spawn().expect("spawn t add");
    if let Some(text) = stdin {
        child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    }
    let status = child.wait().expect("wait t add");
    assert!(status.success(), "`t add {args:?}` failed");
    std::fs::read_to_string(read_only_path(root.path())).expect("read molecule")
}

/// Pull a single-line scalar frontmatter field (e.g. `source: url`).
fn meta_field<'a>(content: &'a str, key: &str) -> Option<&'a str> {
    let fm = content.split("---\n").nth(1)?;
    for line in fm.lines() {
        if let Some(rest) = line.strip_prefix(&format!("{key}: ")) {
            return Some(rest.trim());
        }
    }
    None
}

fn body_of(content: &str) -> &str {
    content.splitn(3, "---\n").nth(2).unwrap_or("").trim()
}

#[test]
fn fresh_text_molecule_has_expected_frontmatter() {
    // Design decision: a manual capture is source=manual, state=raw,
    // content_type=text, tags=[], with no blob/origin.
    let c = run_add(&["just a plain thought"], None);
    assert_eq!(meta_field(&c, "source"), Some("manual"));
    assert_eq!(meta_field(&c, "state"), Some("raw"));
    assert_eq!(meta_field(&c, "content_type"), Some("text"));
    assert_eq!(meta_field(&c, "tags"), Some("[]"));
    assert!(!c.contains("\nblob:"), "no blob for text capture:\n{c}");
    assert!(!c.contains("\norigin:"), "no origin for text capture:\n{c}");
    assert_eq!(body_of(&c), "just a plain thought");
    // captured_at is RFC3339 UTC whole seconds.
    let ts = meta_field(&c, "captured_at").unwrap();
    assert!(ts.ends_with('Z') && !ts.contains('.'), "captured_at: {ts}");
}

#[test]
fn url_argument_auto_detects_url_source() {
    // Design decision: an http(s) positional is auto-classified source=url,
    // the origin is set to the URL, and the blob write is deferred to the
    // daemon (state stays raw, no blob yet).
    let c = run_add(&["https://example.com/page"], None);
    assert_eq!(meta_field(&c, "source"), Some("url"));
    assert_eq!(meta_field(&c, "origin"), Some("https://example.com/page"));
    assert_eq!(meta_field(&c, "state"), Some("raw"));
    assert!(!c.contains("\nblob:"), "url blob is deferred to triage:\n{c}");
}

#[test]
fn note_flag_becomes_body_for_url_capture() {
    // Design decision: --note supplies the molecule body for url/file captures.
    let c = run_add(&["--note", "why this matters", "https://example.com"], None);
    assert_eq!(meta_field(&c, "source"), Some("url"));
    assert_eq!(body_of(&c), "why this matters");
}

#[test]
fn explicit_source_flag_is_respected() {
    // Design decision: --source overrides auto-detection.
    let c = run_add(&["--source", "clipboard", "pasted text"], None);
    assert_eq!(meta_field(&c, "source"), Some("clipboard"));
    assert_eq!(body_of(&c), "pasted text");
}

#[test]
fn no_args_reads_thought_from_stdin() {
    // Design decision: `t add` with no positional reads the thought from stdin.
    let c = run_add(&[], Some("a thought piped in\n"));
    assert_eq!(meta_field(&c, "source"), Some("manual"));
    assert_eq!(body_of(&c), "a thought piped in");
}

#[test]
fn file_capture_writes_blob_and_dedups() {
    // Design decision: --source file hashes the file into universe/blobs/
    // <sha256> synchronously at capture time, and identical content dedups
    // to a single blob.
    let root = fresh_thoughts_dir();
    let src = root.path().join("payload.txt");
    std::fs::write(&src, b"blob contents").unwrap();

    let run = || {
        let status = Command::new(BIN)
            .args(["add", "--source", "file"])
            .arg(&src)
            .env("THOUGHTS_DIR", root.path())
            .stdout(std::process::Stdio::null())
            .status()
            .expect("spawn t add");
        assert!(status.success());
    };
    run();
    run(); // same content again

    let blobs = root.path().join("universe").join("blobs");
    let count = std::fs::read_dir(&blobs).expect("blobs dir exists").count();
    assert_eq!(count, 1, "identical file content must dedup to one blob");

    // Two molecules were captured but both reference the one blob.
    let molecules = std::fs::read_dir(root.path().join("inbox")).unwrap().count();
    assert_eq!(molecules, 2, "two captures -> two molecules");
}

// ---------------------------------------------------------------------------
// Subcommand-level behavior: ls, doctor, help.
// ---------------------------------------------------------------------------

#[test]
fn ls_with_no_molecules_exits_zero() {
    // Design decision: an empty universe is not an error.
    let root = fresh_thoughts_dir();
    let status = Command::new(BIN)
        .arg("ls")
        .env("THOUGHTS_DIR", root.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("spawn t ls");
    assert!(status.success());
}

#[test]
fn ls_lists_a_captured_molecule_id() {
    let root = fresh_thoughts_dir();
    Command::new(BIN)
        .args(["add", "findable thought"])
        .env("THOUGHTS_DIR", root.path())
        .stdout(std::process::Stdio::null())
        .status()
        .unwrap();
    let stem = read_only_path(root.path())
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap()
        .to_string();
    let out = Command::new(BIN)
        .arg("ls")
        .env("THOUGHTS_DIR", root.path())
        .output()
        .expect("spawn t ls");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&stem), "ls should list the molecule id {stem}:\n{stdout}");
}

#[test]
fn ls_prefix_with_no_match_exits_nonzero() {
    // Design decision: an explicit prefix filter that matches nothing is an
    // error (distinct from an empty universe).
    let root = fresh_thoughts_dir();
    Command::new(BIN)
        .args(["add", "some thought"])
        .env("THOUGHTS_DIR", root.path())
        .stdout(std::process::Stdio::null())
        .status()
        .unwrap();
    let status = Command::new(BIN)
        .args(["ls", "ZZZZZZ"]) // ULIDs never start with this prefix in practice
        .env("THOUGHTS_DIR", root.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("spawn t ls");
    assert!(!status.success(), "no-match prefix should exit nonzero");
}

#[test]
fn doctor_exits_zero_even_with_missing_tools() {
    // Design decision: `t doctor` reports status and install hints; it is
    // informational and never fails on missing optional tools.
    let status = Command::new(BIN)
        .arg("doctor")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("spawn t doctor");
    assert!(status.success());
}

#[test]
fn help_lists_the_auth_all_subcommand() {
    let out = Command::new(BIN).arg("help").output().expect("spawn t help");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("auth-all"), "help should list auth-all:\n{stdout}");
}


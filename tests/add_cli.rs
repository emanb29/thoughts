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
use std::sync::atomic::{AtomicU32, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_t");

static COUNTER: AtomicU32 = AtomicU32::new(0);

/// Fresh, unique temp dir for one test's `THOUGHTS_DIR`.
fn fresh_thoughts_dir() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "t-add-cli-{}-{}",
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).expect("create temp thoughts dir");
    dir
}

/// Run `t add <fragment>` *through bash* (so the shell expands it exactly
/// as the user's interactive shell would), with an optional working
/// directory for glob tests. Returns the body of the single molecule that
/// got written.
fn capture_body(fragment: &str, cwd: Option<&PathBuf>) -> String {
    let root = fresh_thoughts_dir();
    // Single-quote the binary path (it never contains a single quote) so a
    // path with spaces wouldn't split; the fragment is intentionally left
    // unquoted so the shell processes it.
    let script = format!("'{BIN}' add {fragment}");
    let mut cmd = Command::new("bash");
    cmd.arg("-c").arg(&script).env("THOUGHTS_DIR", &root);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().expect("spawn bash");
    assert!(
        out.status.success(),
        "`bash -c {script:?}` failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    read_only_body(&root)
}

/// Read the single `.md` molecule under `<root>/inbox` and return its body
/// (everything after the YAML frontmatter), trimmed.
fn read_only_body(root: &PathBuf) -> String {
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
    assert_eq!(capture_body("nothing here *.nopezzz end", Some(&dir)), "nothing here *.nopezzz end");
}

#[test]
fn matching_glob_expands_to_filenames() {
    // When the glob DOES match files in the shell's cwd, those filenames
    // replace the pattern -- so your "thought" becomes a directory listing.
    let dir = fresh_thoughts_dir();
    std::fs::write(dir.join("alpha.glob"), "").unwrap();
    std::fs::write(dir.join("beta.glob"), "").unwrap();
    assert_eq!(capture_body("files *.glob here", Some(&dir)), "files alpha.glob beta.glob here");
}

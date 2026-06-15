// ===========================================================================
// AtomExtractor trait + implementations (v1)
// ===========================================================================
//
// The extraction seam: every impl produces `Vec<AtomDraft>` from a molecule +
// its extraction blob. Downstream converts drafts to persisted `Atom` values
// by adding id, molecule_id, source_blob_sha, extractor, prompt_version,
// model, created_at.
//
// Pipeline: raw -> triaged -> atomized -> linked
// This module owns the triaged -> atomized step.
//
// Three implementations:
//   FakeExtractor       -- deterministic, no I/O (tests + THOUGHTS_ENRICH=0
//                          path when extraction is disabled)
//   ClaudeCliExtractor  -- spawns `claude -p --output-format json` as a
//                          subprocess (default production path)
//   AnthropicApiExtractor -- reqwest POST to the Messages API (alternative
//                            production path; reads ANTHROPIC_API_KEY from env)
//
// Heavy deps (lancedb, fastembed) are NOT touched here. This module has zero
// feature-gated code; default `cargo build` must stay green.
//
// Opt-out: `resolve_enrich_flag(flag)` returns false when `THOUGHTS_ENRICH`
// is set to an opt-out value. When false the daemon parks molecules at
// `triaged` and skips extraction entirely.

use crate::{Extraction, Kind, Molecule};

// ---------------------------------------------------------------------------
// Prompt versioning
// ---------------------------------------------------------------------------

/// Version token embedded in every atom's `prompt_version` field. Bump this
/// string whenever the extraction prompt changes incompatibly (different JSON
/// shape, different granularity contract, etc.) so that a rebuild can be
/// triggered selectively.
///
/// Format: `"v<N>"` where N is a monotonically increasing integer.
pub const PROMPT_VERSION: &str = "v2";

// ---------------------------------------------------------------------------
// AtomDraft -- the LLM's output before we assign an id / timestamp
// ---------------------------------------------------------------------------

/// A candidate atom produced by an extractor before it is persisted.
///
/// The extractor supplies the knowledge content (`text`), the semantic kind
/// (`kind`), and suggested tags. The caller is responsible for assigning the
/// remaining `Atom` fields (id, molecule_id, source_blob_sha, extractor,
/// prompt_version, model, created_at, embedding_model).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomDraft {
    /// The fine-grained, resolved, self-contained claim text.
    pub text: String,
    /// Semantic kind. Defaults to `Claim` when the LLM omits it.
    pub kind: Kind,
    /// LLM-suggested tags (empty when the LLM produces none).
    pub tags: Vec<String>,
}

// ---------------------------------------------------------------------------
// AtomExtractor trait
// ---------------------------------------------------------------------------

/// Trait every extractor impl must satisfy.
///
/// # Contract
/// - Implementations are **pure with respect to the molecule state**: they
///   read the molecule + extraction blob and return drafts; they do NOT write
///   atoms to disk (the caller does that).
/// - Failures are reported as `eyre::Result::Err` and the caller reuses the
///   existing `unavailable` backoff machinery (same as triage failures).
/// - An empty `Vec` is a valid success (e.g. the blob has no extractable
///   claims). The caller should treat an empty result as "no atoms this run"
///   and leave the molecule at `triaged` for a later retry, or mark it
///   atomized with zero atoms.
pub trait AtomExtractor: Send + Sync {
    /// Extract fine-grained atom drafts from the molecule's `body` text and its
    /// optional `extraction` blob.
    ///
    /// `body` is the raw Markdown body of the molecule (everything after the
    /// YAML frontmatter). The extractor must NEVER use frontmatter/metadata
    /// fields (such as `source`, `origin`, or `tags`) as extraction input;
    /// those are provenance metadata, not the user's captured thought.
    ///
    /// `extraction` is `None` for plain-text captures (molecules with no blob).
    /// When present, the extraction's transcript/body/description/title takes
    /// precedence over `body` as the richest available text.
    ///
    /// When the best available text is empty or whitespace, implementations
    /// must return `Ok(vec![])` — never fabricate atoms from metadata.
    ///
    /// Returns a boxed future so the trait is dyn-compatible and can be used
    /// as a `Box<dyn AtomExtractor>` / `Arc<dyn AtomExtractor>` in the daemon.
    fn extract<'a>(
        &'a self,
        molecule: &'a Molecule,
        body: &'a str,
        extraction: Option<&'a Extraction>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<AtomDraft>>> + Send + 'a>>;

    /// Stable short name for this extractor implementation, embedded in each
    /// atom's `extractor` provenance field. Must be stable across rebuilds.
    fn extractor_name(&self) -> &'static str;

    /// The LLM model identifier used by this extractor, embedded in each
    /// atom's `model` provenance field.
    fn model_name(&self) -> String;
}

// ---------------------------------------------------------------------------
// FakeExtractor -- deterministic, no I/O
// ---------------------------------------------------------------------------

/// Deterministic extractor for tests and for the `THOUGHTS_ENRICH=0` path.
///
/// Algorithm: splits the best available text (extraction body > molecule body
/// > molecule source URL) into sentence-ish fragments on `.`, `!`, `?` and
/// > returns each non-empty fragment as a `Claim` atom. The output is fully
/// > determined by the input text, so tests can assert exact counts and content.
///
/// The `model` name reported in the atom metadata for FakeExtractor is
/// `"fake"`.
pub struct FakeExtractor;

impl AtomExtractor for FakeExtractor {
    fn extract<'a>(
        &'a self,
        _molecule: &'a Molecule,
        body: &'a str,
        extraction: Option<&'a Extraction>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<AtomDraft>>> + Send + 'a>> {
        let text = best_text_for_extraction(body, extraction);
        Box::pin(async move { Ok(fake_extract_text(&text)) })
    }

    fn extractor_name(&self) -> &'static str { "FakeExtractor" }
    fn model_name(&self) -> String { "fake".to_string() }
}

/// Pure inner function: split `text` into sentence-ish `AtomDraft`s.
/// Exported so it can be unit-tested independently of async.
///
/// Sentences are split on `. `, `! `, `? ` (with trailing space to avoid
/// splitting decimals or abbreviations mid-token). Each sentence is trimmed
/// and deduplicated; empty fragments are dropped.
pub fn fake_extract_text(text: &str) -> Vec<AtomDraft> {
    if text.trim().is_empty() {
        return vec![];
    }
    // Replace sentence-ending punctuation+space with a sentinel so we can split.
    let normalized = text
        .replace(". ", "\x00")
        .replace("! ", "\x00")
        .replace("? ", "\x00");
    let mut seen = std::collections::HashSet::new();
    normalized
        .split('\x00')
        .map(|s| s.trim().trim_end_matches(['.', '!', '?']).trim().to_string())
        .filter(|s| !s.is_empty() && seen.insert(s.clone()))
        .map(|text| AtomDraft {
            text,
            kind: Kind::Claim,
            tags: vec![],
        })
        .collect()
}

/// Choose the best text available for extraction.
///
/// Priority order (richest first):
/// 1. Extraction `transcript` (verbatim audio/video transcript)
/// 2. Extraction `body` (full article / document body)
/// 3. Extraction `description` (summary / abstract)
/// 4. Extraction `title` (title-only fallback within the extraction blob)
/// 5. The molecule `body` argument (the raw Markdown body of the captured thought)
///
/// If all of the above are empty or whitespace, returns an empty string.
/// Callers that receive an empty string MUST return `Ok(vec![])` — metadata
/// fields (source, origin, tags, etc.) must NEVER be fed to the extractor.
fn best_text_for_extraction(body: &str, extraction: Option<&Extraction>) -> String {
    if let Some(ext) = extraction {
        // Prefer transcript > body > description > title (richest first).
        if let Some(t) = &ext.transcript
            && !t.trim().is_empty() {
                return t.clone();
            }
        if let Some(b) = &ext.body
            && !b.trim().is_empty() {
                return b.clone();
            }
        if let Some(d) = &ext.description
            && !d.trim().is_empty() {
                return d.clone();
            }
        if let Some(title) = &ext.title
            && !title.trim().is_empty() {
                return title.clone();
            }
    }
    // Fallback: the molecule's own Markdown body (the captured thought text).
    // If this is also empty, callers must return zero atoms — never fabricate
    // from metadata.
    if !body.trim().is_empty() {
        return body.to_string();
    }
    String::new()
}

// ---------------------------------------------------------------------------
// ClaudeCliExtractor -- spawns `claude -p --output-format json`
// ---------------------------------------------------------------------------

/// Extractor that shells out to the `claude` CLI.
///
/// The model identifier used is `"claude-haiku-4-5"` by default (cheapest
/// Anthropic model, appropriate for the Tier-1 extraction budget). Override
/// via `ClaudeCliExtractor::with_model`.
pub struct ClaudeCliExtractor {
    /// Claude model to pass as `--model`. Defaults to `"claude-haiku-4-5"`.
    pub model: String,
}

impl Default for ClaudeCliExtractor {
    fn default() -> Self {
        Self {
            model: "claude-haiku-4-5".into(),
        }
    }
}

impl ClaudeCliExtractor {
    pub fn with_model(model: impl Into<String>) -> Self {
        Self { model: model.into() }
    }
}

impl AtomExtractor for ClaudeCliExtractor {
    fn extract<'a>(
        &'a self,
        _molecule: &'a Molecule,
        body: &'a str,
        extraction: Option<&'a Extraction>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<AtomDraft>>> + Send + 'a>> {
        let text = best_text_for_extraction(body, extraction);
        Box::pin(async move {
            use eyre::Context as _;
            if text.trim().is_empty() {
                return Ok(vec![]);
            }
            let argv = claude_cli_argv(&self.model, &text);
            let (program, args) = argv
                .split_first()
                .expect("claude_cli_argv always returns non-empty vec");
            let output = tokio::process::Command::new(program)
                .args(args)
                .output()
                .await
                .context("spawning claude CLI")?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                eyre::bail!("claude CLI exited {}: {stderr}", output.status);
            }
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            parse_claude_cli_response(&stdout).context("parsing claude CLI response")
        })
    }

    fn extractor_name(&self) -> &'static str { "claude_cli" }
    fn model_name(&self) -> String { self.model.clone() }
}

/// Build the argv (program + args) for the `claude` CLI extraction call.
///
/// Pure -- no I/O -- so the command shape is unit-testable without spawning.
/// The extraction prompt is embedded in the `--message` flag using
/// `PROMPT_VERSION` as a version sentinel in the system instructions.
pub fn claude_cli_argv(model: &str, content: &str) -> Vec<String> {
    let prompt = extraction_prompt(content);
    vec![
        "claude".into(),
        "-p".into(),
        "--output-format".into(),
        "json".into(),
        "--model".into(),
        model.into(),
        prompt,
    ]
}

/// Parse the JSON output from `claude -p --output-format json`.
///
/// The CLI returns a JSON object with a `result` field containing the
/// model's reply text. We expect the model to have returned a JSON array of
/// atom objects inside that text (possibly wrapped in a markdown code fence).
///
/// Pure -- no I/O -- so it is unit-testable on sample strings.
pub fn parse_claude_cli_response(stdout: &str) -> eyre::Result<Vec<AtomDraft>> {
    // The claude CLI `--output-format json` wraps the model reply in:
    // { "type": "result", "result": "<model text>", ... }
    let outer: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| eyre::eyre!("outer JSON parse: {e}\nraw:\n{stdout}"))?;
    let result_text = outer
        .get("result")
        .and_then(|v| v.as_str())
        .ok_or_else(|| eyre::eyre!("claude CLI response missing 'result' field:\n{stdout}"))?;
    parse_atom_json_array(result_text)
}

// ---------------------------------------------------------------------------
// AnthropicApiExtractor -- reqwest POST to the Messages API
// ---------------------------------------------------------------------------

/// Extractor that calls the Anthropic Messages API directly via reqwest.
///
/// Reads `ANTHROPIC_API_KEY` from the environment at extraction time.
/// Model defaults to `"claude-haiku-4-5"`.
pub struct AnthropicApiExtractor {
    pub model: String,
}

impl Default for AnthropicApiExtractor {
    fn default() -> Self {
        Self {
            model: "claude-haiku-4-5".into(),
        }
    }
}

impl AnthropicApiExtractor {
    pub fn with_model(model: impl Into<String>) -> Self {
        Self { model: model.into() }
    }
}

impl AtomExtractor for AnthropicApiExtractor {
    fn extract<'a>(
        &'a self,
        _molecule: &'a Molecule,
        body: &'a str,
        extraction: Option<&'a Extraction>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<AtomDraft>>> + Send + 'a>> {
        let text = best_text_for_extraction(body, extraction);
        Box::pin(async move {
            use eyre::Context as _;
            if text.trim().is_empty() {
                return Ok(vec![]);
            }
            let api_key = std::env::var("ANTHROPIC_API_KEY")
                .map_err(|_| eyre::eyre!("ANTHROPIC_API_KEY not set"))?;
            let body = build_anthropic_request(&self.model, &text);
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .context("building reqwest client")?;
            let resp = client
                .post("https://api.anthropic.com/v1/messages")
                .header("x-api-key", &api_key)
                .header("anthropic-version", "2023-06-01")
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body).context("serializing request")?)
                .send()
                .await
                .context("POST /v1/messages")?;
            let status = resp.status();
            let bytes = resp.bytes().await.context("reading response body")?;
            if !status.is_success() {
                let body_str = String::from_utf8_lossy(&bytes);
                eyre::bail!("Anthropic API {status}: {body_str}");
            }
            let response_text = parse_anthropic_response_text(&bytes)
                .context("extracting text from Anthropic response")?;
            parse_atom_json_array(&response_text).context("parsing atom JSON array")
        })
    }

    fn extractor_name(&self) -> &'static str { "anthropic_api" }
    fn model_name(&self) -> String { self.model.clone() }
}

/// Build the JSON request body for the Anthropic Messages API.
///
/// Pure -- no I/O -- so the request shape is unit-testable.
pub fn build_anthropic_request(model: &str, content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "max_tokens": 4096,
        "system": system_prompt(),
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ]
    })
}

/// Extract the assistant's text reply from an Anthropic Messages API response
/// body (raw bytes).
///
/// Pure -- no network -- so it is unit-testable on sample bytes.
pub fn parse_anthropic_response_text(body: &[u8]) -> eyre::Result<String> {
    let v: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| eyre::eyre!("API response JSON parse: {e}"))?;
    let text = v
        .get("content")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|block| block.get("text"))
        .and_then(|t| t.as_str())
        .ok_or_else(|| eyre::eyre!("unexpected Anthropic response shape:\n{v}"))?;
    Ok(text.to_string())
}

// ---------------------------------------------------------------------------
// Shared: prompt construction + atom JSON parsing
// ---------------------------------------------------------------------------

/// The system prompt used by both CLI and API extractors. Versioned by
/// `PROMPT_VERSION` so rebuilds are auditable.
fn system_prompt() -> String {
    format!(
        "You are a personal knowledge-extraction assistant (prompt_version={PROMPT_VERSION}). \
Your task: extract ONLY the user's own specific, novel, personal, or non-obvious claims, \
ideas, observations, questions, and insights from the provided text. \
Each extracted atom is ONE such item — a fine-grained, resolved, self-contained unit \
of the user's thought. Resolve all referents in each atom so it stands alone \
(replace pronouns and abbreviations with their referents).\n\
\n\
STRICT EXCLUSION RULE: Do NOT extract general knowledge, dictionary definitions, \
encyclopedia-style facts, or widely-known background information that the user did \
not personally originate or directly assert as their own view. If a sentence merely \
restates common knowledge without the user's own framing or commentary, skip it.\n\
\n\
If the text contains NO atoms that meet this bar, return an empty JSON array: []\n\
\n\
Return ONLY a JSON array of objects, each with these fields:\n\
  \"text\": string  (the atom, ≤ 2 sentences)\n\
  \"kind\": \"claim\" | \"quote\" | \"question\" | \"definition\"\n\
  \"tags\": [string, ...]  (1-5 concise topic tags, snake_case, lowercase)\n\
Do not wrap the JSON in a code fence. Output the raw JSON array only."
    )
}

/// Build the full extraction prompt string to pass as the user message (CLI)
/// or the `messages[0].content` (API).
fn extraction_prompt(content: &str) -> String {
    format!(
        "{}\n\nExtract atoms from the following content:\n\n{}",
        system_prompt(),
        content
    )
}

/// Parse a JSON array of atom objects from `text`, stripping any leading/
/// trailing markdown code fences the model may have emitted despite
/// instructions.
///
/// Expected shape per element:
/// ```json
/// { "text": "...", "kind": "claim", "tags": ["a", "b"] }
/// ```
/// Unknown fields are ignored. Missing `kind` defaults to `Claim`. Missing
/// `tags` defaults to `[]`.
///
/// Pure -- no I/O.
pub fn parse_atom_json_array(text: &str) -> eyre::Result<Vec<AtomDraft>> {
    let stripped = strip_code_fence(text.trim());
    let arr: serde_json::Value = serde_json::from_str(stripped)
        .map_err(|e| eyre::eyre!("atom JSON parse: {e}\nraw:\n{stripped}"))?;
    let items = arr
        .as_array()
        .ok_or_else(|| eyre::eyre!("expected JSON array, got: {arr}"))?;
    let mut drafts = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let text_val = item
            .get("text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| eyre::eyre!("atom[{i}] missing 'text' field"))?
            .trim()
            .to_string();
        if text_val.is_empty() {
            continue; // skip blank atoms rather than erroring
        }
        let kind = item
            .get("kind")
            .and_then(|v| v.as_str())
            .map(parse_kind_str)
            .unwrap_or(Kind::Claim);
        let tags = item
            .get("tags")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| t.as_str())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        drafts.push(AtomDraft { text: text_val, kind, tags });
    }
    Ok(drafts)
}

/// Strip a leading ` ```json ` / ` ``` ` fence and trailing ` ``` ` if present.
fn strip_code_fence(s: &str) -> &str {
    let s = if let Some(rest) = s.strip_prefix("```json") {
        rest.trim_start_matches('\n')
    } else if let Some(rest) = s.strip_prefix("```") {
        rest.trim_start_matches('\n')
    } else {
        return s;
    };
    // Strip trailing fence.
    if let Some(without) = s.rfind("```").map(|i| s[..i].trim_end()) {
        without
    } else {
        s
    }
}

fn parse_kind_str(s: &str) -> Kind {
    match s.to_ascii_lowercase().as_str() {
        "claim" => Kind::Claim,
        "quote" => Kind::Quote,
        "question" => Kind::Question,
        "definition" => Kind::Definition,
        _ => Kind::Claim, // unknown kinds default to Claim
    }
}

// ---------------------------------------------------------------------------
// THOUGHTS_ENRICH opt-out flag
// ---------------------------------------------------------------------------

/// Resolve whether LLM enrichment (triaged -> atomized) is enabled.
///
/// Returns `false` when `flag` matches an opt-out value (`"0"`, `"false"`,
/// `"no"`, `"off"`, case-insensitive). Returns `true` for any other value
/// (including empty string = unset).
///
/// Pure -- no env reading -- so the decision logic is unit-testable without
/// mutating process environment (mirror of `resolve_gdrive_mcp_cmd_from`).
pub fn resolve_enrich_flag(flag: &str) -> bool {
    !matches!(
        flag.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Read `THOUGHTS_ENRICH` from the environment and return whether enrichment
/// is enabled.
pub fn enrich_enabled() -> bool {
    let flag = std::env::var("THOUGHTS_ENRICH").unwrap_or_default();
    resolve_enrich_flag(&flag)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod extraction_tests {
    use super::*;
    use crate::{Extraction, Kind, Molecule};

    fn sample_molecule() -> Molecule {
        Molecule {
            id: "01TESTMOL0000000000000EXTR".into(),
            captured_at: "2026-05-28T00:00:00Z".into(),
            source: "url".into(),
            state: "triaged".into(),
            content_type: Some("article".into()),
            origin: Some("https://example.com/article".into()),
            blob: Some("deadbeef".into()),
            blob_json: None,
            original_name: None,
            tags: vec![],
            generated_tags: vec![],
            provider: None,
            attempts: None,
            last_error: None,
            last_attempt_at: None,
            first_attempt_at: None,
        }
    }

    fn sample_extraction(body: &str) -> Extraction {
        Extraction {
            schema_version: 1,
            source_url: "https://example.com/article".into(),
            extractor: "jina".into(),
            extractor_version: None,
            title: Some("Test Article".into()),
            author: None,
            published_at: None,
            content_type: None,
            language: None,
            duration_secs: None,
            description: None,
            body: Some(body.into()),
            transcript: None,
            labels: vec![],
            state: None,
            metrics: None,
            comments: vec![],
            thumbnail: None,
            attached: vec![],
            raw: None,
        }
    }

    // ---- FakeExtractor determinism ----------------------------------------
    // Design decision: FakeExtractor is deterministic: same input -> same output.
    // Tests must not rely on LLM or network so all pipeline tests use this impl.

    #[test]
    fn fake_extractor_is_deterministic() {
        let text = "Rust is fast. Rust is safe. Rust has a borrow checker.";
        let first = fake_extract_text(text);
        let second = fake_extract_text(text);
        assert_eq!(first, second, "FakeExtractor must be deterministic");
    }

    #[test]
    fn fake_extractor_splits_sentences() {
        let text = "Rust is fast. Python is expressive. Both are popular.";
        let drafts = fake_extract_text(text);
        assert!(drafts.len() >= 2, "expected multiple atoms from multi-sentence text");
        assert!(drafts.iter().all(|d| d.kind == Kind::Claim));
        assert!(drafts.iter().all(|d| d.tags.is_empty()));
    }

    #[test]
    fn fake_extractor_empty_input_produces_no_atoms() {
        assert!(fake_extract_text("").is_empty());
        assert!(fake_extract_text("   ").is_empty());
    }

    #[test]
    fn fake_extractor_deduplicates_identical_sentences() {
        let text = "Same claim. Same claim. Different claim.";
        let drafts = fake_extract_text(text);
        let texts: Vec<&str> = drafts.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(texts.iter().filter(|&&t| t == "Same claim").count(), 1, "dedup: {texts:?}");
    }

    #[tokio::test]
    async fn fake_extractor_uses_extraction_body() {
        let mol = sample_molecule();
        let ext = sample_extraction("Rust is memory safe. It uses a borrow checker.");
        let drafts = FakeExtractor.extract(&mol, "", Some(&ext)).await.unwrap();
        assert!(!drafts.is_empty());
        assert!(
            drafts.iter().any(|d| d.text.contains("Rust") || d.text.contains("borrow")),
            "expected extraction body to be used: {drafts:?}"
        );
    }

    #[tokio::test]
    async fn fake_extractor_uses_molecule_body_when_no_extraction() {
        let mol = sample_molecule();
        // Pass a real body; no extraction. Must extract from body, not metadata.
        let drafts = FakeExtractor
            .extract(&mol, "I believe concurrency is hard. Rust helps.", None)
            .await
            .unwrap();
        assert!(!drafts.is_empty(), "expected atoms from molecule body");
        assert!(
            drafts.iter().any(|d| d.text.contains("concurrency") || d.text.contains("Rust")),
            "atoms must come from the body, not metadata: {drafts:?}"
        );
    }

    #[tokio::test]
    async fn fake_extractor_empty_body_and_no_extraction_yields_zero_atoms() {
        let mol = sample_molecule();
        // Empty body + no extraction -> zero atoms (must NOT fall back to source/"manual").
        let drafts = FakeExtractor.extract(&mol, "", None).await.unwrap();
        assert!(
            drafts.is_empty(),
            "empty body + no extraction must yield zero atoms, got: {drafts:?}"
        );
    }

    #[tokio::test]
    async fn fake_extractor_whitespace_body_yields_zero_atoms() {
        let mol = sample_molecule();
        let drafts = FakeExtractor.extract(&mol, "   \n\t  ", None).await.unwrap();
        assert!(
            drafts.is_empty(),
            "whitespace-only body must yield zero atoms, got: {drafts:?}"
        );
    }

    // ---- claude CLI argv builder ------------------------------------------
    // Design decision: `claude -p --output-format json --model <m> <prompt>`
    // The prompt contains the PROMPT_VERSION sentinel and the content.

    #[test]
    fn claude_cli_argv_shape() {
        let argv = claude_cli_argv("claude-haiku-4-5", "some content");
        assert_eq!(argv[0], "claude");
        assert!(argv.contains(&"-p".to_string()), "must pass -p (print mode)");
        assert!(argv.contains(&"--output-format".to_string()));
        assert!(argv.contains(&"json".to_string()), "output format must be json");
        assert!(argv.contains(&"--model".to_string()));
        assert!(argv.contains(&"claude-haiku-4-5".to_string()));
    }

    #[test]
    fn claude_cli_argv_last_arg_is_prompt_containing_content() {
        let content = "unique-sentinel-text-xyzzy";
        let argv = claude_cli_argv("claude-haiku-4-5", content);
        let last = argv.last().expect("non-empty argv");
        assert!(
            last.contains(content),
            "last arg (prompt) must contain the content: {last}"
        );
    }

    #[test]
    fn claude_cli_argv_prompt_contains_prompt_version() {
        let argv = claude_cli_argv("claude-haiku-4-5", "text");
        let last = argv.last().unwrap();
        assert!(
            last.contains(PROMPT_VERSION),
            "prompt must embed PROMPT_VERSION={PROMPT_VERSION}: {last}"
        );
    }

    // ---- claude CLI response parser ----------------------------------------
    // Design decision: the CLI wraps the model reply in
    // {"type":"result","result":"<model text>",...}. The model text is itself
    // a JSON array of atom objects.

    #[test]
    fn parse_claude_cli_response_extracts_atoms() {
        let model_output = r#"[{"text":"Rust is memory safe.","kind":"claim","tags":["rust","safety"]},{"text":"What is the borrow checker?","kind":"question","tags":["rust"]}]"#;
        let cli_json = serde_json::json!({
            "type": "result",
            "result": model_output,
            "session_id": "ses_abc",
            "cost_usd": 0.001
        });
        let stdout = serde_json::to_string(&cli_json).unwrap();
        let drafts = parse_claude_cli_response(&stdout).unwrap();
        assert_eq!(drafts.len(), 2);
        assert_eq!(drafts[0].text, "Rust is memory safe.");
        assert_eq!(drafts[0].kind, Kind::Claim);
        assert_eq!(drafts[0].tags, vec!["rust", "safety"]);
        assert_eq!(drafts[1].kind, Kind::Question);
    }

    #[test]
    fn parse_claude_cli_response_missing_result_field_errors() {
        let bad = r#"{"type":"error","message":"oops"}"#;
        assert!(parse_claude_cli_response(bad).is_err());
    }

    // ---- Anthropic API request builder ------------------------------------

    #[test]
    fn build_anthropic_request_shape() {
        let body = build_anthropic_request("claude-haiku-4-5", "test content");
        assert_eq!(body["model"], "claude-haiku-4-5");
        assert!(body["max_tokens"].as_u64().unwrap() > 0);
        assert!(!body["system"].as_str().unwrap_or("").is_empty(), "system prompt must be set");
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "test content");
    }

    #[test]
    fn build_anthropic_request_system_contains_prompt_version() {
        let body = build_anthropic_request("claude-haiku-4-5", "text");
        let system = body["system"].as_str().unwrap();
        assert!(
            system.contains(PROMPT_VERSION),
            "system prompt must embed PROMPT_VERSION={PROMPT_VERSION}: {system}"
        );
    }

    // ---- Anthropic API response parser ------------------------------------

    #[test]
    fn parse_anthropic_response_text_extracts_content_block() {
        let model_text = r#"[{"text":"claim one","kind":"claim","tags":[]}]"#;
        let api_resp = serde_json::json!({
            "id": "msg_abc",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": model_text}],
            "model": "claude-haiku-4-5",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 20}
        });
        let bytes = serde_json::to_vec(&api_resp).unwrap();
        let text = parse_anthropic_response_text(&bytes).unwrap();
        assert_eq!(text, model_text);
    }

    #[test]
    fn parse_anthropic_response_text_errors_on_bad_shape() {
        let bad = br#"{"id":"x","type":"error"}"#;
        assert!(parse_anthropic_response_text(bad).is_err());
    }

    // ---- atom JSON array parser -------------------------------------------
    // Design decision: the parser handles optional `kind`/`tags`, strips
    // markdown code fences, skips blank text entries, and maps unknown kinds
    // to Claim.

    #[test]
    fn parse_atom_json_array_all_kinds() {
        let json = r#"[
            {"text":"A claim.","kind":"claim","tags":["t1"]},
            {"text":"A quote.","kind":"quote","tags":[]},
            {"text":"A question?","kind":"question","tags":["q"]},
            {"text":"A definition.","kind":"definition","tags":[]}
        ]"#;
        let drafts = parse_atom_json_array(json).unwrap();
        assert_eq!(drafts.len(), 4);
        assert_eq!(drafts[0].kind, Kind::Claim);
        assert_eq!(drafts[1].kind, Kind::Quote);
        assert_eq!(drafts[2].kind, Kind::Question);
        assert_eq!(drafts[3].kind, Kind::Definition);
    }

    #[test]
    fn parse_atom_json_array_missing_kind_defaults_to_claim() {
        let json = r#"[{"text":"No kind here.","tags":[]}]"#;
        let drafts = parse_atom_json_array(json).unwrap();
        assert_eq!(drafts[0].kind, Kind::Claim);
    }

    #[test]
    fn parse_atom_json_array_missing_tags_defaults_empty() {
        let json = r#"[{"text":"No tags.","kind":"claim"}]"#;
        let drafts = parse_atom_json_array(json).unwrap();
        assert!(drafts[0].tags.is_empty());
    }

    #[test]
    fn parse_atom_json_array_strips_code_fence() {
        let json = "```json\n[{\"text\":\"fenced\",\"kind\":\"claim\",\"tags\":[]}]\n```";
        let drafts = parse_atom_json_array(json).unwrap();
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].text, "fenced");
    }

    #[test]
    fn parse_atom_json_array_strips_bare_fence() {
        let json = "```\n[{\"text\":\"bare fence\",\"kind\":\"claim\",\"tags\":[]}]\n```";
        let drafts = parse_atom_json_array(json).unwrap();
        assert_eq!(drafts.len(), 1);
    }

    #[test]
    fn parse_atom_json_array_skips_blank_text() {
        let json = r#"[{"text":"  ","kind":"claim","tags":[]},{"text":"real","kind":"claim","tags":[]}]"#;
        let drafts = parse_atom_json_array(json).unwrap();
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].text, "real");
    }

    #[test]
    fn parse_atom_json_array_unknown_kind_becomes_claim() {
        let json = r#"[{"text":"something","kind":"hypothesis","tags":[]}]"#;
        let drafts = parse_atom_json_array(json).unwrap();
        assert_eq!(drafts[0].kind, Kind::Claim);
    }

    #[test]
    fn parse_atom_json_array_rejects_non_array() {
        let bad = r#"{"text":"oops"}"#;
        assert!(parse_atom_json_array(bad).is_err());
    }

    // ---- THOUGHTS_ENRICH opt-out flag -------------------------------------
    // Design decision: opt-out is the same bool flag pattern as gdrive MCP --
    // "0", "false", "no", "off" (case-insensitive) disable; everything else
    // (including empty = unset) enables.

    #[test]
    fn enrich_flag_opt_out_values_disable() {
        for flag in ["0", "false", "no", "off", "OFF", "False", "No"] {
            assert!(
                !resolve_enrich_flag(flag),
                "expected disabled for flag={flag:?}"
            );
        }
    }

    #[test]
    fn enrich_flag_enabled_by_default_and_any_truthy_value() {
        for flag in ["", "1", "on", "true", "yes", "YES", "anything"] {
            assert!(
                resolve_enrich_flag(flag),
                "expected enabled for flag={flag:?}"
            );
        }
    }

    #[test]
    fn system_prompt_embeds_prompt_version() {
        let sp = system_prompt();
        assert!(
            sp.contains(PROMPT_VERSION),
            "system_prompt must contain PROMPT_VERSION={PROMPT_VERSION}"
        );
    }

    #[test]
    fn system_prompt_excludes_common_knowledge_instruction() {
        let sp = system_prompt();
        // The prompt must instruct the model to exclude general/common knowledge.
        assert!(
            sp.to_ascii_lowercase().contains("general knowledge")
                || sp.to_ascii_lowercase().contains("common knowledge"),
            "system_prompt must contain exclusion rule for common/general knowledge: {sp}"
        );
    }

    #[test]
    fn best_text_prefers_extraction_transcript_over_body_arg() {
        let ext = sample_extraction("extraction body text");
        let mut ext_with_transcript = ext.clone();
        ext_with_transcript.transcript = Some("verbatim transcript".into());
        let result = best_text_for_extraction("molecule body", Some(&ext_with_transcript));
        assert_eq!(result, "verbatim transcript", "transcript must win");
    }

    #[test]
    fn best_text_falls_back_to_molecule_body_when_extraction_empty() {
        let mut ext = sample_extraction("");
        ext.body = None;
        ext.transcript = None;
        ext.description = None;
        ext.title = None;
        let result = best_text_for_extraction("molecule body text", Some(&ext));
        assert_eq!(result, "molecule body text", "must fall back to molecule body");
    }

    #[test]
    fn best_text_returns_empty_when_all_sources_empty() {
        let result = best_text_for_extraction("", None);
        assert!(result.is_empty(), "must return empty string when nothing available");
    }

    #[test]
    fn best_text_never_uses_metadata_fields() {
        // Passing an empty body and no extraction must return empty (not "manual" or a URL).
        let result = best_text_for_extraction("", None);
        assert_ne!(result, "manual", "must not fall back to source metadata");
        assert!(!result.contains("https://"), "must not fall back to origin URL");
    }
}

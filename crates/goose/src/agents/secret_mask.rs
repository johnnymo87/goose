//! Replaces known secret values in tool output with `[hidden secret: NAME]`,
//! so a command that happens to print a credential does not put it in the
//! model's context or the session store.
//!
//! Off unless `GOOSE_SECRET_MASK_LIST` names a file of `NAME PATH` lines. The
//! values are read from those paths on every call, so a rotated secret is
//! covered from the next tool call; values already seen stay covered for the
//! life of the process.
//! This prevents accidents. It is not a boundary against deliberate reading.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, OnceLock};

use base64::{engine::general_purpose::STANDARD, Engine};
use rmcp::model::{CallToolResult, ErrorData};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;
use tracing::warn;

/// Shorter values would match ordinary text by chance.
const MIN_SECRET_LEN: usize = 16;
const MIN_LINE_LEN: usize = 40;
const LIST_VAR: &str = "GOOSE_SECRET_MASK_LIST";
/// Every OpenSSH private key of one type starts with the same line.
const OPENSSH_PREAMBLE: &str = "b3BlbnNzaC1rZXktdjE";
/// ssh-keygen wraps at 70. A longer line may hold the whole key.
const OPENSSH_LINE_LEN: usize = 70;
/// Fields of JSON credentials that identify a key without being secret.
const PUBLIC_FIELDS: [&str; 13] = [
    "alg",
    "client_email",
    "client_id",
    "crv",
    "e",
    "kid",
    "kty",
    "n",
    "private_key_id",
    "project_id",
    "type",
    "x",
    "y",
];

#[derive(Default)]
pub struct Masker {
    /// needle -> secret name
    needles: BTreeMap<String, String>,
    warned: BTreeSet<String>,
}

fn placeholder(name: &str) -> String {
    format!("[hidden secret: {name}]")
}

impl Masker {
    /// Returns false when nothing in `value` can be masked safely.
    pub fn add(&mut self, name: &str, value: &str) -> bool {
        let value = value.trim();
        if value.len() < MIN_SECRET_LEN {
            return false;
        }
        match serde_json::from_str(value) {
            Ok(json @ (Value::Object(_) | Value::Array(_))) => self.add_json(name, &json),
            _ if value.contains('\n') => {
                // A key file: its header and footer are public, its long lines are not.
                let mut added = false;
                for line in value.lines().map(str::trim) {
                    if line.len() >= MIN_LINE_LEN
                        && !line.starts_with("-----")
                        && !(line.len() <= OPENSSH_LINE_LEN && line.starts_with(OPENSSH_PREAMBLE))
                    {
                        added |= self.put(name, line.to_string());
                    }
                }
                added
            }
            _ => self.add_token(name, value),
        }
    }

    /// A credential file such as a JWK: its long strings, except addresses and
    /// public fields.
    fn add_json(&mut self, name: &str, json: &Value) -> bool {
        let mut added = false;
        match json {
            Value::String(text) if text.contains('\n') => added = self.add(name, text),
            Value::String(text) if text.len() >= MIN_SECRET_LEN && !text.contains("://") => {
                added = self.add_token(name, text)
            }
            Value::Array(items) => {
                for item in items {
                    added |= self.add_json(name, item);
                }
            }
            Value::Object(map) => {
                for (field, item) in map {
                    if !PUBLIC_FIELDS.contains(&field.as_str()) {
                        added |= self.add_json(name, item);
                    }
                }
            }
            _ => {}
        }
        added
    }

    fn add_token(&mut self, name: &str, value: &str) -> bool {
        self.put(name, urlencoding::encode(value).into_owned());
        // Base64 at each of the three alignments, keeping only the characters
        // that depend on the secret alone.
        for skip in 0..3 {
            let bytes = value.as_bytes().get(skip..).unwrap_or_default();
            let whole = bytes.len() - bytes.len() % 3;
            self.put(name, STANDARD.encode(&bytes[..whole]));
        }
        self.put(name, value.to_string())
    }

    fn put(&mut self, name: &str, needle: String) -> bool {
        let long_enough = needle.len() >= MIN_SECRET_LEN;
        if long_enough {
            self.needles
                .entry(needle)
                .or_insert_with(|| name.to_string());
        }
        long_enough
    }

    /// Adds the current value of every `NAME PATH` line. A line that yields
    /// nothing is reported once, by name. A malformed line is reported by number:
    /// it could be a secret, if the variable names the wrong file.
    pub fn load(&mut self, list: &str) {
        for (number, line) in list.lines().map(str::trim).enumerate() {
            if line.is_empty() {
                continue;
            }
            let Some((name, path)) = line
                .split_once(' ')
                .filter(|(_, path)| path.trim().starts_with('/'))
            else {
                let number = number + 1;
                if self.warned.insert(format!("line {number}")) {
                    warn!("secret mask: line {number} of the list is not `NAME /PATH`");
                }
                continue;
            };
            let added = std::fs::read_to_string(path.trim()).is_ok_and(|v| self.add(name, &v));
            if !added && self.warned.insert(name.to_string()) {
                warn!("secret mask: {name} is unreadable or has nothing long enough to mask");
            }
        }
    }

    /// The first loaded secret whose placeholder appears in `text`.
    fn placeholder_in(&self, text: &str) -> Option<String> {
        self.needles
            .values()
            .map(|name| placeholder(name))
            .find(|mark| text.contains(mark.as_str()))
    }

    /// `None` when nothing matched, so the common case allocates nothing.
    pub fn mask(&self, text: &str) -> Option<String> {
        let mut hits: Vec<_> = self
            .needles
            .iter()
            .filter(|(needle, _)| text.contains(needle.as_str()))
            .collect();
        if hits.is_empty() {
            return None;
        }
        // Longest first, so a value contained in another cannot split it.
        hits.sort_by_key(|(needle, _)| std::cmp::Reverse(needle.len()));
        let mut out = text.to_string();
        for (needle, name) in hits {
            out = out.replace(needle.as_str(), &placeholder(name));
        }
        Some(out)
    }

    fn mask_value(&self, value: &mut Value) -> bool {
        match value {
            Value::String(text) => match self.mask(text) {
                Some(masked) => {
                    *text = masked;
                    true
                }
                None => false,
            },
            // Not `any`: it would stop at the first hit and leave the rest.
            Value::Array(items) => {
                let mut hit = false;
                for item in items {
                    hit |= self.mask_value(item);
                }
                hit
            }
            Value::Object(map) => {
                let mut hit = false;
                for item in map.values_mut() {
                    hit |= self.mask_value(item);
                }
                hit
            }
            _ => false,
        }
    }

    /// Masks every string in `result`: text, structured content, embedded
    /// resources and error data alike.
    fn mask_serialized<T: Serialize + DeserializeOwned>(&self, result: T) -> Result<T, ErrorData> {
        let Ok(mut value) = serde_json::to_value(&result) else {
            return Ok(result);
        };
        if !self.mask_value(&mut value) {
            return Ok(result);
        }
        serde_json::from_value(value).map_err(|_| {
            ErrorData::internal_error(
                "Tool output held a secret value and could not be masked, so it was withheld.",
                None,
            )
        })
    }

    pub fn mask_result(
        &self,
        result: Result<CallToolResult, ErrorData>,
    ) -> Result<CallToolResult, ErrorData> {
        match result {
            Ok(result) => self.mask_serialized(result),
            Err(error) => Err(self.mask_serialized(error).unwrap_or_else(|e| e)),
        }
    }
}

fn current() -> Option<MutexGuard<'static, Masker>> {
    static MASKER: OnceLock<Mutex<Masker>> = OnceLock::new();
    let path = std::env::var_os(LIST_VAR).filter(|path| !path.is_empty())?;
    let mut masker = MASKER
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match std::fs::read_to_string(&path) {
        Ok(list) => masker.load(&list),
        Err(e) if masker.warned.insert(LIST_VAR.to_string()) => {
            warn!("secret mask: cannot read the {LIST_VAR} file: {e}")
        }
        Err(_) => {}
    }
    Some(masker)
}

/// Masks `result` when `GOOSE_SECRET_MASK_LIST` is set; otherwise returns it as is.
pub fn mask_tool_result(
    result: Result<CallToolResult, ErrorData>,
) -> Result<CallToolResult, ErrorData> {
    match current() {
        Some(masker) => masker.mask_result(result),
        None => result,
    }
}

/// Why `text` must not be written to a file: it holds a placeholder that would
/// overwrite the real secret it stands for.
pub fn refuse_placeholder(text: &str) -> Option<String> {
    let mark = current()?.placeholder_in(text)?;
    Some(format!(
        "Not written: \"{mark}\" stands for a real value that was hidden from tool output. \
         Writing it would replace the secret. Edit the other lines and leave that one as it is. \
         If you mean the literal text, word it differently."
    ))
}

/// Why `before` cannot match: the file holds the real value, not the placeholder.
pub fn refuse_placeholder_match(before: &str) -> Option<String> {
    let mark = current()?.placeholder_in(before)?;
    Some(format!(
        "Not edited: the file holds a real value where tool output shows \"{mark}\", \
         so this text cannot match. Match on other text, without that value."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::ContentBlock;
    use serde_json::json;

    const FAKE: &str = "fake/Value+0123456789abcdefghij";

    fn masker() -> Masker {
        let mut masker = Masker::default();
        masker.add("demo", FAKE);
        masker
    }

    fn json_of<T: Serialize>(value: &T) -> String {
        serde_json::to_string(value).unwrap()
    }

    #[test]
    fn masks_plain_url_and_base64_forms_and_names_the_secret() {
        let mut forms = vec![FAKE.to_string(), urlencoding::encode(FAKE).into_owned()];
        forms.extend(["", "u", "us"].map(|user| STANDARD.encode(format!("{user}{FAKE}"))));
        for text in forms {
            let out = masker().mask(&format!("a {text} b")).unwrap();
            assert!(out.contains("[hidden secret: demo]"), "{out}");
            assert!(!out.contains(FAKE));
        }
    }

    #[test]
    fn leaves_ordinary_text_and_short_values_alone() {
        let mut masker = masker();
        masker.add("short", "abc123");
        assert_eq!(masker.mask("abc123 fake/Value DEMO_KEY=unset"), None);
    }

    #[test]
    fn masks_the_lines_of_a_key_file() {
        let body = "Q".repeat(64);
        let mut masker = Masker::default();
        masker.add(
            "pem",
            &format!("-----BEGIN X-----\n{body}\n-----END X-----"),
        );
        let out = masker
            .mask(&format!("-----BEGIN X-----\n{body}\n"))
            .unwrap();
        assert_eq!(out, "-----BEGIN X-----\n[hidden secret: pem]\n");
    }

    #[test]
    fn masks_the_strings_inside_a_json_secret() {
        let mut masker = Masker::default();
        let jwk = json!({"kty": "OKP", "d": FAKE, "issuer": "https://example.com/a/long/path"});
        masker.add("jwk", &jwk.to_string());
        assert!(!masker.mask(&format!("d is {FAKE}")).unwrap().contains(FAKE));
        assert_eq!(masker.mask("https://example.com/a/long/path"), None);
    }

    #[test]
    fn skips_the_public_parts_of_credentials() {
        let mut masker = Masker::default();
        let public = "public-key-id-0123456789";
        assert!(masker.add(
            "jwk",
            &json!({"kid": public, "x": public, "d": FAKE}).to_string()
        ));
        let preamble = format!("{OPENSSH_PREAMBLE}{}", "A".repeat(51));
        let body = "Q".repeat(70);
        assert!(masker.add("ssh", &format!("-----BEGIN X-----\n{preamble}\n{body}\n")));
        assert_eq!(masker.mask(&format!("{public} {preamble}")), None);
        assert!(masker.mask(&body).is_some());
        let unwrapped = format!("{preamble}{body}");
        assert!(masker.add("ssh", &format!("-----BEGIN X-----\n{unwrapped}\n")));
        assert!(!masker.mask(&unwrapped).unwrap().contains(&preamble));
    }

    #[test]
    fn reports_entries_it_cannot_mask_without_quoting_the_list() {
        let dir = tempfile::tempdir().unwrap();
        let short_lines = dir.path().join("short_lines");
        std::fs::write(&short_lines, "USER=someone\nMODE=development\n").unwrap();
        let mut masker = Masker::default();
        masker.load(&format!("{FAKE}\nshort_lines {}\n", short_lines.display()));
        let warned: Vec<_> = masker.warned.iter().collect();
        assert_eq!(warned, ["line 1", "short_lines"]);
    }

    #[test]
    fn finds_placeholders_of_loaded_secrets_only() {
        assert!(masker().placeholder_in("K=[hidden secret: demo]").is_some());
        assert_eq!(masker().placeholder_in("K=[hidden secret: NAME]"), None);
    }

    #[test]
    fn masks_text_structured_content_and_errors() {
        let mut ok = CallToolResult::success(vec![ContentBlock::text(format!("K={FAKE}"))]);
        ok.structured_content = Some(json!({"stdout": format!("K={FAKE}"), "exit_code": 0}));
        let ok = masker().mask_result(Ok(ok)).unwrap();
        assert!(!json_of(&ok).contains(FAKE));
        assert_eq!(ok.structured_content.unwrap()["exit_code"], 0);

        let error = ErrorData::internal_error(format!("bad {FAKE}"), Some(json!([FAKE])));
        let error = masker().mask_result(Err(error)).unwrap_err();
        assert!(!json_of(&error).contains(FAKE));
        assert!(error.message.contains("[hidden secret: demo]"));
    }

    #[test]
    fn reads_new_values_from_the_list_and_keeps_old_ones() {
        let dir = tempfile::tempdir().unwrap();
        let secret = dir.path().join("demo");
        let list = format!("demo {}\nabsent /nonexistent\n", secret.display());
        let mut masker = Masker::default();
        for value in ["first-value-0123456789", "second-value-0123456789"] {
            std::fs::write(&secret, value).unwrap();
            masker.load(&list);
        }
        assert_eq!(masker.warned.iter().collect::<Vec<_>>(), ["absent"]);
        for value in ["first-value-0123456789", "second-value-0123456789"] {
            assert!(masker.mask(value).is_some());
        }
    }
}

//! `tokenizer.json` documents from Mistral `tekken.json` files.

use super::Error;
use super::tiktoken::bpe_document;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// The Tekken tokenizer file name.
pub(crate) const FILE: &str = "tekken.json";
/// The token that starts every Tekken prompt.
const START: &str = "<s>";

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenToken>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecial>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    #[serde(default)]
    default_vocab_size: Option<u32>,
    #[serde(default)]
    default_num_special_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct TekkenToken {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecial {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

/// A post-processor that puts `token` before a text.
fn starting(token: &TekkenSpecial) -> Value {
    let name = &token.token_str;
    let start = |kind: u32| json!({ "SpecialToken": { "id": name, "type_id": kind } });
    let text = |id: &str, kind: u32| json!({ "Sequence": { "id": id, "type_id": kind } });
    json!({
        "type": "TemplateProcessing",
        "single": [start(0), text("A", 0)],
        "pair": [start(0), text("A", 0), start(1), text("B", 1)],
        "special_tokens": { name: { "id": name, "ids": [token.rank], "tokens": [name] } },
    })
}

/// Builds a `tokenizer.json` document from `dir/tekken.json`.
pub(crate) fn document(dir: &Path) -> Result<Value, Error> {
    let raw = fs::read_to_string(dir.join(FILE))?;
    let file: TekkenFile = serde_json::from_str(&raw)?;
    let num_special = file
        .config
        .default_num_special_tokens
        .unwrap_or(file.special_tokens.len() as u32);
    let cap = file
        .config
        .default_vocab_size
        .map(|n| n.saturating_sub(num_special));
    let mut ranks = HashMap::with_capacity(file.vocab.len());
    for entry in &file.vocab {
        if cap.is_some_and(|limit| entry.rank >= limit) {
            continue;
        }
        let bytes = base64::engine::general_purpose::STANDARD.decode(&entry.token_bytes)?;
        ranks.insert(bytes, entry.rank);
    }
    let mut added = Vec::with_capacity(file.special_tokens.len());
    for sp in &file.special_tokens {
        if sp.rank >= num_special {
            continue;
        }
        added.push(json!({
            "id": sp.rank,
            "content": sp.token_str,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": sp.is_control,
        }));
    }
    let mut doc = bpe_document(&ranks, num_special, &file.config.pattern, added);
    let start = file.special_tokens.iter().find(|t| t.token_str == START);
    doc["post_processor"] = start.map_or(Value::Null, starting);
    Ok(doc)
}

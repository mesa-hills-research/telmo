//! Encodes words as token IDs and decodes IDs into text. Supports Hugging Face
//! `tokenizer.json` files with a BPE vocabulary and a Metaspace (`▁`) pre-tokenizer.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::json;

#[derive(Debug, Clone, PartialEq)]
enum Piece {
    /// Text with `▁` already turned into spaces.
    Text(String),
    /// A byte-fallback piece such as `<0x0A>`.
    Byte(u8),
    /// An added token marked as special. The decoder omits these tokens (`<unk>`, `<blank>`).
    Control,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pieces: Vec<Piece>,
    /// Written-only pieces for printable ASCII characters missing from the vocabulary.
    written: Vec<Piece>,
    /// Whether the decoder uses `ByteFallback` to decode each run of byte pieces separately.
    byte_runs: bool,
    /// Each text piece's ID. A space stands for `▁`.
    ids: HashMap<String, u32>,
    byte_ids: [Option<u32>; 256],
    /// A map from a pair of IDs to the BPE merge rank and the merged piece's ID.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Whether the BPE model spells characters it lacks with byte pieces.
    byte_fallback: bool,
    unk: Option<u32>,
    /// Whether a run of unknown characters becomes one unknown token.
    fuse_unk: bool,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Tokenizer> {
        let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        Tokenizer::from_json(&bytes)
    }

    pub fn from_json(bytes: &[u8]) -> Result<Tokenizer> {
        let bad = |m: &str| Error::Model(format!("The tokenizer file isn't usable. {m}"));
        let root = json::parse(bytes)?;
        let model = root.get("model").ok_or_else(|| bad("It has no model."))?;
        if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
            return Err(bad("Its model isn't BPE."));
        }
        let vocab = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| bad("It has no vocabulary."))?;
        let mut entries: Vec<(usize, &str)> = Vec::with_capacity(vocab.len());
        for (piece, id) in vocab {
            let id = id
                .as_u64()
                .ok_or_else(|| bad("A vocabulary id isn't a number."))?
                as usize;
            entries.push((id, piece));
        }
        let mut added = Vec::new();
        if let Some(tokens) = root.get("added_tokens").and_then(|a| a.as_array()) {
            for token in tokens {
                let id = token
                    .get("id")
                    .and_then(|i| i.as_u64())
                    .ok_or_else(|| bad("An added token has no id."))?
                    as usize;
                let content = token.get("content").and_then(|c| c.as_str()).unwrap_or("");
                let special = token
                    .get("special")
                    .and_then(|s| s.as_bool())
                    .unwrap_or(true);
                added.push((id, special, content));
            }
        }
        let size = entries
            .iter()
            .map(|e| e.0)
            .chain(added.iter().map(|a| a.0))
            .max()
            .map_or(0, |m| m + 1);
        if size > 1 << 20 {
            return Err(bad("Its ids are implausibly large."));
        }
        let mut pieces = vec![Piece::Control; size];
        let mut seen = vec![false; size];
        for (id, piece) in entries {
            if std::mem::replace(&mut seen[id], true) {
                return Err(bad("Two pieces share an id."));
            }
            pieces[id] = parse_piece(piece);
        }
        // Added tokens that aren't special, such as the digits, are text like any piece.
        for (id, special, content) in added {
            pieces[id] = if special {
                Piece::Control
            } else {
                parse_piece(content)
            };
        }
        let decoder = root.get("decoder");
        let byte_runs = decoder.is_some_and(|d| {
            d.get("type").and_then(|t| t.as_str()) == Some("ByteFallback")
                || d.get("decoders")
                    .and_then(|l| l.as_array())
                    .is_some_and(|l| {
                        l.iter()
                            .any(|d| d.get("type").and_then(|t| t.as_str()) == Some("ByteFallback"))
                    })
        });

        let mut ids = HashMap::new();
        let mut byte_ids = [None; 256];
        for (id, piece) in pieces.iter().enumerate() {
            match piece {
                Piece::Text(text) => {
                    ids.entry(text.clone()).or_insert(id as u32);
                }
                Piece::Byte(b) => byte_ids[*b as usize] = Some(id as u32),
                Piece::Control => {}
            }
        }
        let unk = model
            .get("unk_token")
            .and_then(|u| u.as_str())
            .and_then(|u| vocab.iter().find(|(piece, _)| piece == u))
            .and_then(|(_, id)| id.as_u64())
            .map(|id| id as u32);
        let mut merges = HashMap::new();
        let list = model
            .get("merges")
            .and_then(|m| m.as_array())
            .unwrap_or(&[]);
        for (rank, merge) in list.iter().enumerate() {
            // Newer files write a merge as a pair, older ones as "left right".
            let pair = match merge {
                json::Value::String(s) => s.split_once(' '),
                json::Value::Array(p) if p.len() == 2 => p[0].as_str().zip(p[1].as_str()),
                _ => None,
            };
            let (left, right) = pair.ok_or_else(|| bad("A merge isn't a pair of pieces."))?;
            let (left, right) = (
                left.replace('\u{2581}', " "),
                right.replace('\u{2581}', " "),
            );
            let merged = format!("{left}{right}");
            if let (Some(&l), Some(&r), Some(&m)) =
                (ids.get(&left), ids.get(&right), ids.get(&merged))
            {
                merges.entry((l, r)).or_insert((rank as u32, m));
            }
        }
        let byte_fallback = model.get("byte_fallback").and_then(|b| b.as_bool()) == Some(true);
        let mut written = Vec::new();
        for c in (b'!'..=b'~').map(char::from) {
            let text = c.to_string();
            let as_byte = byte_fallback && byte_ids[c as usize].is_some();
            if !ids.contains_key(&text) && !as_byte {
                ids.insert(text.clone(), (pieces.len() + written.len()) as u32);
                written.push(Piece::Text(text));
            }
        }
        Ok(Tokenizer {
            pieces,
            written,
            byte_runs,
            ids,
            byte_ids,
            merges,
            byte_fallback,
            unk,
            fuse_unk: model.get("fuse_unk").and_then(|b| b.as_bool()) == Some(true),
        })
    }

    /// Returns the vocabulary size including added tokens. Written-only pieces come after it.
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Returns whether `id` identifies a written-only piece. Telmo assigns IDs beyond the
    /// vocabulary to printable ASCII characters the model can't spell. The model never emits
    /// these pieces, but replacements for spoken forms and symbols can use them after
    /// decoding.
    pub fn is_written_only(&self, id: u32) -> bool {
        (id as usize)
            .checked_sub(self.pieces.len())
            .is_some_and(|k| k < self.written.len())
    }

    /// Looks up `id` in the vocabulary and the written-only pieces.
    fn piece(&self, id: u32) -> Option<&Piece> {
        let id = id as usize;
        (self.pieces.get(id)).or_else(|| self.written.get(id.checked_sub(self.pieces.len())?))
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Checks whether the vocabulary starts with `pieces`. Use the spelling in the vocabulary
    /// (`▁` for spaces). Special tokens match any piece.
    pub fn has_pieces(&self, pieces: &[&str]) -> bool {
        pieces.len() <= self.pieces.len()
            && pieces
                .iter()
                .zip(&self.pieces)
                .all(|(p, mine)| *mine == Piece::Control || parse_piece(p) == *mine)
    }

    /// Encodes text as BPE token IDs. Each word starts with the Metaspace marker `▁`. For
    /// characters outside the vocabulary, the encoder uses byte pieces when byte fallback is
    /// available. Otherwise it uses written-only pieces for printable ASCII and the unknown
    /// token for other characters.
    ///
    /// shortcut: The encoder skips the tokenizer file's NFKC-like Unicode normalization.
    /// Callers need to normalize text first only if it contains compatibility characters
    /// like full-width letters.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in text.split_whitespace() {
            self.encode_word(word, true, &mut out);
        }
        out
    }

    /// Encodes text without spaces as the end of a word. For example, punctuation after a
    /// word needs no word-start marker.
    pub(crate) fn encode_continuation(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_word(text, false, &mut out);
        out
    }

    /// Appends the tokens of `word`, with the word-start marker if `start`.
    fn encode_word(&self, word: &str, start: bool, out: &mut Vec<u32>) {
        let mut buf = [0u8; 4];
        let mut symbols: Vec<u32> = Vec::new();
        let marker = start.then_some(' ');
        for c in marker.into_iter().chain(word.chars()) {
            let c = &*c.encode_utf8(&mut buf);
            if let Some(&id) = self.ids.get(c) {
                symbols.push(id);
                continue;
            }
            let bytes: Option<Vec<u32>> = self
                .byte_fallback
                .then(|| c.bytes().map(|b| self.byte_ids[b as usize]).collect())
                .flatten();
            match bytes {
                Some(bytes) => symbols.extend(bytes),
                None if self.fuse_unk && symbols.last() == self.unk.as_ref() => {}
                None => symbols.extend(self.unk),
            }
        }
        // At each step merge the pair with the lowest rank. Break ties to the left.
        while let Some((_, i, merged)) = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(i, p)| {
                let &(rank, merged) = self.merges.get(&(p[0], p[1]))?;
                Some((rank, i, merged))
            })
            .min()
        {
            symbols[i] = merged;
            symbols.remove(i + 1);
        }
        out.extend(symbols);
    }

    /// Returns whether a word can end just before token `id`. The token must start a word or
    /// contain no letters or digits, as with punctuation and special tokens.
    pub fn is_word_boundary(&self, id: u32) -> bool {
        match self.piece(id) {
            Some(Piece::Text(t)) => t.starts_with(' ') || !t.chars().any(char::is_alphanumeric),
            Some(Piece::Byte(b)) => b.is_ascii() && !b.is_ascii_alphanumeric(),
            Some(Piece::Control) | None => true,
        }
    }

    /// Returns the bytes for token `id`. `▁` adds a space and special tokens add nothing.
    pub(crate) fn piece_bytes(&self, id: u32) -> &[u8] {
        match self.piece(id) {
            Some(Piece::Text(t)) => t.as_bytes(),
            Some(Piece::Byte(b)) => std::slice::from_ref(b),
            Some(Piece::Control) | None => &[],
        }
    }

    /// Decodes `ids` into text. The decoder skips special tokens, joins byte pieces into
    /// UTF-8, and drops the leading space represented by the first `▁`.
    ///
    /// Hugging Face tokenizers with `ByteFallback` decode each run of byte pieces separately.
    /// If a run is invalid UTF-8, each byte becomes U+FFFD. Without `ByteFallback` the
    /// decoder combines the bytes of all pieces and substitutes one U+FFFD per invalid
    /// sequence.
    pub fn decode(&self, ids: &[u32]) -> String {
        let text = self.decode_raw(ids);
        match text.strip_prefix(' ') {
            Some(rest) => rest.to_string(),
            None => text,
        }
    }

    /// Decodes like [`Tokenizer::decode`] but keeps the leading space represented by `▁` so
    /// the result can follow earlier text.
    pub fn decode_raw(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        let mut text = String::new();
        for &id in ids {
            match self.piece(id) {
                Some(Piece::Text(piece)) if self.byte_runs => {
                    flush_byte_run(&mut bytes, &mut text);
                    text.push_str(piece);
                }
                Some(Piece::Text(piece)) => bytes.extend_from_slice(piece.as_bytes()),
                Some(Piece::Byte(b)) => bytes.push(*b),
                Some(Piece::Control) | None => {}
            }
        }
        if self.byte_runs {
            flush_byte_run(&mut bytes, &mut text);
        } else {
            text = String::from_utf8_lossy(&bytes).into_owned();
        }
        text
    }

    /// Returns whether the text can split between `prev` and `id`. Splits are allowed at word
    /// starts (`▁`) or next to CJK characters because Chinese and Japanese text need not have
    /// spaces between words. A split never separates the bytes of a character.
    pub fn may_split_before(&self, prev: Option<u32>, id: u32) -> bool {
        let piece = |id: u32| self.piece(id);
        match piece(id) {
            Some(Piece::Text(t)) if t.starts_with(' ') => return true,
            Some(Piece::Byte(b)) if (0x80..0xc0).contains(b) => return false,
            None | Some(Piece::Control) => return true,
            _ => {}
        }
        let first_cjk = match piece(id) {
            Some(Piece::Text(t)) => t.chars().next().is_some_and(is_cjk),
            Some(Piece::Byte(b)) => *b >= 0xe3,
            _ => false,
        };
        let prev_cjk = match prev.and_then(piece) {
            Some(Piece::Text(t)) => t.chars().last().is_some_and(is_cjk),
            Some(Piece::Byte(_)) => first_cjk,
            None => true,
            Some(Piece::Control) => true,
        };
        first_cjk || prev_cjk
    }
}

/// Characters of the scripts written without spaces between words, and their punctuation.
fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3000}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{ff00}'..='\u{ffef}')
}

/// Appends a run of byte pieces as `ByteFallback` decodes it.
fn flush_byte_run(bytes: &mut Vec<u8>, text: &mut String) {
    match std::str::from_utf8(bytes) {
        Ok(s) => text.push_str(s),
        Err(_) => text.extend(std::iter::repeat_n('\u{FFFD}', bytes.len())),
    }
    bytes.clear();
}

fn parse_piece(piece: &str) -> Piece {
    if let Some(hex) = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>'))
        && hex.len() == 2
        && let Ok(b) = u8::from_str_radix(hex, 16)
    {
        return Piece::Byte(b);
    }
    Piece::Text(piece.replace('\u{2581}', " "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_join_into_words() {
        let json = r#"{"added_tokens":[{"id":0,"content":"<unk>","special":true},{"id":5,"content":"<blank>","special":true},{"id":8,"content":"7","special":false}],
            "model":{"type":"BPE","vocab":{"<unk>":0,"▁hel":1,"lo":2,"▁wor":3,"ld,":4,"<0xC3>":6,"<0xA9>":7,"7":8}}}"#;
        let tok = Tokenizer::from_json(json.as_bytes()).unwrap();
        assert_eq!(tok.len(), 9);
        assert_eq!(tok.decode(&[1, 2, 5, 3, 4, 0]), "hello world,");
        assert_eq!(tok.decode(&[3, 8, 8]), "wor77");
        assert_eq!(tok.decode(&[1, 6, 7]), "hel\u{e9}");
        assert_eq!(tok.decode(&[]), "");
        assert_eq!(tok.decode(&[999]), "");
        assert!(tok.has_pieces(&["<unk>", "▁hel", "lo"]));
        assert_eq!(tok.decode_raw(&[3, 4]), " world,");
        assert!(tok.may_split_before(Some(2), 3));
        assert!(!tok.may_split_before(Some(1), 2));
        assert!(!tok.may_split_before(Some(6), 7));
        assert!(!tok.has_pieces(&["<unk>", "▁hel", "la"]));
    }

    #[test]
    fn a_byte_fallback_decoder_decodes_each_run_of_bytes_alone() {
        let vocab = r#""model":{"type":"BPE","vocab":{"<unk>":0,"▁a":1,"b":2,"<0xC3>":3,"<0xA9>":4,"<0x41>":5,"<0xFF>":6}}"#;
        let added = r#""added_tokens":[{"id":0,"content":"<unk>","special":true}]"#;
        let plain = Tokenizer::from_json(format!("{{{added},{vocab}}}").as_bytes()).unwrap();
        let runs = Tokenizer::from_json(
            format!(
                r#"{{{added},"decoder":{{"type":"Sequence","decoders":[{{"type":"Replace"}},{{"type":"ByteFallback"}},{{"type":"Fuse"}}]}},{vocab}}}"#
            )
            .as_bytes(),
        )
        .unwrap();
        for tok in [&plain, &runs] {
            assert_eq!(tok.decode(&[1, 3, 4, 2]), "a\u{e9}b");
            // A special token between byte pieces doesn't end their run.
            assert_eq!(tok.decode(&[3, 0, 4]), "\u{e9}");
        }
        // A run that isn't valid UTF-8 gives one replacement character per byte, the valid ones too.
        assert_eq!(runs.decode(&[5, 6, 2]), "\u{FFFD}\u{FFFD}b");
        assert_eq!(plain.decode(&[5, 6, 2]), "A\u{FFFD}b");
        // Bytes on both sides of a text piece don't join.
        assert_eq!(runs.decode(&[3, 2, 4]), "\u{FFFD}b\u{FFFD}");
        assert_eq!(plain.decode(&[3, 2, 4]), "\u{FFFD}b\u{FFFD}");
        assert_eq!(runs.decode(&[1]), "a");
    }

    #[test]
    fn other_models_and_duplicate_ids_are_refused() {
        assert!(Tokenizer::from_json(br#"{"model":{"type":"Unigram","vocab":[]}}"#).is_err());
        assert!(
            Tokenizer::from_json(br#"{"model":{"type":"BPE","vocab":{"a":1,"b":1}}}"#).is_err()
        );
    }
}

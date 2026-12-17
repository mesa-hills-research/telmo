//! Session-word biasing is decoding that favours a list of special words, such as the names and
//! technical terms of a conversation, with little change to ordinary words.
//!
//! Each special word is split into the model's tokens in its usual spelling and capitalized.
//!
//! - Parakeet decodes with a beam search over a prefix tree of those tokens with failure links
//!   (Aho-Corasick). A token of a special word under way earns a provisional bonus, which becomes
//!   final only for words completed and followed by a word boundary or the end of the audio.
//! - Granite decodes greedily, then spots each special word with a CTC alignment of free start
//!   and end. Where the alignment plus a bonus beats the greedy words over the same frames by a
//!   margin, the special word replaces them.
//!
//! Spoken forms ("engine x" for "Nginx") are favoured the same way, and after decoding each
//! whole-word match of one is replaced by its word's tokens on the same frames.
//!
//! Special words are words written with spaces between them. Scripts written without spaces,
//! such as Japanese, aren't supported yet. With no special words, both models decode greedily,
//! exactly as without biasing.

mod spoken;
mod spotting;
pub(crate) mod tdt_beam;

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::disfluency::{Guards, Punctuation, Tagger};
use crate::error::{Error, Result};
use crate::fillers::{Context, Edit, Fillers, Protected};
use crate::parakeet::Token;
use crate::paths::Paths;
use crate::symbols::Symbols;
use crate::tokenizer::Tokenizer;

pub(crate) use spoken::{Entries, Spoken, Unit, normalized_words, place};
pub(crate) use spotting::{score_row, spot};

/// How strongly the decoders favour special words. The defaults were tuned on LibriSpeech.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Boost {
    bonus: f32,
    beam: usize,
    spotting_bonus: f32,
    spotting_margin: f32,
    short_word_margin: f32,
}

impl Default for Boost {
    fn default() -> Self {
        Boost {
            bonus: 1.5,
            beam: 4,
            spotting_bonus: 4.0,
            spotting_margin: 2.0,
            short_word_margin: SHORT_WORD_MARGIN,
        }
    }
}

/// The default extra spotting margin for each letter a word has below
/// [`Boost::SHORT_WORD_LETTERS`].
const SHORT_WORD_MARGIN: f32 = 3.0;

impl Boost {
    /// The largest bonus a token may earn, in log probability.
    pub const MAX_BONUS: f32 = 10.0;
    /// The most hypotheses Parakeet's beam search may keep.
    pub const MAX_BEAM: usize = 16;
    /// The largest spotting margin, in log probability.
    pub const MAX_MARGIN: f32 = 50.0;
    /// Spotted words with fewer letters or digits than this need a larger margin.
    pub const SHORT_WORD_LETTERS: usize = 5;

    /// Settings for both models. `bonus` is Parakeet's bonus for each token of a special word and
    /// `beam` the hypotheses its beam search keeps. `spotting_bonus` is Granite's bonus for each
    /// token of a spotted word, and `spotting_margin` how much a spotted word with its bonus must
    /// beat the greedy words it replaces. Bonuses and margins are in log probability, from 0 to
    /// [`Boost::MAX_BONUS`] and [`Boost::MAX_MARGIN`], and the beam from 1 to [`Boost::MAX_BEAM`].
    pub fn new(
        bonus: f32,
        beam: usize,
        spotting_bonus: f32,
        spotting_margin: f32,
    ) -> Result<Boost> {
        let in_range = |x: f32, max: f32| (0.0..=max).contains(&x);
        if !in_range(bonus, Boost::MAX_BONUS) || !in_range(spotting_bonus, Boost::MAX_BONUS) {
            return Err(Error::Setting(format!(
                "A bonus must be from 0 to {}.",
                Boost::MAX_BONUS
            )));
        }
        if !in_range(spotting_margin, Boost::MAX_MARGIN) {
            return Err(Error::Setting(format!(
                "The spotting margin must be from 0 to {}.",
                Boost::MAX_MARGIN
            )));
        }
        if !(1..=Boost::MAX_BEAM).contains(&beam) {
            return Err(Error::Setting(format!(
                "The beam must be from 1 to {}.",
                Boost::MAX_BEAM
            )));
        }
        Ok(Boost {
            bonus,
            beam,
            spotting_bonus,
            spotting_margin,
            ..Boost::default()
        })
    }

    /// Sets how much more a spotted word must beat the greedy words for each letter or digit it
    /// has below [`Boost::SHORT_WORD_LETTERS`], from 0 to [`Boost::MAX_MARGIN`]. A short word
    /// carries little sound, so it needs a stronger case to replace a common word.
    pub fn with_short_word_margin(self, margin: f32) -> Result<Boost> {
        if !(0.0..=Boost::MAX_MARGIN).contains(&margin) {
            return Err(Error::Setting(format!(
                "The short-word margin must be from 0 to {}.",
                Boost::MAX_MARGIN
            )));
        }
        Ok(Boost {
            short_word_margin: margin,
            ..self
        })
    }

    pub fn bonus(&self) -> f32 {
        self.bonus
    }

    pub fn beam(&self) -> usize {
        self.beam
    }

    pub fn spotting_bonus(&self) -> f32 {
        self.spotting_bonus
    }

    pub fn spotting_margin(&self) -> f32 {
        self.spotting_margin
    }

    pub fn short_word_margin(&self) -> f32 {
        self.short_word_margin
    }
}

/// Why a special word or a spoken form was left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// It has no letter or digit.
    Empty,
    /// It has one or two letters or digits, and is a spoken form or wasn't added with
    /// [`SpecialWords::add_code_word`].
    TooShort,
    /// It has more than [`SpecialWords::MAX_CHARS`] characters or [`SpecialWords::MAX_PARTS`]
    /// words.
    TooLong,
    /// It has control characters, combining marks (give it composed, in NFC) or characters of a
    /// script written without spaces, such as Japanese.
    UnsupportedCharacters,
    /// It's in the list already. A spoken form is refused when the list has it in any capitals.
    Duplicate,
    /// The list holds [`SpecialWords::MAX_WORDS`] words and spoken forms already.
    ListFull,
    /// The model's vocabulary can't spell it as written.
    NotInVocabulary,
    /// It takes more than [`SpecialWords::MAX_TOKENS`] of the model's tokens.
    TooManyTokens,
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Rejection::Empty => "It has no letter or digit.",
            Rejection::TooShort => "It has fewer than three letters or digits.",
            Rejection::TooLong => "It's too long.",
            Rejection::UnsupportedCharacters => "It has characters biasing doesn't support.",
            Rejection::Duplicate => "It's in the list already.",
            Rejection::ListFull => "The list is full.",
            Rejection::NotInVocabulary => "The model can't spell it as written.",
            Rejection::TooManyTokens => "It takes too many of the model's tokens.",
        })
    }
}

impl std::error::Error for Rejection {}

/// Words to favour while decoding, each in its usual spelling, spoken forms to write as words,
/// spoken symbols and paths to write as code, and fillers and disfluencies to leave out.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecialWords {
    words: Vec<String>,
    /// Pairs of a word and a spoken form written as it.
    spoken: Vec<(String, String)>,
    boost: Boost,
    fillers: Option<Fillers>,
    disfluencies: Option<SharedTagger>,
    guards: Option<Guards>,
    punctuation: Option<Punctuation>,
    symbols: Option<Symbols>,
    paths: Option<SharedPaths>,
}

/// A list of paths shared by lists, equal to another only when it's the same one.
#[derive(Debug, Clone)]
struct SharedPaths(Arc<Paths>);

impl PartialEq for SharedPaths {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A tagger shared by lists, equal to another only when it's the same one.
#[derive(Debug, Clone)]
struct SharedTagger(Arc<Tagger>);

impl PartialEq for SharedTagger {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

// A list, with a tagger or without, can be used across `catch_unwind`.
const _: () = {
    const fn unwind_safe<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
    unwind_safe::<SpecialWords>();
};

impl SpecialWords {
    /// The most words and spoken forms a list holds.
    pub const MAX_WORDS: usize = 1000;
    /// The most characters a word may have, spaces included.
    pub const MAX_CHARS: usize = 64;
    /// The most words separated by spaces an entry may have.
    pub const MAX_PARTS: usize = 5;
    /// The most tokens a spelling may take in a model's vocabulary. Longer ones are left out.
    pub const MAX_TOKENS: usize = 32;

    pub fn new() -> SpecialWords {
        SpecialWords::default()
    }

    /// Adds a word, or several separated by spaces that are favoured together ("Visual Studio
    /// Code"). Words of one or two letters or digits are refused, since favouring them would
    /// turn short ordinary words into them.
    pub fn add(&mut self, word: &str) -> Result<(), Rejection> {
        let word = normalize(word)?;
        check_letters(&word)?;
        self.insert(word)
    }

    /// Adds a word seen in code, a path or an identifier, which keeps it even when it has only
    /// one or two letters.
    pub fn add_code_word(&mut self, word: &str) -> Result<(), Rejection> {
        self.insert(normalize(word)?)
    }

    fn insert(&mut self, word: String) -> Result<(), Rejection> {
        check_characters(&word)?;
        if self.words.contains(&word) {
            return Err(Rejection::Duplicate);
        }
        self.check_room()?;
        self.words.push(word);
        Ok(())
    }

    /// Writes `written` wherever the transcript has `spoken` as whole words, whatever the case of
    /// its ASCII letters ("engine x", "Engine X" or "ENGINE X" for "Nginx"). A word given as its
    /// own spoken form comes out as spelled wherever it's in other capitals ("mysql" for
    /// "MySQL"). `spoken` follows the rules of [`SpecialWords::add`], and `written` those of
    /// [`SpecialWords::add_code_word`]. A spoken form stands for one word, so add them in order
    /// of priority. Adding a spoken form doesn't favour its word, which `add` does.
    pub fn add_spoken(&mut self, written: &str, spoken: &str) -> Result<(), Rejection> {
        let written = normalize(written)?;
        check_characters(&written)?;
        let spoken = normalize(spoken)?;
        check_letters(&spoken)?;
        check_characters(&spoken)?;
        let lower = spoken.to_ascii_lowercase();
        if self
            .spoken
            .iter()
            .any(|(_, s)| s.to_ascii_lowercase() == lower)
        {
            return Err(Rejection::Duplicate);
        }
        self.check_room()?;
        self.spoken.push((written, spoken));
        Ok(())
    }

    fn check_room(&self) -> Result<(), Rejection> {
        if self.len() == SpecialWords::MAX_WORDS {
            return Err(Rejection::ListFull);
        }
        Ok(())
    }

    /// Words and spoken forms in the list, which count together toward
    /// [`SpecialWords::MAX_WORDS`].
    pub fn len(&self) -> usize {
        self.words.len() + self.spoken.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn words(&self) -> impl Iterator<Item = &str> {
        self.words.iter().map(String::as_str)
    }

    /// Each word with a spoken form written as it, in the order they were added.
    pub fn spoken(&self) -> impl Iterator<Item = (&str, &str)> {
        self.spoken.iter().map(|(w, s)| (w.as_str(), s.as_str()))
    }

    pub fn boost(&self) -> Boost {
        self.boost
    }

    pub fn set_boost(&mut self, boost: Boost) {
        self.boost = boost;
    }

    pub fn fillers(&self) -> Option<Fillers> {
        self.fillers
    }

    /// Leaves these fillers out of transcripts, after spoken forms are written, or keeps every
    /// word with `None`, the default. A special word is never taken for a filler.
    pub fn set_fillers(&mut self, fillers: Option<Fillers>) {
        self.fillers = fillers;
    }

    /// The tagger that leaves out disfluencies, if one is set.
    pub fn disfluencies(&self) -> Option<&Arc<Tagger>> {
        self.disfluencies.as_ref().map(|t| &t.0)
    }

    /// Leaves out the disfluencies `tagger` finds, English fillers included whatever
    /// [`SpecialWords::set_fillers`] says, or none with `None`, the default. It runs once over
    /// each transcript, and in a stream once over each utterance when it ends, so an utterance's
    /// text stays tentative until then. A special word is never taken for one. The tagger is
    /// trained on English, so set it only for English speech.
    pub fn set_disfluencies(&mut self, tagger: Option<Arc<Tagger>>) {
        self.disfluencies = tagger.map(SharedTagger);
    }

    /// The guards that keep words from the cleanup, if they're set.
    pub fn guards(&self) -> Option<Guards> {
        self.guards
    }

    /// Keeps the words these guards protect from the fillers and disfluencies that go, or
    /// lets every stage delete what it finds with `None`, the default.
    pub fn set_guards(&mut self, guards: Option<Guards>) {
        self.guards = guards;
    }

    /// The rules that fix capitals and punctuation, if they're set.
    pub fn punctuation(&self) -> Option<Punctuation> {
        self.punctuation
    }

    /// Fixes capitals and punctuation once fillers and disfluencies have gone, or leaves them as
    /// the model wrote them with `None`, the default.
    pub fn set_punctuation(&mut self, punctuation: Option<Punctuation>) {
        self.punctuation = punctuation;
    }

    /// The spoken symbols written as characters, if they're set.
    pub fn symbols(&self) -> Option<Symbols> {
        self.symbols
    }

    /// Writes spoken symbols as characters inside runs that read as code, after spoken forms are
    /// written, so "engine dot rs" comes out as engine.rs and "a dot on the map" as said, or
    /// keeps them as words with `None`, the default. A run written so is never taken for a
    /// filler or a disfluency.
    pub fn set_symbols(&mut self, symbols: Option<Symbols>) {
        self.symbols = symbols;
    }

    /// The paths dictated paths snap to, if they're set.
    pub fn paths(&self) -> Option<&Arc<Paths>> {
        self.paths.as_ref().map(|p| &p.0)
    }

    /// Writes a dictated path that spells one of `paths`, or the end of one, as it's spelled
    /// there, so "source slash engine dot rs" comes out as src/engine.rs, or snaps none with
    /// `None`, the default. Paths snap the runs the spoken symbols find, so with paths set the
    /// English symbols are written whatever [`SpecialWords::set_symbols`] says.
    pub fn set_paths(&mut self, paths: Option<Arc<Paths>>) {
        self.paths = paths.map(SharedPaths);
    }
}

/// `word` with each run of whitespace as one space and none at its ends. It stops at the first
/// part or character past [`SpecialWords::MAX_PARTS`] and [`SpecialWords::MAX_CHARS`], so a long
/// input costs no more than a short one.
fn normalize(word: &str) -> Result<String, Rejection> {
    let mut out = String::new();
    let (mut chars, mut parts, mut space) = (0, 0, false);
    for c in word.chars() {
        if c.is_whitespace() {
            space = !out.is_empty();
            continue;
        }
        if space || out.is_empty() {
            if space {
                out.push(' ');
                chars += 1;
                space = false;
            }
            parts += 1;
            if parts > SpecialWords::MAX_PARTS {
                return Err(Rejection::TooLong);
            }
        }
        out.push(c);
        chars += 1;
        if chars > SpecialWords::MAX_CHARS {
            return Err(Rejection::TooLong);
        }
    }
    Ok(out)
}

/// Refuses text with fewer than three letters or digits.
fn check_letters(text: &str) -> Result<(), Rejection> {
    match text.chars().filter(|c| c.is_alphanumeric()).count() {
        0 => Err(Rejection::Empty),
        1 | 2 => Err(Rejection::TooShort),
        _ => Ok(()),
    }
}

/// Refuses text without a letter or digit, or with characters biasing doesn't support.
fn check_characters(text: &str) -> Result<(), Rejection> {
    if !text.chars().any(char::is_alphanumeric) {
        return Err(Rejection::Empty);
    }
    if text
        .chars()
        .any(|c| c.is_control() || is_combining(c) || is_unspaced_script(c))
    {
        return Err(Rejection::UnsupportedCharacters);
    }
    Ok(())
}

/// Combining marks, which a word should hold composed instead (NFC), as the models write it.
fn is_combining(c: char) -> bool {
    matches!(c, '\u{0300}'..='\u{036f}' | '\u{1ab0}'..='\u{1aff}' | '\u{1dc0}'..='\u{1dff}' | '\u{20d0}'..='\u{20ff}' | '\u{fe20}'..='\u{fe2f}')
}

/// Characters of scripts written without spaces between words (Chinese, Japanese, Thai, Lao,
/// Khmer and Myanmar), and full-width forms.
fn is_unspaced_script(c: char) -> bool {
    matches!(c, '\u{0e00}'..='\u{0eff}' | '\u{1000}'..='\u{109f}' | '\u{1780}'..='\u{17ff}' | '\u{3000}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{ff00}'..='\u{ffef}')
}

/// A special word that tokenizes to a single piece is one the model knows well, so it earns
/// this share of the bonus.
const SINGLE_PIECE_SHARE: f32 = 0.5;

/// The tree's root, where no special word is under way.
const ROOT: u32 = 0;
/// No node.
const NONE: u32 = u32::MAX;

#[derive(Debug, Clone)]
struct Node {
    /// (token, node), sorted by token.
    children: Vec<(u32, u32)>,
    /// The node of the longest proper suffix of this node's tokens that is in the tree.
    fail: u32,
    /// Tokens from the root.
    depth: u32,
    /// The deepest node among this one and those its failure links lead to where a special word
    /// ends, or `NONE`.
    output: u32,
}

/// Where a hypothesis stands in the matcher. Its last `depth(node)` tokens are the longest
/// special word under way, and `covered` marks those already in a completed word (bit `i` is
/// the token `i` places from the end), `half` those paid at a single-token word's share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MatchState {
    node: u32,
    covered: u64,
    half: u64,
}

impl MatchState {
    /// No special word under way.
    pub(crate) const START: MatchState = MatchState {
        node: ROOT,
        covered: 0,
        half: 0,
    };
}

/// Matches special words in a growing token sequence and keeps two kinds of bonus apart. The
/// committed bonus pays each token of a completed word once, at the word's weight, so
/// overlapping words ("New" and "New York") never pay a token twice. The provisional bonus pays
/// the tokens of the longest word under way that no completed word covers, and is given back
/// when that word dies.
#[derive(Debug, Clone)]
pub(crate) struct Matcher {
    nodes: Vec<Node>,
    /// Whether a word may end before each token of the vocabulary.
    boundary: Vec<bool>,
    /// The bonus for each token.
    bonus: f32,
}

fn mask(depth: u32) -> u64 {
    if depth >= 64 {
        u64::MAX
    } else {
        (1u64 << depth) - 1
    }
}

impl Matcher {
    /// A matcher of the token sequences `forms`, each starting with a word-start token and at
    /// most [`SpecialWords::MAX_TOKENS`] long.
    fn new(forms: &[Vec<u32>], tokenizer: &Tokenizer, bonus: f32) -> Matcher {
        let mut nodes = vec![Node {
            children: Vec::new(),
            fail: ROOT,
            depth: 0,
            output: NONE,
        }];
        for form in forms {
            debug_assert!(form.len() <= SpecialWords::MAX_TOKENS);
            let mut node = ROOT;
            for &token in form {
                node = match child(&nodes, node, token) {
                    Some(c) => c,
                    None => {
                        let new = nodes.len() as u32;
                        let depth = nodes[node as usize].depth + 1;
                        nodes.push(Node {
                            children: Vec::new(),
                            fail: ROOT,
                            depth,
                            output: NONE,
                        });
                        let children = &mut nodes[node as usize].children;
                        let at = children.partition_point(|&(t, _)| t < token);
                        children.insert(at, (token, new));
                        new
                    }
                };
            }
            nodes[node as usize].output = node;
        }
        // Failure and output links, breadth first, as Aho-Corasick builds them.
        let mut queue: VecDeque<u32> = nodes[ROOT as usize]
            .children
            .iter()
            .map(|&(_, c)| c)
            .collect();
        while let Some(node) = queue.pop_front() {
            let fail_output = nodes[nodes[node as usize].fail as usize].output;
            if nodes[node as usize].output == NONE {
                nodes[node as usize].output = fail_output;
            }
            for (token, c) in nodes[node as usize].children.clone() {
                let mut f = nodes[node as usize].fail;
                let fail = loop {
                    if let Some(next) = child(&nodes, f, token).filter(|&n| n != c) {
                        break next;
                    }
                    if f == ROOT {
                        break ROOT;
                    }
                    f = nodes[f as usize].fail;
                };
                nodes[c as usize].fail = fail;
                queue.push_back(c);
            }
        }
        Matcher {
            nodes,
            boundary: (0..tokenizer.len() as u32)
                .map(|id| tokenizer.is_word_boundary(id))
                .collect(),
            bonus,
        }
    }

    fn is_boundary(&self, token: u32) -> bool {
        self.boundary.get(token as usize).copied().unwrap_or(true)
    }

    fn depth(&self, node: u32) -> u32 {
        self.nodes[node as usize].depth
    }

    /// The provisional bonus a hypothesis in state `s` holds.
    fn provisional(&self, s: &MatchState) -> f32 {
        self.bonus * (self.depth(s.node) - s.covered.count_ones()) as f32
    }

    /// Completes the deepest word that ends where `s` stands, and returns what it adds to the
    /// committed bonus, which is its weight for each of its tokens not covered yet, and the rest
    /// of it for tokens a single-token word covered at its share.
    fn commit(&self, s: &mut MatchState) -> f32 {
        let output = self.nodes[s.node as usize].output;
        if output == NONE {
            return 0.0;
        }
        let depth = self.depth(output);
        let window = mask(depth);
        let new = window & !s.covered;
        s.covered |= window;
        if depth == 1 {
            s.half |= new;
            new.count_ones() as f32 * self.bonus * SINGLE_PIECE_SHARE
        } else {
            let upgraded = window & s.half;
            s.half &= !window;
            (new.count_ones() as f32 + upgraded.count_ones() as f32 * (1.0 - SINGLE_PIECE_SHARE))
                * self.bonus
        }
    }

    /// The node after `token` from `node`, following failure links.
    fn goto(&self, mut node: u32, token: u32) -> u32 {
        loop {
            if let Some(c) = child(&self.nodes, node, token) {
                return c;
            }
            if node == ROOT {
                return ROOT;
            }
            node = self.nodes[node as usize].fail;
        }
    }

    /// The state after `token`, and the change in the bonus the hypothesis holds, which is what
    /// words completed before a word boundary commit, plus the change in provisional bonus.
    pub(crate) fn step(&self, s: MatchState, token: u32) -> (MatchState, f32) {
        let before = self.provisional(&s);
        let mut s = s;
        let committed = if self.is_boundary(token) {
            self.commit(&mut s)
        } else {
            0.0
        };
        let node = self.goto(s.node, token);
        let window = mask(self.depth(node));
        let next = MatchState {
            node,
            covered: (s.covered << 1) & window,
            half: (s.half << 1) & window,
        };
        (next, committed + self.provisional(&next) - before)
    }

    /// The change in bonus when the audio ends in state `s`. A word that ends there completes,
    /// and the rest of the provisional bonus goes.
    pub(crate) fn finish(&self, s: MatchState) -> f32 {
        let before = self.provisional(&s);
        let mut s = s;
        self.commit(&mut s) - before
    }

    /// The change in bonus of every token that neither continues nor starts a special word from
    /// `s`, for word boundaries and for other tokens. [`Matcher::special_tokens`] lists the rest.
    pub(crate) fn default_steps(&self, s: MatchState) -> (f32, f32) {
        let before = self.provisional(&s);
        let mut committed = s;
        (self.commit(&mut committed) - before, -before)
    }

    /// The tokens that continue a special word from `s` or start one, perhaps with repeats.
    pub(crate) fn special_tokens(&self, s: MatchState) -> impl Iterator<Item = u32> + '_ {
        let mut node = Some(s.node);
        std::iter::from_fn(move || {
            let n = node?;
            node = (n != ROOT).then(|| self.nodes[n as usize].fail);
            Some(self.nodes[n as usize].children.iter().map(|&(t, _)| t))
        })
        .flatten()
    }
}

fn child(nodes: &[Node], node: u32, token: u32) -> Option<u32> {
    let children = &nodes[node as usize].children;
    children
        .binary_search_by_key(&token, |&(t, _)| t)
        .ok()
        .map(|i| children[i].1)
}

/// One spelling of a special word, for word spotting.
#[derive(Debug, Clone)]
pub(crate) struct Form {
    /// The spelling's tokens.
    pub tokens: Vec<u32>,
    /// The column of each token in [`score_row`]'s rows.
    columns: Vec<usize>,
    /// The bonus for spotting it.
    bonus: f32,
    /// How much a spotting of it must beat the greedy words by.
    margin: f32,
}

impl Form {
    /// The column in [`score_row`]'s rows of alignment state `s`. The even states are blanks
    /// (before, between and after the tokens), the odd ones the tokens.
    fn column(&self, s: usize) -> usize {
        if s.is_multiple_of(2) {
            1
        } else {
            self.columns[s / 2]
        }
    }

    /// Whether state `s` may follow state `s - 2`, skipping the blank between two different
    /// tokens.
    fn may_skip(&self, s: usize) -> bool {
        !s.is_multiple_of(2) && s >= 3 && self.tokens[s / 2] != self.tokens[s / 2 - 1]
    }
}

/// Special words and spoken forms split into one model's tokens, ready for decoding.
#[derive(Debug, Clone)]
pub(crate) struct Compiled {
    pub matcher: Matcher,
    pub forms: Vec<Form>,
    /// The tokens of all forms, sorted. Word spotting reads their logits.
    pub tokens: Vec<u32>,
    pub boost: Boost,
    /// The spoken forms to write as their words after decoding.
    pub spoken: Spoken,
    /// The fillers to leave out after that.
    pub fillers: Option<Fillers>,
    /// The tagger that leaves out disfluencies, fillers included, in place of `fillers`.
    pub disfluencies: Option<Arc<Tagger>>,
    /// The guards that keep words from either.
    pub guards: Option<Guards>,
    /// The capitals and punctuation to fix after them.
    pub punctuation: Option<Punctuation>,
    /// The spoken symbols to write as characters after spoken forms are written, and the paths
    /// to snap to.
    pub symbols: Option<Symbols>,
    pub paths: Option<Arc<Paths>>,
    /// The special words and spoken forms' words, which keep their spelling.
    pub protected: Protected,
}

impl Compiled {
    /// Splits the words and spoken forms into the tokenizer's tokens, and lists the words and
    /// forms the model can't use.
    pub fn new(
        words: &SpecialWords,
        tokenizer: &Tokenizer,
    ) -> (Compiled, Vec<(String, Rejection)>) {
        let boost = words.boost;
        let mut forms: Vec<Vec<u32>> = Vec::new();
        let mut letters: Vec<usize> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut favour = |tokens: Vec<u32>, spelling: &str| {
            if seen.insert(tokens.clone()) {
                forms.push(tokens);
                letters.push(spelling.chars().filter(|c| c.is_alphanumeric()).count());
            }
        };
        let mut unusable = Vec::new();
        for word in words.words() {
            let mut problem = None;
            let mut usable = false;
            for spelling in [word.to_string(), capitalized(word)] {
                match spell(tokenizer, &spelling, true) {
                    Ok(tokens) => {
                        usable = true;
                        favour(tokens, &spelling);
                    }
                    Err(e) => problem = Some(worse(problem, e)),
                }
            }
            if !usable {
                unusable.push((
                    word.to_string(),
                    problem.unwrap_or(Rejection::NotInVocabulary),
                ));
            }
        }
        let mut spoken = Spoken::default();
        for (written, form) in words.spoken() {
            let word = match spell(tokenizer, written, false) {
                Ok(tokens) => tokens,
                Err(e) => {
                    unusable.push((form.to_string(), e));
                    continue;
                }
            };
            // The rewrite matches the form in any capitals, and decoding favours these.
            let mut problem = None;
            let mut usable = false;
            for variant in capitalizations(form) {
                match spell(tokenizer, &variant, true) {
                    Ok(tokens) => {
                        usable = true;
                        favour(tokens, &variant);
                    }
                    Err(e) => problem = Some(worse(problem, e)),
                }
            }
            if usable {
                let word = spoken.add_word(written, word);
                spoken.insert(form, word);
            } else {
                unusable.push((
                    form.to_string(),
                    problem.unwrap_or(Rejection::NotInVocabulary),
                ));
            }
        }
        let matcher = if forms.is_empty() {
            Matcher {
                nodes: Vec::new(),
                boundary: Vec::new(),
                bonus: boost.bonus,
            }
        } else {
            Matcher::new(&forms, tokenizer, boost.bonus)
        };
        let mut tokens: Vec<u32> = forms.iter().flatten().copied().collect();
        tokens.sort_unstable();
        tokens.dedup();
        let forms = forms
            .into_iter()
            .zip(letters)
            .map(|(t, letters)| {
                let share = if t.len() == 1 {
                    SINGLE_PIECE_SHARE
                } else {
                    1.0
                };
                let missing = Boost::SHORT_WORD_LETTERS.saturating_sub(letters);
                Form {
                    margin: boost.spotting_margin + boost.short_word_margin * missing as f32,
                    columns: t
                        .iter()
                        .map(|id| 2 + tokens.binary_search(id).expect("a form's token is listed"))
                        .collect(),
                    bonus: boost.spotting_bonus * t.len() as f32 * share,
                    tokens: t,
                }
            })
            .collect();
        let paths = words.paths().cloned();
        let symbols =
            (words.symbols).or_else(|| paths.as_ref().and_then(|_| Symbols::for_language("en")));
        let protected =
            Protected::new((words.words()).chain(words.spoken().map(|(written, _)| written)));
        (
            Compiled {
                matcher,
                forms,
                tokens,
                boost,
                spoken,
                fillers: words.fillers,
                disfluencies: words.disfluencies().cloned(),
                guards: words.guards,
                punctuation: words.punctuation,
                symbols,
                paths,
                protected: match symbols {
                    Some(_) => protected.with_code_words(),
                    None => protected,
                },
            },
            unusable,
        )
    }

    /// Whether there's nothing to favour, rewrite or leave out.
    pub fn is_empty(&self) -> bool {
        self.forms.is_empty() && self.spoken.is_empty() && !self.cleans() && self.symbols.is_none()
    }

    /// Whether a hesitation inside a run of spoken symbols goes with it, as it does when the
    /// list leaves out fillers.
    fn hesitations_go(&self) -> bool {
        self.fillers.is_some() || self.disfluencies.is_some()
    }

    /// The runs of a transcript's words `texts` to write as code, if spoken symbols are.
    pub fn code_runs(&self, texts: &[&str]) -> Vec<crate::symbols::Join> {
        match self.symbols {
            Some(symbols) => symbols.plan(texts, self.hesitations_go(), self.paths.as_deref()),
            None => Vec::new(),
        }
    }

    /// The first of a stream's words `texts`, which end with the first that may still change,
    /// from which a run of spoken symbols could still go on past them, or none.
    pub fn code_open_from(&self, texts: &[&str]) -> Option<usize> {
        (self.symbols).and_then(|s| s.open_from(texts, self.hesitations_go()))
    }

    /// `tokens` with the spoken symbols of code-like runs written as characters and dictated
    /// paths snapped, if spoken symbols are written. A run's new tokens share its frames.
    pub fn write_symbols(&self, tokenizer: &Tokenizer, tokens: Vec<Token>) -> Vec<Token> {
        if self.symbols.is_none() {
            return tokens;
        }
        crate::symbols::rewrite(
            tokenizer,
            tokens,
            |t| t.id,
            |texts| self.code_runs(texts),
            spread,
        )
    }

    /// The first token of `ids` before token `frontier` from which a spoken form, an entry's word
    /// or a special word could still be under way, given that the tokens from `frontier` on may
    /// still change, or none. A special word may have begun in the settled text whose `context`
    /// this is, and then it's the first token.
    pub fn open_before(
        &self,
        tokenizer: &Tokenizer,
        ids: &[u32],
        frontier: usize,
        context: &Context,
    ) -> Option<usize> {
        let spoken = self.spoken.open_before(tokenizer, ids, frontier);
        let spans = crate::fillers::words(tokenizer, &ids[..frontier]);
        let texts: Vec<String> = (spans.iter())
            .map(|s| {
                tokenizer
                    .decode_raw(&ids[s.clone()])
                    .trim_start()
                    .to_string()
            })
            .collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let special = (self.protected.open_before(context, &texts)).map(|k| spans[k].start);
        spoken.into_iter().chain(special).min()
    }

    /// Whether the list leaves out fillers or disfluencies, or fixes punctuation.
    pub fn cleans(&self) -> bool {
        self.fillers.is_some() || self.disfluencies.is_some() || self.punctuation.is_some()
    }

    /// The edits of `texts`, the words after a text that can't change, whose `context` this is.
    /// When `whole` is a finished utterance or transcript, they delete the tagger's disfluencies
    /// and the guards read ten words ahead. A stream's text so far loses only its fillers, and
    /// the guards read three. Then capitals and punctuation are fixed.
    pub fn edits(&self, context: &Context, texts: &[&str], whole: bool) -> Vec<Edit> {
        self.edits_with_end(context, texts, whole).0
    }

    /// Returns the edits and whether the punctuation rules dropped the last period.
    pub fn edits_with_end(
        &self,
        context: &Context,
        texts: &[&str],
        whole: bool,
    ) -> (Vec<Edit>, bool) {
        let guards = (self.guards).map(|g| if whole { g } else { g.streamed() });
        let guards = guards.as_ref();
        let protected = &self.protected;
        // With the punctuation rules on, they decide every comma.
        let pause_commas = self.punctuation.is_none();
        let fillers = |fillers: Fillers| {
            fillers.plan_guarded(context, texts, protected, guards, pause_commas)
        };
        let mut edits = match (&self.disfluencies, self.fillers) {
            (Some(tagger), _) if whole => tagger.plan(texts, protected, guards, pause_commas),
            // A tagger reads a whole utterance, and until it ends only the fillers go.
            (Some(_), _) => fillers(Fillers::for_language("en").expect("English has fillers")),
            (None, Some(f)) => fillers(f),
            (None, None) => vec![Edit::Keep; texts.len()],
        };
        let dropped_period = self.punctuation.as_ref().is_some_and(|punctuation| {
            let special = protected.words(context.tail(), texts);
            punctuation.fix(texts, &mut edits, context, &special)
        });
        (edits, dropped_period)
    }

    /// `tokens` with the fillers, or the fillers and disfluencies, left out, if any are to go,
    /// and capitals and punctuation fixed. A word's new tokens share its frames.
    pub fn remove_fillers(&self, tokenizer: &Tokenizer, tokens: Vec<Token>) -> Vec<Token> {
        if !self.cleans() {
            return tokens;
        }
        let context = Context::default();
        let plan = |texts: &[&str]| self.edits(&context, texts, true);
        crate::fillers::rewrite(tokenizer, tokens, |t| t.id, plan, spread)
    }
}

/// Tokens `ids` written in place of `word`, spread over its frames as [`place`] puts them, the
/// last lasting to its end.
fn spread(word: &[Token], ids: Vec<u32>) -> Vec<Token> {
    let (first, last) = (word[0], word[word.len() - 1]);
    let frame = |k| place(first.frame as usize, last.frame as usize, ids.len(), k) as u32;
    let end = last.frame + last.duration;
    (ids.iter().enumerate())
        .map(|(k, &id)| Token {
            id,
            frame: frame(k),
            duration: if k + 1 < ids.len() { frame(k + 1) } else { end } - frame(k),
        })
        .collect()
}

/// `spelling`'s tokens, if the model's vocabulary spells it in at most
/// [`SpecialWords::MAX_TOKENS`]. A spelling to favour can't use a written-only piece, which the
/// model never emits, and one only written can.
fn spell(tokenizer: &Tokenizer, spelling: &str, favoured: bool) -> Result<Vec<u32>, Rejection> {
    let tokens = tokenizer.encode(spelling);
    let emitted = |t: &u32| !tokenizer.is_written_only(*t);
    if tokens.is_empty()
        || tokenizer.decode(&tokens) != spelling
        || favoured && !tokens.iter().all(emitted)
    {
        Err(Rejection::NotInVocabulary)
    } else if tokens.len() > SpecialWords::MAX_TOKENS {
        Err(Rejection::TooManyTokens)
    } else {
        Ok(tokens)
    }
}

/// The rejection to report of `problem` and `e`, where too many tokens says more than a missing
/// spelling.
fn worse(problem: Option<Rejection>, e: Rejection) -> Rejection {
    match problem {
        Some(Rejection::TooManyTokens) => Rejection::TooManyTokens,
        _ => e,
    }
}

/// `text` with its first letter capitalized.
fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// A spoken form as given, with its first letter capitalized and in title case, each once.
fn capitalizations(form: &str) -> Vec<String> {
    let title = form
        .split(' ')
        .map(capitalized)
        .collect::<Vec<_>>()
        .join(" ");
    let mut out: Vec<String> = Vec::new();
    for variant in [form.to_string(), capitalized(form), title] {
        if !out.contains(&variant) {
            out.push(variant);
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// "▁ku" 1, "be" 2, "ctl" 3, "▁cube" 4, "▁control" 5, "▁the" 6, "," 7, "▁Ku" 8, "▁ng" 9,
    /// "inx" 10, "▁" 11, "▁New" 42, "▁York" 43, "▁city" 44, "s" 47, "▁C" 58, "be." 59, "." 60,
    /// "—" 61, "'s" 62, "-" 63, plus letters and merges.
    pub(crate) fn tokenizer() -> Tokenizer {
        let json = r##"{"added_tokens":[{"id":0,"content":"<blank>","special":true}],
            "model":{"type":"BPE","vocab":{"<blank>":0,"▁ku":1,"be":2,"ctl":3,"▁cube":4,"▁control":5,"▁the":6,",":7,"▁Ku":8,"▁ng":9,"inx":10,"▁":11,
              "k":12,"u":13,"b":14,"e":15,"c":16,"t":17,"l":18,"K":19,"n":20,"g":21,"i":22,"x":23,"o":24,"r":25,"h":26,"▁k":27,"▁K":28,"▁n":29,"▁c":30,"▁t":31,"ct":32,"▁co":33,"▁con":34,"ro":35,"▁cu":36,"nt":37,"ntro":38,"ntrol":39,"in":40,"▁th":41,
              "▁New":42,"▁York":43,"▁city":44,"▁Ne":45,"w":46,"s":47,"N":48,"Y":49,"▁N":50,"▁Y":51,"▁Yo":52,"▁Yor":53,"▁ci":54,"▁cit":55,"y":56,"C":57,"▁C":58,"be.":59,".":60,"—":61,"'s":62,"-":63,
              "p":64,"a":65,"+":66,"#":67,"▁p":68,"▁pl":69,"▁plu":70,"▁plus":71,"▁s":72,"▁sh":73,"▁sha":74,"▁shar":75,"▁sharp":76,"’s":77,"U":78,"m":79},
              "merges":[["▁","k"],["▁k","u"],["b","e"],["c","t"],["ct","l"],["▁","K"],["▁K","u"],["▁","n"],["▁n","g"],["i","n"],["in","x"],
                ["▁","c"],["▁c","u"],["▁cu","be"],["▁c","o"],["▁co","n"],["n","t"],["r","o"],["nt","ro"],["ntro","l"],["▁con","trol"],["▁","t"],["▁t","h"],["▁th","e"],
                ["▁","N"],["▁N","e"],["▁Ne","w"],["▁","Y"],["▁Y","o"],["▁Yo","r"],["▁Yor","k"],["▁c","i"],["▁ci","t"],["▁cit","y"],["▁","C"],
                ["▁","p"],["▁p","l"],["▁pl","u"],["▁plu","s"],["▁","s"],["▁s","h"],["▁sh","a"],["▁sha","r"],["▁shar","p"]]}}"##;
        Tokenizer::from_json(json.as_bytes()).unwrap()
    }

    pub(crate) fn special(words: &[&str]) -> SpecialWords {
        let mut list = SpecialWords::new();
        for w in words {
            list.add_code_word(w).unwrap();
        }
        list
    }

    #[test]
    fn fillers_go_from_a_transcript_and_the_words_left_keep_their_frames() {
        let tok = tokenizer();
        let mut words = SpecialWords::new();
        words.set_fillers(Fillers::for_language("en"));
        let (c, _) = Compiled::new(&words, &tok);
        let token = |id, frame| Token {
            id,
            frame,
            duration: 1,
        };
        // "Uh, new the the city." becomes "New the city.", "uh" on frame 0 and "new" on 2.
        let heard = vec![
            token(11, 0),
            token(78, 0),
            token(26, 0),
            token(7, 1),
            token(29, 2),
            token(15, 2),
            token(46, 3),
            token(6, 4),
            token(6, 5),
            token(44, 6),
            token(60, 6),
        ];
        assert_eq!(
            tok.decode(&heard.iter().map(|t| t.id).collect::<Vec<_>>()),
            "Uh, new the the city."
        );
        let out = c.remove_fillers(&tok, heard.clone());
        let new = Token {
            id: 42,
            frame: 2,
            duration: 2,
        };
        assert_eq!(out, vec![new, token(6, 5), token(44, 6), token(60, 6)]);
        // Without fillers to remove, the transcript stays as decoded.
        let (c, _) = Compiled::new(&SpecialWords::new(), &tok);
        assert_eq!(c.remove_fillers(&tok, heard.clone()), heard);
    }

    #[test]
    fn disfluencies_go_from_a_transcript_and_special_words_stay() {
        let tok = tokenizer();
        let token = |id, frame| Token {
            id,
            frame,
            duration: 1,
        };
        // "the uh the city", "uh" on frame 1.
        let heard = vec![
            token(6, 0),
            token(11, 1),
            token(13, 1),
            token(26, 1),
            token(6, 2),
            token(44, 3),
        ];
        let tagger =
            |threshold| crate::disfluency::tests::tiny(threshold, 128, crate::Precision::F32);
        // At a threshold no probability reaches, the fillers go, whatever `set_fillers` says.
        let mut words = SpecialWords::new();
        words.set_disfluencies(Some(tagger(2.0)));
        let (c, _) = Compiled::new(&words, &tok);
        assert_eq!(
            c.remove_fillers(&tok, heard.clone()),
            [token(6, 2), token(44, 3)]
        );
        // At one every probability reaches, only the special word stays.
        let mut words = special(&["city"]);
        words.set_disfluencies(Some(tagger(0.0)));
        let (c, _) = Compiled::new(&words, &tok);
        assert_eq!(c.remove_fillers(&tok, heard), [token(44, 3)]);
        // Lists are equal when they share the tagger.
        let shared = tagger(2.0);
        let (mut a, mut b) = (SpecialWords::new(), SpecialWords::new());
        a.set_disfluencies(Some(shared.clone()));
        b.set_disfluencies(Some(shared));
        assert_eq!(a, b);
        b.set_disfluencies(Some(tagger(2.0)));
        assert_ne!(a, b);
    }

    #[test]
    fn punctuation_is_fixed_after_the_fillers_and_decides_every_comma() {
        let tok = tokenizer();
        let text = |words: &SpecialWords, text: &str| {
            let (c, _) = Compiled::new(words, &tok);
            let list: Vec<&str> = text.split(' ').collect();
            Fillers::text(&list, &c.edits(&Context::default(), &list, true))
        };
        let mut words = SpecialWords::new();
        words.set_fillers(Fillers::for_language("en"));
        let wide = Punctuation::for_language("en").map(Punctuation::joining_more);
        words.set_punctuation(wide);
        assert_eq!(
            text(
                &words,
                "so i think we need the, uh, patch. Release. That is due"
            ),
            "so I think we need the patch release that is due"
        );
        // Alone, the punctuation still runs, and it keeps a comma a clause can end on.
        let mut words = SpecialWords::new();
        words.set_punctuation(Punctuation::for_language("en"));
        assert_eq!(text(&words, "we need, um, a way"), "we need, um, a way");
    }

    #[test]
    fn punctuation_keeps_special_words_and_settled_text() {
        let tok = tokenizer();
        let mut words = SpecialWords::new();
        words.add("Ada").unwrap();
        words.add("GitHub").unwrap();
        words.set_punctuation(Punctuation::for_language("en"));
        let (c, _) = Compiled::new(&words, &tok);
        let text = |context: &Context, text: &str| {
            let list: Vec<&str> = text.split(' ').collect();
            Fillers::text(&list, &c.edits(context, &list, true))
        };
        let start = Context::default();
        assert_eq!(
            text(&start, "I'll call the. Ada team."),
            "I'll call the Ada team."
        );
        assert_eq!(
            text(&start, "We push to the. GitHub repo."),
            "We push to the GitHub repo."
        );
        // A period that settled stays, so the next word keeps its capital.
        let settled = Context::after("we need a patch.");
        assert_eq!(text(&settled, "Release. That is"), "Release. That is");
        assert_eq!(
            text(&start, "a patch. Release. That is"),
            "a patch release. That is"
        );
        let settled = Context::after("I'll take the.");
        assert_eq!(text(&settled, "Red one."), "Red one.");
    }

    #[test]
    fn punctuation_follows_a_settled_period_but_waits_for_a_pause() {
        let mut words = special(&["rustfmt"]);
        words.set_punctuation(Punctuation::for_language("en"));
        let (list, _) = Compiled::new(&words, &tokenizer());
        let fix = |context: Context, text: &str| {
            let parts: Vec<_> = text.split_whitespace().collect();
            Fillers::text(&parts, &list.edits(&context, &parts, false))
        };
        let previous = "The build is done.";
        let pending = Context::after_carried(previous, "");
        assert_eq!(fix(pending, "we can ship"), "we can ship");
        assert_eq!(fix(Context::after(previous), "rustfmt ran"), "rustfmt ran");
        let settled = Context::after_carried("Done.", previous);
        assert_eq!(fix(settled, "we can ship"), "We can ship");
    }

    #[test]
    fn a_spoken_forms_word_stays_whole_when_fillers_go() {
        let tok = tokenizer();
        let mut words = SpecialWords::new();
        words.set_fillers(Fillers::for_language("en"));
        words.add_spoken("New um", "cube control").unwrap();
        let (c, _) = Compiled::new(&words, &tok);
        let tokens: Vec<Token> = (tok.encode("cube control").into_iter().enumerate())
            .map(|(i, id)| Token {
                id,
                frame: i as u32,
                duration: 1,
            })
            .collect();
        let written = c.spoken.rewrite(&tok, tokens);
        let out = c.remove_fillers(&tok, written);
        let ids: Vec<u32> = out.iter().map(|t| t.id).collect();
        assert_eq!(tok.decode(&ids), "New um");
    }

    #[test]
    fn a_leading_filler_goes_before_a_spoken_forms_word_as_before_its_spoken_words() {
        let tok = tokenizer();
        let taggers = [
            Arc::new(Tagger::hand_written()),
            crate::disfluency::tests::tiny(2.0, 128, crate::Precision::F32),
        ];
        for tagger in taggers {
            let mut spoken = SpecialWords::new();
            spoken
                .add_spoken("src/engine.rs", "source slash engine dot rs")
                .unwrap();
            // The speech model may write the word itself when it's a special word.
            for mut words in [spoken, special(&["src/engine.rs"])] {
                words.set_disfluencies(Some(tagger.clone()));
                words.set_guards(Guards::for_language("en"));
                let (c, _) = Compiled::new(&words, &tok);
                let clean = |text: &str| {
                    let list: Vec<&str> = text.split(' ').collect();
                    Fillers::text(&list, &c.edits(&Context::default(), &list, true))
                };
                for (heard, written, want) in [
                    (
                        "So in source slash engine dot rs in the loop function,",
                        "So in src/engine.rs in the loop function,",
                        "In {} in the loop function,",
                    ),
                    (
                        "Um, so in source slash engine dot rs the loop runs.",
                        "Um, so in src/engine.rs the loop runs.",
                        "In {} the loop runs.",
                    ),
                    (
                        "Well, um, in source slash engine dot rs it loops.",
                        "Well, um, in src/engine.rs it loops.",
                        "In {} it loops.",
                    ),
                ] {
                    let path = "source slash engine dot rs";
                    assert_eq!(clean(heard), want.replace("{}", path), "{heard:?}");
                    assert_eq!(
                        clean(written),
                        want.replace("{}", "src/engine.rs"),
                        "{written:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn written_only_pieces_decode_keep_their_frames_and_are_never_favoured() {
        let tok = tokenizer();
        // Every written-only piece comes after the vocabulary and decodes to its character.
        let written: Vec<u32> = (tok.len() as u32..)
            .take_while(|&id| tok.is_written_only(id))
            .collect();
        assert!(written.len() > 10);
        for &id in &written {
            let text = tok.decode_raw(&[id]);
            assert_eq!(text.chars().count(), 1, "{id}");
            assert_eq!(tok.encode_continuation(&text), [id]);
        }
        assert!(!tok.is_written_only(tok.len() as u32 + written.len() as u32));
        assert!(!tok.is_written_only(5));
        // The test vocabulary has no "_", so "kube_ctl" needs one.
        let underscore = tok.encode_continuation("_")[0];
        assert!(written.contains(&underscore));
        let mut words = SpecialWords::new();
        words.add_code_word("kube_ctl").unwrap();
        words.add_spoken("kube_ctl", "cube control").unwrap();
        let (c, unusable) = Compiled::new(&words, &tok);
        // Never favoured, so the decoders can't emit one.
        assert_eq!(
            unusable,
            vec![("kube_ctl".to_string(), Rejection::NotInVocabulary)]
        );
        assert!(c.tokens.iter().all(|&t| !tok.is_written_only(t)));
        let forms = c.forms.iter().flat_map(|f| f.tokens.iter());
        assert!(forms.copied().all(|t| !tok.is_written_only(t)));
        // Written for its spoken form, on the frames the form took.
        let token = |id, frame| Token {
            id,
            frame,
            duration: 1,
        };
        let heard = vec![token(6, 0), token(4, 3), token(5, 6), token(6, 9)];
        let out = c.spoken.rewrite(&tok, heard);
        let ids: Vec<u32> = out.iter().map(|t| t.id).collect();
        assert_eq!(tok.decode(&ids), "the kube_ctl the");
        let mark = out.iter().find(|t| t.id == underscore).unwrap();
        assert!((3..=6).contains(&mark.frame));
        assert_eq!(out.last().unwrap().frame, 9);
    }

    #[test]
    fn words_split_into_tokens_in_both_spellings() {
        let tok = tokenizer();
        assert_eq!(tok.encode("kubectl"), vec![1, 2, 3]);
        assert_eq!(tok.encode("Kubectl nginx"), vec![8, 2, 3, 9, 10]);
        let mut words = SpecialWords::new();
        assert_eq!(words.add("kubectl"), Ok(()));
        assert_eq!(words.add("ng"), Err(Rejection::TooShort));
        assert_eq!(words.add("nginx"), Ok(()));
        assert_eq!(words.add_code_word("Zing "), Ok(()));
        assert_eq!(words.len(), 3);
        let (c, unusable) = Compiled::new(&words, &tok);
        let forms: Vec<&[u32]> = c.forms.iter().map(|f| f.tokens.as_slice()).collect();
        assert_eq!(
            forms,
            vec![&[1, 2, 3][..], &[8, 2, 3], &[9, 10], &[50, 21, 10]]
        );
        // The vocabulary has no "Z", so "Zing" has no spelling the model can use.
        assert_eq!(
            unusable,
            vec![("Zing".to_string(), Rejection::NotInVocabulary)]
        );
        assert_eq!(c.tokens, vec![1, 2, 3, 8, 9, 10, 21, 50]);
    }

    #[test]
    fn lists_and_settings_refuse_what_they_cant_hold() {
        let mut words = SpecialWords::new();
        assert_eq!(words.add("  "), Err(Rejection::Empty));
        assert_eq!(words.add("--"), Err(Rejection::Empty));
        assert_eq!(words.add_code_word("rg"), Ok(()));
        assert_eq!(words.add_code_word("rg"), Err(Rejection::Duplicate));
        assert_eq!(words.add(&"x".repeat(65)), Err(Rejection::TooLong));
        assert_eq!(words.add("a b c d e f"), Err(Rejection::TooLong));
        assert_eq!(
            words.add(&"word ".repeat(1_000_000)),
            Err(Rejection::TooLong)
        );
        assert_eq!(
            words.add_code_word(&"x".repeat(10_000_000)),
            Err(Rejection::TooLong)
        );
        assert_eq!(
            normalize("  Visual \t Studio\nCode  "),
            Ok("Visual Studio Code".to_string())
        );
        assert_eq!(normalize(&"x".repeat(64)).map(|w| w.len()), Ok(64));
        assert_eq!(normalize("a b c d e"), Ok("a b c d e".to_string()));
        assert_eq!(
            words.add("cafe\u{301}"),
            Err(Rejection::UnsupportedCharacters)
        );
        assert_eq!(words.add("東京都"), Err(Rejection::UnsupportedCharacters));
        assert_eq!(
            words.add("tab\tbed\u{7}"),
            Err(Rejection::UnsupportedCharacters)
        );
        assert_eq!(words.add("café"), Ok(()));
        for i in words.len()..SpecialWords::MAX_WORDS {
            words.add(&format!("word{i}")).unwrap();
        }
        assert_eq!(words.add("another"), Err(Rejection::ListFull));

        assert!(Boost::new(1.5, 4, 4.0, 2.0).is_ok());
        assert!(Boost::new(f32::NAN, 4, 4.0, 2.0).is_err());
        assert!(Boost::new(1.5, 4, f32::INFINITY, 2.0).is_err());
        assert!(Boost::new(1.5, 4, 4.0, -1.0).is_err());
        assert!(Boost::new(-0.5, 4, 4.0, 2.0).is_err());
        assert!(Boost::new(1.5, 0, 4.0, 2.0).is_err());
        assert!(Boost::new(1.5, usize::MAX, 4.0, 2.0).is_err());
        assert_eq!(Boost::new(1.5, 4, 4.0, 2.0).unwrap(), Boost::default());
    }

    /// The committed bonus after `tokens` and the end of the audio, and the bonus held before the
    /// end, in units of the bonus per token.
    fn walk(m: &Matcher, tokens: &[u32]) -> (f32, f32) {
        let mut s = MatchState::START;
        let mut held = 0.0;
        for &t in tokens {
            let (next, delta) = m.step(s, t);
            s = next;
            held += delta;
        }
        ((held + m.finish(s)) / m.bonus, held / m.bonus)
    }

    #[test]
    fn the_matcher_pays_each_token_of_a_completed_word_once() {
        let tok = tokenizer();
        let half = SINGLE_PIECE_SHARE;
        // (entries, tokens, final bonus, bonus held before the end), in bonuses per token.
        let cases: &[(&[&str], &[u32], f32, f32)] = &[
            (&["kubectl"], &[1, 2, 3, 6], 3.0, 3.0),
            (&["kubectl"], &[1, 2, 3], 3.0, 3.0),
            (&["kubectl"], &[1, 2, 3, 7, 6], 3.0, 3.0),
            // Left before the end, or the word goes on with letters, so it's taken back.
            (&["kubectl"], &[1, 2, 6], 0.0, 0.0),
            (&["kubectl"], &[1, 2], 0.0, 2.0),
            (&["kubectl"], &[1, 2, 3, 47], 0.0, 0.0),
            // A new special word right where another was left.
            (&["kubectl"], &[1, 2, 8, 2, 3], 3.0, 3.0),
            // "New" doesn't block "New York", and the shared token is paid once, fully.
            (&["New", "New York"], &[42, 43, 6], 2.0, 2.0),
            (&["New", "New York"], &[42, 6], half, half),
            (&["New", "New York"], &[42, 43], 2.0, 1.0 + half),
            // A word that ends inside a longer one that dies keeps its own bonus.
            (&["New York city", "York"], &[42, 43, 6], half, half),
            (&["New York city", "York"], &[42, 43, 44], 3.0, 2.0 + half),
            (&["New York city", "York"], &[42, 43], half, 2.0),
            // Two words in a row, and a single-token word.
            (
                &["kubectl", "the"],
                &[1, 2, 3, 6, 7],
                3.0 + half,
                3.0 + half,
            ),
            (&["the"], &[6, 6, 47], half, half),
        ];
        for (entries, tokens, done, held) in cases {
            let (c, unusable) = Compiled::new(&special(entries), &tok);
            assert!(unusable.is_empty(), "{entries:?}");
            let (got_done, got_held) = walk(&c.matcher, tokens);
            assert!(
                (got_done - done).abs() < 1e-5 && (got_held - held).abs() < 1e-5,
                "{entries:?} {tokens:?}: final {got_done} held {got_held}, want {done} and {held}"
            );
        }
    }

    #[test]
    fn spoken_forms_are_favoured_as_special_words() {
        let tok = tokenizer();
        let mut list = SpecialWords::new();
        list.add_spoken("kubectl", "cube control").unwrap();
        let (c, unusable) = Compiled::new(&list, &tok);
        assert!(unusable.is_empty());
        // The form in its capitalizations the vocabulary spells, and nothing of its word.
        let forms: Vec<&[u32]> = c.forms.iter().map(|f| f.tokens.as_slice()).collect();
        let form = tok.encode("cube control");
        assert!(forms.contains(&form.as_slice()));
        assert!(!forms.contains(&tok.encode("kubectl").as_slice()));
        assert_eq!(walk(&c.matcher, &form), (5.0, 5.0));
    }

    #[test]
    fn default_steps_match_the_steps_of_ordinary_tokens() {
        let tok = tokenizer();
        let (c, _) = Compiled::new(&special(&["kubectl", "New York"]), &tok);
        let m = &c.matcher;
        for prefix in [&[][..], &[1], &[1, 2, 3], &[42], &[42, 43]] {
            let mut s = MatchState::START;
            for &t in prefix {
                s = m.step(s, t).0;
            }
            let special: Vec<u32> = m.special_tokens(s).collect();
            let (boundary, other) = m.default_steps(s);
            for t in 0..tok.len() as u32 {
                if special.contains(&t) {
                    continue;
                }
                let want = if m.is_boundary(t) { boundary } else { other };
                assert_eq!(m.step(s, t).1, want, "{prefix:?} then {t}");
            }
        }
    }
}

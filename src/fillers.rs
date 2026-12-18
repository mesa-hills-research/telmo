//! Optional filler removal. Only English dictation is supported.
//!
//! The rules remove two kinds of words. The first is a hesitation like um, umm, uh, uhh, uhm,
//! er, erm, ah, hm, hmm, mm, or mmm. Longer spellings count too. The hesitation must be a
//! whole word in lowercase or with one capital.
//!
//! Telmo keeps "mm" after a number as millimetres and treats all capitals (UM) as an acronym.
//! Capitalized "Ah" usually signals an interjection ("Ah, that's why"). Keeping it also
//! deliberately preserves a hesitation written that way at the start of a sentence or
//! elsewhere.
//!
//! The second rule removes the first of two consecutive copies of a word that can't end a
//! clause ("the the", "I, I", "it's it's"). Case doesn't matter. A comma or hesitation can
//! separate the copies. The rule applies to these words:
//!
//! - a, an, the, and, or, but, I, my, our, your, their, we, they, he, she
//! - it's, that's, there's, what's, let's, I'm, we're, they're, you're, he's, she's
//! - I've, we've, they've, you've, I'll, we'll, they'll, you'll, it'll
//!
//! A quote mark, bracket, period, question mark, or exclamation mark between the copies
//! preserves both. This includes punctuation on a removed hesitation.
//!
//! Quoted words count as mentions and stay ("I often go “Um, so”", "'um'"). A quote runs from
//! an opening mark to its matching closing mark or the end of the text. A closing mark alone
//! ("uh'") doesn't protect a word. Neither ' nor ’ opens a quote on its own because
//! recognizers can insert one as noise. Apostrophes in elisions ("'cause") and separate
//! contraction endings ("we 'll") don't open quotes either.
//!
//! Telmo preserves every word of a complete special word or written replacement for a spoken
//! form. Other words stay as written. This includes "uh-huh", "oh", "very very", "had had",
//! "it it", repeated phrases, false starts, and expressions like "like" or "you know".
//!
//! Removing a word also removes its punctuation except for a sentence-ending mark. That mark
//! moves to the preceding word ("We go there um. And then" becomes "We go there. And then").
//! If a deleted word started a sentence with a capital, Telmo capitalizes the next word if
//! it's lowercase and not a special word ("Um, so I think" becomes "So I think").
//!
//! When commas surround a hesitation, Telmo removes the first comma if it marks a pause
//! within a phrase ("click the, uh, little arrow" becomes "click the little arrow"). This
//! applies after "a", "an", "the", "my", "our", "your", "their", "its", "and", "or", or
//! "but". After any other word the comma stays. "Okay, um, so" becomes "Okay, so" and
//! "Do we, um, is it necessary?" becomes "Do we, is it necessary?".

use std::collections::HashMap;
use std::ops::Range;

use crate::biasing::SpecialWords;
use crate::disfluency::Guards;
use crate::tokenizer::Tokenizer;

/// The fillers of one language that a transcript can leave out, as the [module](self)
/// describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fillers {
    language: Language,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Language {
    English,
}

/// Words that can't end a clause, so two copies side by side are always a stutter.
pub(crate) const REPEATED: [&str; 35] = [
    "a", "an", "the", "and", "or", "but", "i", "my", "our", "your", "their", "we", "they", "he",
    "she", "it's", "that's", "there's", "what's", "let's", "i'm", "we're", "they're", "you're",
    "he's", "she's", "i've", "we've", "they've", "you've", "i'll", "we'll", "they'll", "you'll",
    "it'll",
];

const SENTENCE_END: [char; 3] = ['.', '?', '!'];

/// Words that never end a phrase. After an article, possessive determiner, or one of these
/// three coordinating conjunctions, the first comma around a hesitation marks a pause. A
/// pronoun, preposition, or auxiliary can end a phrase if the speaker starts over. In "Do we,
/// um, is it necessary?" and "fond of, um, you could" the comma marks that break.
const PHRASE_GOES_ON: [&str; 11] = [
    "a", "an", "the", "my", "our", "your", "their", "its", "and", "or", "but",
];

/// Quote marks. A quoted word is a mention rather than a filler, and a mark between two copies
/// keeps both.
const QUOTES: [char; 14] = [
    '"', '\'', '“', '”', '„', '‟', '‘', '’', '‚', '‛', '«', '»', '‹', '›',
];

/// The two kinds of quote marks, double and single. A quote closes with a mark of its kind.
const QUOTE_KINDS: [[char; 7]; 2] = [
    ['"', '“', '”', '„', '‟', '«', '»'],
    ['\'', '‘', '’', '‚', '‛', '‹', '›'],
];

/// Brackets, which keep both copies when they come between them.
const BRACKETS: [char; 6] = ['(', ')', '[', ']', '{', '}'];

/// What happens to a word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Edit {
    Keep,
    Delete,
    /// Kept, written as this.
    Change(String),
    /// Deleted, leaving this sentence end after the text before it.
    Leave(char),
}

/// What the words after a text that can't change need from it, such as a stream's settled text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Context {
    /// Its last word, with its punctuation.
    last: Option<String>,
    /// The last word came from the previous utterance. Its sentence end may still change.
    pub(crate) carried: bool,
    /// Whether a quote of each kind, double and single, is open at its end.
    open: [bool; 2],
    /// Its last words, without their punctuation, as many as a spelling can go on from.
    tail: Vec<String>,
}

impl Context {
    /// The text's last word, with its punctuation.
    pub(crate) fn last(&self) -> Option<&str> {
        self.last.as_deref()
    }

    /// Its last words, without their punctuation, as many as a spelling can go on from.
    pub(crate) fn tail(&self) -> &[String] {
        &self.tail
    }

    /// The context of `text`.
    pub fn after(text: &str) -> Context {
        let mut context = Context::default();
        context.extend(text);
        context
    }

    /// Builds context for `text` using the settled text `carried` from the previous
    /// utterance. The last word and the suffix used for spelling matches carry over, but open
    /// quotes don't. Otherwise an unclosed quote could protect every filler in the rest of
    /// the stream.
    pub fn after_carried(carried: &str, text: &str) -> Context {
        let mut context = Context::after(carried);
        context.carried = context.last.is_some();
        context.open = [false; 2];
        context.extend(text);
        context
    }

    /// Goes on over the words of `text`.
    fn extend(&mut self, text: &str) {
        let context = self;
        for word in text.split_whitespace() {
            let (lead, core, trail) = split(word);
            let closes = quote_marks(&mut context.open, lead, core, trail);
            for (kind, close) in closes.into_iter().enumerate() {
                context.open[kind] &= !close;
            }
            context.tail.push(bare(word));
            let keep = context
                .tail
                .len()
                .saturating_sub(SpecialWords::MAX_PARTS - 1);
            context.tail.drain(..keep);
            context.last = Some(word.to_string());
            context.carried = false;
        }
    }
}

/// Protected spellings include special words and written replacements for spoken forms. Every
/// complete match keeps all its words. Its first word keeps its case anywhere. When symbol
/// conversion is enabled, words written as code also keep their case, including paths and
/// flags.
#[derive(Debug, Clone, Default)]
pub(crate) struct Protected {
    /// Each spelling's words in lower case, by its first word.
    spellings: HashMap<String, Vec<Vec<String>>>,
    /// Whether words written as code stay.
    code: bool,
}

impl Protected {
    pub fn new<'a>(spellings: impl IntoIterator<Item = &'a str>) -> Protected {
        let mut protected = Protected::default();
        for spelling in spellings {
            let words: Vec<String> = spelling.split_whitespace().map(bare).collect();
            if let Some(first) = words.first() {
                let alike = protected.spellings.entry(first.clone()).or_default();
                if !alike.contains(&words) {
                    alike.push(words);
                }
            }
        }
        protected
    }

    /// The same, also keeping words written as code ("src/engine.rs", "--force").
    pub fn with_code_words(self) -> Protected {
        Protected { code: true, ..self }
    }

    /// Marks words in complete spelling matches. The preceding words in `before` have no
    /// punctuation and may contain the start of a match. Also marks code when code protection
    /// is enabled.
    pub fn words(&self, before: &[String], words: &[&str]) -> Vec<bool> {
        let mut covered = self.spelled(before, words);
        if self.code {
            for (k, w) in words.iter().enumerate() {
                covered[k] |= crate::symbols::is_code_word(w);
            }
        }
        covered
    }

    fn spelled(&self, before: &[String], words: &[&str]) -> Vec<bool> {
        let mut covered = vec![false; before.len() + words.len()];
        if !self.spellings.is_empty() {
            let bare: Vec<String> = (before.iter().cloned())
                .chain(words.iter().map(|w| bare(w)))
                .collect();
            for i in 0..bare.len() {
                for spelling in self.spellings.get(&bare[i]).into_iter().flatten() {
                    if bare[i..].starts_with(spelling) {
                        covered[i..i + spelling.len()].fill(true);
                    }
                }
            }
        }
        covered.split_off(before.len())
    }

    /// The first of `words` from which a spelling could still be under way after the last of
    /// them, or none. That's a word that starts a spelling which runs on to the last of `words`
    /// without ending there, so the words after them could still complete it. A spelling that
    /// began in the text whose `context` this is gives the first word.
    pub fn open_before(&self, context: &Context, words: &[&str]) -> Option<usize> {
        if self.spellings.is_empty() || words.is_empty() {
            return None;
        }
        let bare: Vec<String> = (context.tail.iter().cloned())
            .chain(words.iter().map(|w| bare(w)))
            .collect();
        let start = (0..bare.len()).find(|&i| {
            let rest = &bare[i..];
            let spellings = self.spellings.get(&bare[i]).into_iter().flatten();
            spellings
                .into_iter()
                .any(|s| s.len() > rest.len() && s.starts_with(rest))
        })?;
        Some(start.saturating_sub(context.tail.len()))
    }

    /// Whether `word`, in lower case, is a spelling's first word, which keeps its case.
    pub fn keeps_case(&self, word: &str) -> bool {
        self.spellings.contains_key(word)
    }
}

/// `word` in lower case without the punctuation, quotes, or brackets at its ends.
fn bare(word: &str) -> String {
    let edge = |c: char| {
        SENTENCE_END.contains(&c)
            || QUOTES.contains(&c)
            || BRACKETS.contains(&c)
            || [',', ';', ':'].contains(&c)
    };
    word.trim_matches(edge).to_lowercase()
}

impl Fillers {
    /// Returns rules for an ISO 639-1 code with or without a region (`en`, `en-GB`). Returns
    /// `None` for unsupported languages.
    pub fn for_language(code: &str) -> Option<Fillers> {
        let language = code.split(['-', '_']).next()?.to_ascii_lowercase();
        (language == "en").then_some(Fillers {
            language: Language::English,
        })
    }

    /// Removes fillers from `text` and separates the remaining words with single spaces.
    pub fn remove(&self, text: &str) -> String {
        let words: Vec<&str> = text.split_whitespace().collect();
        let edits = self.plan(&Context::default(), &words, &Protected::default());
        Fillers::text(&words, &edits)
    }

    /// `words` with `edits` made, separated by single spaces.
    pub(crate) fn text(words: &[&str], edits: &[Edit]) -> String {
        let mut out = String::new();
        for (word, edit) in words.iter().zip(edits) {
            let word = match edit {
                Edit::Keep => *word,
                Edit::Change(changed) => changed,
                Edit::Delete => continue,
                Edit::Leave(end) => {
                    out.push(*end);
                    continue;
                }
            };
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(word);
        }
        out
    }

    /// Plans edits to `words` after the settled `context`. Leaves `protected` spellings
    /// unchanged.
    pub(crate) fn plan(
        &self,
        context: &Context,
        words: &[&str],
        protected: &Protected,
    ) -> Vec<Edit> {
        self.plan_guarded(context, words, protected, None, true)
    }

    /// The same, with the deletions `guards` veto undone, and the comma before a removed
    /// hesitation left to a later stage unless `pause_commas`.
    pub(crate) fn plan_guarded(
        &self,
        context: &Context,
        words: &[&str],
        protected: &Protected,
        guards: Option<&Guards>,
        pause_commas: bool,
    ) -> Vec<Edit> {
        let Language::English = self.language;
        let parts: Vec<(&str, &str, &str)> = words.iter().map(|w| split(w)).collect();
        let before = context.last.as_deref().map(split);
        let kept = protected.words(&context.tail, words);
        let quoted = quoted(context.open, &parts);
        let mut deleted = vec![false; words.len()];
        for (i, &(_, core, _)) in parts.iter().enumerate() {
            let previous = match i {
                0 => before.map(|b| b.1),
                _ => Some(parts[i - 1].1),
            };
            deleted[i] =
                !kept[i] && !quoted[i] && !core.is_empty() && is_hesitation(core, previous);
        }
        let hesitations = if pause_commas {
            deleted.clone()
        } else {
            vec![false; words.len()]
        };
        // The first of two copies goes, or the second when the first can't change. The copy
        // before is held with whether it may go, and `between` gathers the punctuation since it,
        // that of removed hesitations included.
        let mut previous = before.map(|(_, core, _)| (None, core.to_lowercase(), false));
        let mut between = before.map_or(String::new(), |b| b.2.to_string());
        for (i, &(lead, core, trail)) in parts.iter().enumerate() {
            if deleted[i] {
                between.push_str(lead);
                between.push_str(trail);
                continue;
            }
            let core = core.to_lowercase();
            let may_go = !kept[i] && !quoted[i];
            let apart = format!("{between}{lead}").contains(|c| {
                SENTENCE_END.contains(&c) || QUOTES.contains(&c) || BRACKETS.contains(&c)
            });
            if let Some((copy, earlier, earlier_may_go)) = &previous
                && !earlier.is_empty()
                && *earlier == core
                && REPEATED.contains(&core.as_str())
                && !apart
            {
                match copy {
                    Some(copy) if *earlier_may_go => deleted[*copy] = true,
                    None if may_go => {
                        deleted[i] = true;
                        between.push_str(lead);
                        between.push_str(trail);
                        continue;
                    }
                    _ => {}
                }
            }
            previous = Some((Some(i), core, may_go));
            between = trail.to_string();
        }
        if let Some(guards) = guards {
            guards.apply(words, &mut deleted);
        }
        self.tidy(before, &parts, &deleted, &hesitations, &kept, protected)
    }

    /// Which of `words`, a text of their own, these fillers delete.
    pub(crate) fn deletions(&self, words: &[&str], protected: &Protected) -> Vec<bool> {
        let edits = self.plan(&Context::default(), words, protected);
        (edits.iter())
            .map(|e| matches!(e, Edit::Delete | Edit::Leave(_)))
            .collect()
    }

    /// The edits that delete `deleted` from `words`, a text of their own, with punctuation and
    /// capitals tidied as for fillers, the comma before a removed hesitation left to a later
    /// stage unless `pause_commas`.
    pub(crate) fn tidy_deletions(
        &self,
        words: &[&str],
        deleted: &[bool],
        protected: &Protected,
        pause_commas: bool,
    ) -> Vec<Edit> {
        let parts: Vec<(&str, &str, &str)> = words.iter().map(|w| split(w)).collect();
        let kept = protected.words(&[], words);
        let hesitations: Vec<bool> = (0..parts.len())
            .map(|i| {
                let previous = i.checked_sub(1).map(|j| parts[j].1);
                let core = parts[i].1;
                pause_commas && deleted[i] && !core.is_empty() && is_hesitation(core, previous)
            })
            .collect();
        self.tidy(None, &parts, deleted, &hesitations, &kept, protected)
    }

    /// The edits that delete `deleted`, of which `hesitations` are hesitations, with punctuation
    /// and capitals as the module describes.
    fn tidy(
        &self,
        before: Option<(&str, &str, &str)>,
        parts: &[(&str, &str, &str)],
        deleted: &[bool],
        hesitations: &[bool],
        kept: &[bool],
        protected: &Protected,
    ) -> Vec<Edit> {
        let mut edits = vec![Edit::Keep; parts.len()];
        // The last word kept, as written now, and whether it's the word before, which can't
        // change.
        let mut last: Option<(Option<usize>, String, String, String)> =
            before.map(|(lead, core, trail)| (None, lead.into(), core.into(), trail.into()));
        let mut sentence_start = last.as_ref().is_none_or(|l| l.3.contains(SENTENCE_END));
        let mut capital = false;
        for (i, &(lead, core, trail)) in parts.iter().enumerate() {
            if deleted[i] {
                edits[i] = Edit::Delete;
                capital |= sentence_start && core.starts_with(char::is_uppercase);
                // Only the sentence end itself moves, not a bracket or quote around it.
                if let Some(mark) = trail.chars().rev().find(|c| SENTENCE_END.contains(c)) {
                    if let Some((index, lead, core, trail)) = &mut last
                        && !trail.contains(SENTENCE_END)
                    {
                        match index {
                            Some(j) => {
                                let kept = trail.trim_end_matches([',', ';', ':']);
                                *trail = format!("{kept}{mark}");
                                edits[*j] = Edit::Change(format!("{lead}{core}{trail}"));
                            }
                            // Settled text can't lose its comma, so the sentence end goes too.
                            None if trail.ends_with([',', ';', ':']) => {}
                            None => {
                                trail.push(mark);
                                edits[i] = Edit::Leave(mark);
                            }
                        }
                    }
                    sentence_start = true;
                } else if hesitations[i]
                    && trail.starts_with(',')
                    && let Some((Some(j), lead, core, trail)) = &mut last
                    && trail == ","
                    && PHRASE_GOES_ON.contains(&core.to_lowercase().as_str())
                {
                    // The comma before a hesitation set off by commas is the pause's when the
                    // word before can't end a phrase, so it goes too.
                    trail.clear();
                    edits[*j] = Edit::Change(format!("{lead}{core}{trail}"));
                }
                continue;
            }
            let mut core = core.to_string();
            if capital && is_plain_lower(&core) && !kept[i] && !protected.keeps_case(&core) {
                core = capitalized(&core);
                edits[i] = Edit::Change(format!("{lead}{core}{trail}"));
            }
            capital = false;
            sentence_start = trail.contains(SENTENCE_END);
            last = Some((Some(i), lead.into(), core, trail.into()));
        }
        edits
    }
}

/// `tokens`, whose ids `id` gives, with the edits `plan` gives for their words made. Words that
/// go are left out, and words that change are spelled anew by `respell` from the word's tokens
/// and its new ids.
pub(crate) fn rewrite<T>(
    tokenizer: &Tokenizer,
    tokens: Vec<T>,
    id: impl Fn(&T) -> u32,
    plan: impl FnOnce(&[&str]) -> Vec<Edit>,
    respell: impl Fn(&[T], Vec<u32>) -> Vec<T>,
) -> Vec<T>
where
    T: Clone,
{
    let ids: Vec<u32> = tokens.iter().map(&id).collect();
    let spans = words(tokenizer, &ids);
    let texts: Vec<String> = spans
        .iter()
        .map(|s| {
            tokenizer
                .decode_raw(&ids[s.clone()])
                .trim_start()
                .to_string()
        })
        .collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
    let edits = plan(&texts);
    if edits.iter().all(|e| *e == Edit::Keep) {
        return tokens;
    }
    let mut out = Vec::with_capacity(tokens.len());
    for (span, edit) in spans.into_iter().zip(edits) {
        let word = &tokens[span];
        match edit {
            Edit::Keep => out.extend_from_slice(word),
            Edit::Delete => {}
            Edit::Change(text) => match spelled(tokenizer, &text, true) {
                Some(ids) => out.extend(respell(word, ids)),
                None => out.extend_from_slice(word),
            },
            Edit::Leave(end) => {
                if let Some(ids) = spelled(tokenizer, &end.to_string(), false) {
                    out.extend(respell(word, ids));
                }
            }
        }
    }
    out
}

/// The token ranges of the words of `ids`, each starting at a token with the word-start
/// marker, except a first word without it.
pub(crate) fn words(tokenizer: &Tokenizer, ids: &[u32]) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        match spans.last_mut() {
            Some(span) if !tokenizer.piece_bytes(id).starts_with(b" ") => span.end = i + 1,
            _ => spans.push(i..i + 1),
        }
    }
    spans
}

/// The ids of `text` as a word, with the word-start marker if `start`, or none if the
/// vocabulary can't spell it.
pub(crate) fn spelled(tokenizer: &Tokenizer, text: &str, start: bool) -> Option<Vec<u32>> {
    let ids = if start {
        tokenizer.encode(text)
    } else {
        tokenizer.encode_continuation(text)
    };
    let want = if start {
        format!(" {text}")
    } else {
        text.to_string()
    };
    (tokenizer.decode_raw(&ids) == want).then_some(ids)
}

/// A word's punctuation before, its letters and digits with what's between them, and its
/// punctuation after.
pub(crate) fn split(word: &str) -> (&str, &str, &str) {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let Some(start) = word.find(is_word) else {
        return (word, "", "");
    };
    let end = word
        .char_indices()
        .rfind(|&(_, c)| is_word(c))
        .map_or(word.len(), |(i, c)| i + c.len_utf8());
    (&word[..start], &word[start..end], &word[end..])
}

/// Whether `word`, a word's letters, is a hesitation sound in lower case or with one capital,
/// after the word `previous`.
pub(crate) fn is_hesitation(word: &str, previous: Option<&str>) -> bool {
    let lower = word.to_lowercase();
    if word != lower && word != capitalized(&lower) {
        return false;
    }
    // Runs of one letter, such as "u", "mm" for "umm".
    let mut runs: Vec<(char, usize)> = Vec::new();
    for c in lower.chars() {
        match runs.last_mut() {
            Some((last, n)) if *last == c => *n += 1,
            _ => runs.push((c, 1)),
        }
    }
    let letters: String = runs.iter().map(|r| r.0).collect();
    let sound = match letters.as_str() {
        "um" | "uh" | "uhm" | "erm" | "hm" => true,
        // With a capital it's usually the interjection, as both models write it in read speech
        // even mid-sentence ("to you, Ah, madam"), so it stays, a hesitation written so included.
        "ah" => word == lower,
        "er" => runs == [('e', 1), ('r', 1)],
        "m" => runs[0].1 >= 2,
        _ => false,
    };
    sound && !(lower.starts_with("mm") && previous.is_some_and(is_number))
}

/// Marks quoted words in `parts` starting with the quote state in `open`. Each quote runs
/// from the opening mark to a matching closing mark or the end of the text. No lookahead is
/// needed.
fn quoted(mut open: [bool; 2], parts: &[(&str, &str, &str)]) -> Vec<bool> {
    parts
        .iter()
        .map(|&(lead, core, trail)| {
            let closes = quote_marks(&mut open, lead, core, trail);
            let quoted = open.iter().any(|&o| o);
            for (kind, close) in closes.into_iter().enumerate() {
                open[kind] &= !close;
            }
            quoted
        })
        .collect()
}

/// Updates open quotes for a word with letters `core` and punctuation `lead` and `trail`.
/// Returns the kinds of quotes that close after this word.
///
/// A mark before the letters opens a quote. A standalone mark opens one if none of its kind
/// is open, except for ' or ’. Recognizers insert those as noise and typography doesn't use
/// them alone to open a quote. Before an elision ("'cause") or a separate contraction ending
/// ("we 'll"), either mark counts as an apostrophe. Other marks like ‘ and ‹ are always quote
/// marks.
///
/// A mark after the letters or on its own closes an open quote of its kind. A trailing mark
/// with no open quote ("uh'", "students'") has no effect.
fn quote_marks(open: &mut [bool; 2], lead: &str, core: &str, trail: &str) -> [bool; 2] {
    let lead = match lead.strip_suffix(APOSTROPHES) {
        Some(rest) if ELIDED.contains(&core.to_lowercase().as_str()) => rest,
        _ => lead,
    };
    let mut closes = [false; 2];
    for (kind, marks) in QUOTE_KINDS.iter().enumerate() {
        if core.is_empty() {
            if lead.contains(marks) {
                closes[kind] = open[kind];
                // A straight single mark or ’ alone only closes a quote.
                if kind == 0 || !lead.chars().all(|c| APOSTROPHES.contains(&c)) {
                    open[kind] = true;
                }
            }
            continue;
        }
        if lead.contains(marks) {
            open[kind] = true;
        }
        closes[kind] = open[kind] && trail.contains(marks);
    }
    closes
}

/// The marks that can be an apostrophe, the straight one and the right single quotation mark
/// typography uses for it. Either can also be a quote mark.
const APOSTROPHES: [char; 2] = ['\'', '’'];

/// Words written with an apostrophe before them for the letters left out.
/// They're elisions, and the endings of contractions written apart from their word, as AMI's
/// transcripts write "we 'll" and "'s move on".
const ELIDED: [&str; 20] = [
    "bout", "cause", "cos", "cuz", "d", "em", "kay", "ll", "m", "n", "neath", "nother", "re",
    "round", "s", "t", "til", "tis", "twas", "ve",
];

/// Whether `word` is a number such as 5, 2.5, or 1,000.
fn is_number(word: &str) -> bool {
    word.ends_with(|c: char| c.is_ascii_digit())
        && word
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == ',')
}

/// Whether `word` is plain lower case, letters with at most one apostrophe inside ("don't").
fn is_plain_lower(word: &str) -> bool {
    let mut parts = word.split('\'');
    let lower = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_lowercase());
    parts.next().is_some_and(lower) && parts.next().is_none_or(lower) && parts.next().is_none()
}

/// `word` with a capital, if its letters are plain lower case and it isn't a `protected`
/// spelling's first word, its punctuation kept around them ("hello," gives "Hello,").
pub(crate) fn with_capital(word: &str, protected: &Protected) -> Option<String> {
    let (lead, core, trail) = split(word);
    (is_plain_lower(core) && !protected.keeps_case(core) && !crate::symbols::is_code_word(word))
        .then(|| format!("{lead}{}{trail}", capitalized(core)))
}

fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    chars
        .next()
        .map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn english() -> Fillers {
        Fillers::for_language("en").unwrap()
    }

    #[test]
    fn english_is_the_only_language() {
        assert!(Fillers::for_language("en-GB").is_some());
        assert!(Fillers::for_language("EN_us").is_some());
        assert!(Fillers::for_language("de").is_none());
        assert!(Fillers::for_language("").is_none());
    }

    #[test]
    fn hesitations_and_stutters_go_with_their_punctuation() {
        for (text, want) in [
            ("Um, so I think", "So I think"),
            ("I I think", "I think"),
            ("the the idea", "the idea"),
            ("I, I think the, uh, the idea", "I think the idea"),
            ("It's it's fine", "It's fine"),
            ("And and when", "And when"),
            ("a a a sophisticated chip", "a sophisticated chip"),
            ("but but uh but", "but"),
            ("Mm, that's fine.", "That's fine."),
            ("we could ah use the old one", "we could use the old one"),
            ("so, ahh, the plan", "so, the plan"),
            ("Hmm.", ""),
            ("Is it um?", "Is it?"),
            ("That's the plan. Um.", "That's the plan."),
            ("We go there um. And then", "We go there. And then"),
            ("We go there, um. And then", "We go there. And then"),
            // A removed hesitation's sentence end or bracket still keeps both copies, and only
            // a sentence end moves.
            ("I um. I think", "I. I think"),
            ("the uh. the", "the. the"),
            ("the (um) the idea", "the the idea"),
            ("the um) the idea", "the the idea"),
            ("We go there (um.) Next", "We go there. Next"),
            (
                "Then uh we see you in about uh.",
                "Then we see you in about.",
            ),
            (
                "Here is what this thing should be this thing we are gonna um uh design uh is a new remote control",
                "Here is what this thing should be this thing we are gonna design is a new remote control",
            ),
            (
                "Yeah that's that's a good that's a good one",
                "Yeah that's a good that's a good one",
            ),
            (
                "No no no it won uh i don't think",
                "No no no it won i don't think",
            ),
            ("", ""),
        ] {
            assert_eq!(english().remove(text), want, "{text}");
        }
    }

    #[test]
    fn meant_words_stay() {
        for text in [
            "Thank you, you were great.",
            "It was 5 mm wide.",
            "It was 2.5 mm wide.",
            "I had had enough",
            "very very good",
            "Call UM tomorrow",
            "ER is busy",
            "I want to, to be honest",
            "go to to the shop",
            "if they chew it it breaks",
            "Mm'kay.",
            "I. I think so.",
            "uh-huh, oh, eh, huh, err",
            "Five minutes that was i guess that that's the old message.",
            "when when is",
            "Also the “the workers’ news goes to the agent” status message",
            "Say the (the old one) twice",
            "I often go “Um, so” stuff like that",
            "He said 'uh' twice",
            // "Ah" with a capital is the interjection, wherever it stands.
            "Ah, that's why",
            "Ah me, how time flies.",
            "It belongs to you, Ah, madam, said he.",
            "That is Ah, murmured the man.",
            "Ahh, I see.",
        ] {
            assert_eq!(english().remove(text), text, "{text}");
        }
    }

    #[test]
    fn a_comma_that_splits_a_phrase_goes_with_the_hesitation() {
        for (text, want) in [
            ("click the, uh, little arrow", "click the little arrow"),
            (
                "It builds but, hmm, fails in CI",
                "It builds but fails in CI",
            ),
            ("Open your, um, settings file", "Open your settings file"),
            ("Use the cache or, uh, rebuild", "Use the cache or rebuild"),
            // A comma after a word that can end a phrase marks a boundary, and stays.
            (
                "That test is flaky, hmm, probably",
                "That test is flaky, probably",
            ),
            ("Thank you, um, you saved me", "Thank you, you saved me"),
            ("No, um, the other file", "No, the other file"),
            ("Okay, hmm, so the first step", "Okay, so the first step"),
            // A speaker who starts over leaves a pronoun, a discourse marker, or a preposition
            // before the break, and a model writes the comma there.
            ("Do we, um, is it necessary?", "Do we, is it necessary?"),
            ("Like, um, if you can", "Like, if you can"),
            (
                "and just be like, uh, why is there",
                "and just be like, why is there",
            ),
            (
                "not particularly fond of, um, you could",
                "not particularly fond of, you could",
            ),
            (
                "with teletext or without, uh, when it really",
                "with teletext or without, when it really",
            ),
            // Only a hesitation set off by commas on both sides takes the comma before it.
            ("click the, uh little arrow", "click the, little arrow"),
            ("the, uh. Then", "the. Then"),
        ] {
            assert_eq!(english().remove(text), want, "{text}");
        }
    }

    #[test]
    fn ah_goes_only_in_lower_case() {
        for (text, want) in [
            ("we could ah use it", "we could use it"),
            ("ahh, let me think", "let me think"),
            ("So, ah. Fine.", "So. Fine."),
            // A capital keeps it, a sentence's hesitation as well as the interjection.
            (
                "Ah, let me think, I need a minute",
                "Ah, let me think, I need a minute",
            ),
            ("Ahh, um, so the plan", "Ahh, so the plan"),
            ("AH", "AH"),
        ] {
            assert_eq!(english().remove(text), want, "{text}");
        }
    }

    #[test]
    fn a_word_is_quoted_from_an_opening_mark_to_its_closing_one() {
        for (text, want) in [
            // A closing mark alone, such as an apostrophe Granite wrote, quotes nothing.
            ("And uh' the idea", "And the idea"),
            ("the students' uh results", "the students' results"),
            // A word with an opening mark of its own, or inside a quote, is a mention.
            (
                "I often go “Um, so” when I start",
                "I often go “Um, so” when I start",
            ),
            ("I said 'um' twice", "I said 'um' twice"),
            ("He said “so um” and um left", "He said “so um” and left"),
            ("He said “so um” and uh' left", "He said “so um” and left"),
            ("He said 'um", "He said 'um"),
            // A quote that never closes runs to the end of the text.
            ("He said “so um I think", "He said “so um I think"),
            ("He said \" um, the the idea", "He said \" um, the the idea"),
            // A straight single mark or ’ standing alone opens none, since a recognizer writes
            // one as noise ("So so ' okay i i might"), though it closes one that's open.
            ("He said ' um, the the idea", "He said ' the idea"),
            ("So so ' okay i i might", "So so ' okay i might"),
            ("there ’ because in uh like", "there ’ because in like"),
            ("He said ‘so um ’ and um left", "He said ‘so um ’ and left"),
            // An elision opens no quote, and a mark of the other kind closes none.
            ("'cause um I think", "'cause I think"),
            ("'Tis uh true", "'Tis true"),
            // Nor does a contraction's ending written apart, as AMI's transcripts write them.
            ("we 'll um either modify it", "we 'll either modify it"),
            (
                "'S move on to the um next one",
                "'S move on to the next one",
            ),
            ("that's 's up to uh him", "that's 's up to him"),
            ("Apple 've uh made", "Apple 've made"),
            (
                "I 'd uh go, you 're um late, I 'm uh sure, don 't um",
                "I 'd go, you 're late, I 'm sure, don 't",
            ),
            ("“the workers’ uh news”", "“the workers’ uh news”"),
            ("“the workers’ news” uh goes", "“the workers’ news” goes"),
        ] {
            assert_eq!(english().remove(text), want, "{text}");
        }
    }

    #[test]
    fn an_apostrophe_before_an_elision_opens_no_quote_but_a_quotation_mark_does() {
        for &word in ELIDED.iter() {
            for apostrophe in ["'", "’"] {
                // An elision or a contraction's ending, alone or inside a quote already open.
                let text = format!("we {apostrophe}{word} um go");
                assert_eq!(english().remove(&text), format!("we {apostrophe}{word} go"));
                let quoted = format!("He said “we {apostrophe}{word} um the the idea” twice");
                assert_eq!(english().remove(&quoted), quoted);
            }
            // ‘ and ‹ only open quotes, so a quote that begins with such a word is kept.
            for (open, close) in [("‘", "’"), ("‹", "›")] {
                let text = format!("He wrote {open}{word} um the the idea{close} twice");
                assert_eq!(english().remove(&text), text);
            }
            // A straight mark before it is taken for an apostrophe, so such a quote isn't kept.
            let text = format!("He wrote '{word} um the the idea' twice");
            let want = format!("He wrote '{word} the idea' twice");
            assert_eq!(english().remove(&text), want);
        }
    }

    #[test]
    fn a_spelling_under_way_is_found_from_its_first_word() {
        let protected = Protected::new(["New um York city control"]);
        let open = |before, words: &[&str]| protected.open_before(&Context::after(before), words);
        assert_eq!(open("go", &["New", "um", "York"]), Some(0));
        assert_eq!(open("go", &["to", "new,", "Um"]), Some(1));
        assert_eq!(open("go New", &["um"]), Some(0));
        // Whole, or gone another way, it's under way no longer.
        assert_eq!(open("go", &["New", "um", "York", "city", "control"]), None);
        assert_eq!(open("go", &["New", "um", "town"]), None);
        assert_eq!(open("go", &["to", "go"]), None);
    }

    #[test]
    fn protection_goes_on_from_text_that_cant_change() {
        let none = Protected::default();
        let plan = |before, words: &[&str], protected| {
            english().plan(&Context::after(before), words, protected)
        };
        // A quote open at the end of the text, of either kind.
        assert_eq!(
            plan("He said “the city", &["um", "big"], &none),
            [Edit::Keep, Edit::Keep]
        );
        assert_eq!(
            plan("He said 'the city", &["um", "big"], &none),
            [Edit::Keep, Edit::Keep]
        );
        assert_eq!(
            plan("“so", &["um”", "uh"], &none),
            [Edit::Keep, Edit::Delete]
        );
        assert_eq!(
            plan("“so” and", &["um", "then"], &none),
            [Edit::Delete, Edit::Keep]
        );
        assert_eq!(
            plan("'cause", &["um", "then"], &none),
            [Edit::Delete, Edit::Keep]
        );
        // A spelling that began in the text, at any of its words.
        let protected = Protected::new(["New um city now"]);
        for (before, words) in [
            ("ask New", &["um", "city", "now", "um"][..]),
            ("ask New um", &["city", "now", "um"]),
            ("ask New um city", &["now", "um"]),
        ] {
            let edits = plan(before, words, &protected);
            let mut want = vec![Edit::Keep; words.len() - 1];
            want.push(Edit::Delete);
            assert_eq!(edits, want, "{before}");
        }
        assert_eq!(
            plan("ask New", &["um", "town"], &protected),
            [Edit::Delete, Edit::Keep]
        );
    }

    #[test]
    fn removing_words_leaves_no_stray_punctuation() {
        assert_eq!(
            english().remove("Thank you, um, you saved"),
            "Thank you, you saved"
        );
        // Every sequence of up to five of these words, whose punctuation sits on the words, and
        // brackets around hesitations.
        let words = [
            "the", "the,", "The", "um", "um,", "um.", "Um,", "uh?", "(um.)", "(uh)", "so", "so,",
            "so.", "I,",
        ];
        let stray = |text: &str| {
            let joined: String = text.chars().filter(|c| *c != ' ').collect();
            let pairs = [
                ",,", ",.", ",?", "..", ".,", "?.", "?,", "()", "(.", ".)", "(,",
            ];
            pairs.iter().any(|s| joined.contains(s)) || text.starts_with([',', '.', '?', ')'])
        };
        let mut sequence = vec![0usize];
        while sequence.len() <= 5 {
            let text: Vec<&str> = sequence.iter().map(|&k| words[k]).collect();
            let text = text.join(" ");
            let out = english().remove(&text);
            assert!(!stray(&out), "{text} became {out}");
            // The next sequence, counting in base words.len().
            let mut k = 0;
            loop {
                if k == sequence.len() {
                    sequence.push(0);
                    break;
                }
                sequence[k] += 1;
                if sequence[k] < words.len() {
                    break;
                }
                sequence[k] = 0;
                k += 1;
            }
        }
    }

    #[test]
    fn a_special_word_keeps_its_spelling() {
        let words = ["Uh,", "kubectl", "get", "pods"];
        let edits = english().plan(&Context::default(), &words, &Protected::new(["kubectl"]));
        assert_eq!(edits, [Edit::Delete, Edit::Keep, Edit::Keep, Edit::Keep]);
        let words = ["Hmm"];
        assert_eq!(
            english().plan(&Context::default(), &words, &Protected::new(["Hmm"])),
            [Edit::Keep]
        );
    }

    #[test]
    fn a_configured_spelling_stays_whole_wherever_it_occurs() {
        let text = |text: &str, spellings: &[&str]| {
            let words: Vec<&str> = text.split_whitespace().collect();
            let protected = Protected::new(spellings.iter().copied());
            let edits = english().plan(&Context::default(), &words, &protected);
            let kept: Vec<String> = (words.iter().zip(&edits))
                .filter_map(|(w, e)| match e {
                    Edit::Keep => Some(w.to_string()),
                    Edit::Change(c) => Some(c.clone()),
                    _ => None,
                })
                .collect();
            kept.join(" ")
        };
        // A name with a hesitation or a doubled word in it stays whole.
        assert_eq!(
            text("ask New um about it", &["New um"]),
            "ask New um about it"
        );
        assert_eq!(
            text("read the the today", &["the the"]),
            "read the the today"
        );
        assert_eq!(
            text("read the the, today", &["the the"]),
            "read the the, today"
        );
        // Elsewhere its words are words like any other.
        assert_eq!(
            text("um, ask New about um it", &["New um"]),
            "ask New about it"
        );
        assert_eq!(
            text("read the the book", &["the the band"]),
            "read the book"
        );
    }

    #[test]
    fn words_after_text_that_cant_change() {
        let plan = |before, words: &[&str]| {
            english().plan(&Context::after(before), words, &Protected::default())
        };
        // The earlier copy has settled, so the later one goes.
        assert_eq!(plan("the", &["the", "idea"]), [Edit::Delete, Edit::Keep]);
        assert_eq!(
            plan("the", &["the.", "The"]),
            [Edit::Leave('.'), Edit::Keep]
        );
        assert_eq!(plan("the.", &["The", "idea"]), [Edit::Keep, Edit::Keep]);
        // A sentence end moves after the settled word, unless its comma would have to go.
        assert_eq!(
            plan("there", &["um.", "And"]),
            [Edit::Leave('.'), Edit::Keep]
        );
        assert_eq!(plan("there,", &["um.", "And"]), [Edit::Delete, Edit::Keep]);
        assert_eq!(
            plan("there.", &["Um,", "so"]),
            [Edit::Delete, Edit::Change("So".into())]
        );
        assert_eq!(
            plan("I", &["um.", "I", "think"]),
            [Edit::Leave('.'), Edit::Keep, Edit::Keep]
        );
        // "mm" after a settled number.
        assert_eq!(plan("5", &["mm"]), [Edit::Keep]);
    }
}

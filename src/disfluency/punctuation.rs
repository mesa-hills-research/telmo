//! Capitals and punctuation after the cleanup, by a network of hand-set units over each word's
//! flags, as the cleanup's own are built. Each word stays one word, and only a letter's case
//! and the marks at its end change.
//!
//! - The pronoun "i", its contractions, and a plain lower-case word after a sentence end take
//!   a capital.
//! - A period goes where a speaker only paused, after a word that leaves its sentence unfinished
//!   ("I'll take the. Red one."), before a one-word sentence of a content word ("a patch.
//!   Release."), before "than", and before a short fragment with no subject or verb ("We should
//!   check. The report."). "so" keeps its period where it ends a sentence of its own ("I think
//!   so."). The word after a period that goes takes lower case where the sentence goes on.
//! - The wider setting also joins a one-word sentence's own period and a fragment's, a period
//!   after an auxiliary with no subject before it ("My brother is. Learning"), and one before a
//!   preposition after four words or more ("the library stays open. Until nine.").
//! - A comma goes from a word that can't end a clause, where a hesitation that went left it ("the,
//!   uh, little").

use std::sync::OnceLock;

use super::rules;
use super::units::{self, Input, Network};
use crate::fillers::{self, Protected};

/// Articles and possessives that always need a word after them.
const DETERMINERS: &str = "a an the my our your their its";
/// Other words after which a sentence may be unfinished.
const DANGLING: &str = "and or but because if although whereas whether
it's that's there's what's let's i'm we're they're you're he's she's i've we've they've you've
i'll we'll they'll you'll it'll i'd we'd you'd they'd he'd she'd it'd i we they he she can could
would will should might may must shall be just like very so to of for with into from than as";
/// Words after which "so" is a sentence of its own ("I think so", "or so", "if so").
const SO_ENDERS: &str = "think thought hope hoped guess guessed suppose supposed believe believed
say said assume imagine expect reckon afraid or not if even do did done doing more less";
/// Words after which a clause can't end, so a comma there is a pause.
const NEVER_END: &str = "a an the my our your their to of for with into from than as and or because
if although whereas whether it's that's there's what's let's i'm we're they're you're he's she's
i've we've they've you've i'll we'll they'll you'll it'll i'd we'd you'd they'd he'd she'd it'd
very";
/// Verbs that can stand in for a whole verb phrase ("We could.", "If you like.").
const ELLIPTICAL: &str = "can could would will should might may must shall be like";
/// Verbs that can end a clause with just "to" in place of an infinitive.
const BEFORE_TO: &str = "want wants wanted need needs needed have has had like prefer try tried";
/// Words that make a sentence on their own, besides answers, markers and numbers.
const MORE_ANSWERS: &str =
    "'kay kay nope thanks sorry please exactly indeed bye hello hi wow ooh huh nothing";
const PREPOSITIONS: &str = "at from to of on in for with by until than within beside instead along
near about into through during after before over under between across behind without";
/// Auxiliaries, copulas and modals, after which a sentence without a subject isn't whole.
const AUX: &str = "am is are was were be been being has have had do does did can could will would
should might may must shall";
/// Verbs that need an object.
const VERB_OBJ: &str = "put send bring review check open find take carry protect attach place keep
keeps include includes require requires want wants need needs see saw leave left replace replaced
plant planted complete completed delete deleted compare choose discuss show thank make made give gave
get got tell told ask asked use used buy bought order sent brought reviewed checked opened found took
carried attached placed kept included wanted needed add added read write wrote build built move moved
reduce submit submitted finish finished postpone hire organize save revealed recommended drew caught
prefer prefers expect expects contain contains wrote donated offers offer sends press restart turn
turned cram cover covers hold holds change changed design designed press pressed reach reached";
/// Subjects and words that open a clause.
const CLAUSE_SUBJECT: &str = "i you we they he she it this that there what who which these those";
/// More words that show a clause, besides the auxiliaries, verbs and subjects above.
const MORE_CLAUSE_WORDS: &str = "think know go goes going come comes came say says said mean means
meant like want wants need needs look looks looked seem seems work works worked try tried happen
happens happened start starts started stop stops stopped talk talked speak spoke feel felt believe
guess suppose hope agree remember forget forgot wonder wondered decide decided decided plan plans
planned learn learned run runs ran play played live lives lived stay stays stayed wait waits waited
arrive arrives arrived begin begins began end ends ended leave leaves win won lose lost i'm it's
that's we're you're they're i'll we'll i've we've i'd there's he's she's isn't aren't don't doesn't
didn't can't won't wouldn't couldn't shouldn't haven't hasn't";
/// Abbreviations whose period ends no sentence.
const ABBREVIATIONS: &str = "mr mrs ms dr st jr sr prof vs";
/// Words ending in "ing" that aren't progressives.
const NOT_PROGRESSIVE: &str = "thing something anything nothing everything morning evening during";

const FLAGS: [&str; 22] = [
    "end",
    "capital_end",
    "comma",
    "cap",
    "dangling",
    "never_end",
    "answer",
    "numeric",
    "first_person",
    "content",
    "start",
    "last",
    "allcaps",
    "lone_period",
    "prep",
    "w_than",
    "aux",
    "verb_obj",
    "ing",
    "clause_subject",
    "clause_word",
    "plain",
];

/// The units that drop a period, each at the word that carries it.
const DROPS: [&str; 10] = [
    "dangle",
    "lone_before",
    "lone_own",
    "before_prep",
    "than_next",
    "aux_end",
    "verb_end",
    "ing_end",
    "frag_before",
    "frag_own",
];
/// The drops on by default.
const DEFAULT: [&str; 4] = ["dangle", "lone_before", "than_next", "frag_before"];
/// The drops on in the wider setting.
const WIDE: [&str; 8] = [
    "dangle",
    "lone_before",
    "than_next",
    "frag_before",
    "before_prep",
    "aux_end",
    "frag_own",
    "lone_own",
];

fn has(list: &str, word: &str) -> bool {
    list.split_whitespace().any(|w| w == word)
}

/// Whether a word needs a noun phrase after it, even when followed by a name.
pub(crate) fn determiner(word: &str) -> bool {
    has(DETERMINERS, &rules::norm(word))
}

/// How to spell the first word after a paused article or possessive.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AfterDeterminer {
    Protected,
    Familiar,
    Unknown,
}

pub(crate) fn after_determiner(next: &str, protected: bool) -> AfterDeterminer {
    let core = fillers::split(next).1;
    let lower = core.to_lowercase().replace('’', "'");
    if protected
        || core.is_empty()
        || lower == "i"
        || lower.starts_with("i'")
        || core.chars().skip(1).any(char::is_uppercase)
    {
        return AfterDeterminer::Protected;
    }
    // The cleanup's short English words, common grammatical words, and modifiers.
    if !matches!(lower.as_str(), "may" | "will")
        && (has(rules::WORDS, &lower)
            || has("latest faster", &lower)
            || units::has_class("func", &lower)
            || units::has_class("sent_adverb", &lower))
    {
        AfterDeterminer::Familiar
    } else {
        AfterDeterminer::Unknown
    }
}

/// Decides whether to join after a word that usually leaves a sentence unfinished.
/// Returns `None` for other endings. A capital and the period before it go together.
pub(crate) fn join_dangle(
    before: Option<&str>,
    word: &str,
    next: Option<&str>,
    protected: bool,
) -> Option<bool> {
    let stem = word.strip_suffix('.')?;
    let last = rules::norm(stem);
    if stem.ends_with('.') || word == "A." {
        return None;
    }
    if has(DETERMINERS, &last) {
        return Some(next.is_some());
    }
    if !has(DANGLING, &last) {
        return None;
    }
    let Some(next) = next else { return Some(false) };
    let previous = before.map(rules::norm).unwrap_or_default();
    if protected || last == "so" && has(SO_ENDERS, &previous) {
        return Some(false);
    }
    let core = fillers::split(next).1;
    let lower = core.to_lowercase().replace('’', "'");
    if core.is_empty()
        || lower == "i"
        || lower.starts_with("i'")
        || core.chars().skip(1).any(char::is_uppercase)
    {
        return Some(false);
    }
    if !core.starts_with(char::is_uppercase) {
        return Some(true);
    }
    // A complete verb phrase can end here. A sentence adverb without a comma can
    // still modify the infinitive in "I want to. Actually see it".
    let adverb = units::has_class("sent_adverb", &lower);
    if has(ELLIPTICAL, &last)
        || last == "to" && has(BEFORE_TO, &previous) && (!adverb || next.ends_with(','))
        || matches!(lower.as_str(), "may" | "will")
    {
        return Some(false);
    }
    Some(adverb || units::has_class("func", &lower))
}

/// Whether a mark that stays on `word` gives the next word a capital. A period on
/// an initial, a dotted abbreviation, or an ellipsis can fall inside a sentence.
/// A quote can end with a question before the sentence ends.
pub(crate) fn capital_after(word: &str) -> bool {
    if word.ends_with(['?', '!']) {
        return true;
    }
    let Some(stem) = word.strip_suffix('.') else {
        return false;
    };
    let core = rules::norm(stem);
    core.chars().count() > 1
        && !stem.contains('.')
        && !has(ABBREVIATIONS, &core)
        && !has("etc inc approx", &core)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `word` with the pronoun "i" capitalized, if it's the pronoun or one of its contractions with
/// only punctuation around it ("i", "(i),", "i'm", "i’ll").
fn first_person(word: &str) -> Option<String> {
    let start = word.find(is_word_char).unwrap_or(word.len());
    let rest = word[start..].strip_prefix('i')?;
    let ending = ["m", "d", "ll", "ve"].into_iter().find_map(|e| {
        let after = rest.strip_prefix(['\'', '’'])?.strip_prefix(e)?;
        (!after.contains(is_word_char)).then_some(after)
    });
    if ending.is_none() && rest.contains(is_word_char) {
        return None;
    }
    Some(format!("{}I{rest}", &word[..start]))
}

/// How much of a word may change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Hold {
    #[default]
    Free,
    /// Its letters' case stays, as a special word's does.
    Case,
    /// It has settled. Its sentence end still gives the next word a capital.
    All,
    /// Only the pause decision can change its mark or give the next word a capital.
    Pending,
}

/// Flags that say what may change, beside the flags of the words.
const HOLDS: [&str; 2] = ["frozen", "keeps_case"];

/// The flags of each word, whose `holds` say what may change.
fn flags(network: &Network, words: &[&str], holds: &[Hold]) -> Vec<Vec<f32>> {
    let n = words.len();
    let width = network.layers.iter().map(Vec::len).sum::<usize>();
    let mut z = vec![vec![0f32; network.look.len() - width]; n];
    let mut lower_allowed = true;
    for (i, &w) in words.iter().enumerate() {
        let a = rules::norm(w);
        let length = a.chars().count();
        let core: String = (w.replace('’', "'").chars())
            .filter(|&c| is_word_char(c) || c == '\'')
            .collect();
        let tail = w.trim_end_matches(['"', '\'', ')']);
        let allcaps = core.chars().count() > 1 && rules::is_upper(&core);
        let numeric = a.chars().any(|c| c.is_ascii_digit()) || has(units::NUMBER_WORDS, &a);
        let answer = units::has_class("not_clause", &a)
            || has(units::NUMBER_WORDS, &a)
            || has(MORE_ANSWERS, &a);
        let determiner = has(DETERMINERS, &a);
        let dangling = determiner || has(DANGLING, &a);
        let progressive = a.ends_with("ing") && length > 5;
        let clause_word = has(AUX, &a)
            || has(VERB_OBJ, &a)
            || has(CLAUSE_SUBJECT, &a)
            || has(MORE_CLAUSE_WORDS, &a)
            || units::has_class("clause_verb", &a)
            || progressive;
        let abbreviation = has(ABBREVIATIONS, &a);
        let hold = holds.get(i).copied().unwrap_or_default();
        let keep_period = dangling
            && join_dangle(
                i.checked_sub(1).map(|j| words[j]),
                w,
                words.get(i + 1).copied(),
                holds.get(i + 1).is_some_and(|h| *h != Hold::Free),
            ) == Some(false);
        let on = [
            tail.ends_with(['.', '?', '!']) && !abbreviation,
            capital_after(w) && hold != Hold::Pending,
            tail.ends_with([',', ';', ':']),
            lower_allowed && core.chars().next().is_some_and(char::is_uppercase) && !allcaps,
            dangling,
            has(NEVER_END, &a),
            answer,
            numeric,
            first_person(w).is_some(),
            !a.is_empty()
                && !answer
                && !units::has_class("func", &a)
                && !dangling
                && !numeric
                && a != "i"
                && length > 1,
            i == 0,
            i + 1 == n,
            allcaps,
            w.ends_with('.') && !w.ends_with("..") && w != "A." && !abbreviation,
            has(PREPOSITIONS, &a),
            a == "than",
            has(AUX, &a),
            has(VERB_OBJ, &a),
            progressive && !has(NOT_PROGRESSIVE, &a),
            has(CLAUSE_SUBJECT, &a),
            clause_word,
            length > 1 && !clause_word && !answer,
        ];
        lower_allowed = !(determiner
            && w.ends_with('.')
            && words.get(i + 1).is_some_and(|next| {
                let protected = holds.get(i + 1).is_some_and(|h| *h != Hold::Free);
                after_determiner(next, protected) != AfterDeterminer::Familiar
            }));
        let held = [
            keep_period || matches!(hold, Hold::All | Hold::Pending),
            hold != Hold::Free,
        ];
        for (name, on) in FLAGS.iter().zip(on).chain(HOLDS.iter().zip(held)) {
            if on {
                z[i][network.feature(name)] = 1.0;
            }
        }
    }
    z
}

/// The network with the drops `enabled` on, and the features of its decisions.
fn build(enabled: &[&str]) -> (Network, [usize; 5]) {
    let base: Vec<(&str, i32)> = FLAGS.iter().chain(&HOLDS).map(|&f| (f, 0)).collect();
    let mut s = Network::with_base(&base);
    let on: Vec<&str> = DROPS.into_iter().filter(|u| enabled.contains(u)).collect();
    let unit = |u: &str| format!("u_{u}");

    let mut a = Vec::new();
    // A content word that makes a sentence on its own.
    let block: [Input; 2] = [(0, "last"), (0, "allcaps")];
    let lone: [Input; 3] = [(0, "end"), (-1, "end"), (0, "content")];
    s.unit(&mut a, "lone_word", "", &lone, &[], &block, None);
    // Fragments of one to three plain words up to a period, after one.
    let need: [Input; 3] = [(-1, "end"), (0, "end"), (0, "plain")];
    s.unit(&mut a, "frag1", "", &need, &[], &block, None);
    let need: [Input; 4] = [(-2, "end"), (-1, "plain"), (0, "end"), (0, "plain")];
    let block2: [Input; 4] = [(-1, "end"), (0, "last"), (-1, "allcaps"), (0, "allcaps")];
    s.unit(&mut a, "frag2", "", &need, &[], &block2, None);
    let need: [Input; 5] = [
        (-3, "end"),
        (-2, "plain"),
        (-1, "plain"),
        (0, "end"),
        (0, "plain"),
    ];
    let block3: [Input; 6] = [
        (-2, "end"),
        (-1, "end"),
        (0, "last"),
        (-2, "allcaps"),
        (-1, "allcaps"),
        (0, "allcaps"),
    ];
    s.unit(&mut a, "frag3", "", &need, &[], &block3, None);
    s.close(a);

    // The drops, each at the word that carries the period, which a frozen word keeps.
    let mut b = Vec::new();
    let period: Input = (0, "lone_period");
    let frozen: Input = (0, "frozen");
    s.unit(
        &mut b,
        "u_dangle",
        "",
        &[period, (0, "dangling")],
        &[],
        &[frozen],
        None,
    );
    s.unit(
        &mut b,
        "u_lone_before",
        "",
        &[period, (1, "lone_word")],
        &[],
        &[frozen],
        None,
    );
    s.unit(
        &mut b,
        "u_lone_own",
        "",
        &[(0, "lone_word"), period],
        &[],
        &[frozen],
        None,
    );
    s.unit(
        &mut b,
        "u_than_next",
        "",
        &[period, (1, "w_than")],
        &[],
        &[(0, "answer"), (0, "last"), (0, "dangling"), frozen],
        None,
    );
    s.unit(
        &mut b,
        "u_aux_end",
        "",
        &[period, (0, "aux")],
        &[],
        &[
            (-1, "clause_subject"),
            (0, "last"),
            (0, "start"),
            (0, "dangling"),
            frozen,
        ],
        None,
    );
    s.unit(
        &mut b,
        "u_verb_end",
        "",
        &[period, (0, "verb_obj")],
        &[],
        &[(0, "last"), (0, "start"), frozen],
        None,
    );
    s.unit(
        &mut b,
        "u_ing_end",
        "",
        &[period, (0, "ing"), (-1, "aux")],
        &[],
        &[(0, "last"), frozen],
        None,
    );
    s.unit(
        &mut b,
        "u_frag_before",
        "",
        &[period],
        &[(1, "frag1"), (2, "frag2"), (3, "frag3")],
        &[(0, "answer"), (0, "last"), (0, "dangling"), frozen],
        Some(-1.0),
    );
    s.unit(
        &mut b,
        "u_frag_own",
        "",
        &[period],
        &[(0, "frag1"), (0, "frag2"), (0, "frag3")],
        &[(0, "last"), frozen],
        Some(-1.0),
    );
    s.close(b);

    // A sentence end that no drop takes, which a sentence before a preposition counts from.
    let mut b2 = Vec::new();
    let others: Vec<String> = (on.iter())
        .filter(|&&u| u != "before_prep")
        .map(|u| unit(u))
        .collect();
    let block: Vec<Input> = others.iter().map(|u| (0, u.as_str())).collect();
    s.unit(&mut b2, "kept_end", "", &[(0, "end")], &[], &block, None);
    s.close(b2);
    let mut b3 = Vec::new();
    let block: [Input; 11] = [
        (0, "frozen"),
        (-1, "kept_end"),
        (-2, "kept_end"),
        (-3, "kept_end"),
        (0, "start"),
        (-1, "start"),
        (-2, "start"),
        (0, "answer"),
        (0, "dangling"),
        (0, "last"),
        (1, "last"),
    ];
    s.unit(
        &mut b3,
        "u_before_prep",
        "",
        &[period, (1, "prep")],
        &[],
        &block,
        None,
    );
    s.close(b3);

    let mut c = Vec::new();
    let drops: Vec<String> = on.iter().map(|u| unit(u)).collect();
    let any: Vec<Input> = drops.iter().map(|u| (0, u.as_str())).collect();
    s.unit(&mut c, "drop_end", "", &[], &any, &[], Some(0.0));
    let comma: [Input; 2] = [(0, "comma"), (0, "never_end")];
    s.unit(
        &mut c,
        "drop_comma",
        "",
        &comma,
        &[],
        &[(0, "frozen")],
        None,
    );
    s.unit(
        &mut c,
        "upper_i",
        "",
        &[(0, "first_person")],
        &[],
        &[(0, "keeps_case")],
        None,
    );
    s.close(c);

    // The word after a join, and a one-word sentence's own word, take lower case, except after
    // a frozen word, whose period stays.
    let mut d = Vec::new();
    let any: [Input; 2] = [(-1, "drop_end"), (0, "u_lone_own")];
    let block: [Input; 4] = [
        (0, "first_person"),
        (0, "allcaps"),
        (0, "keeps_case"),
        (-1, "frozen"),
    ];
    s.unit(&mut d, "lower", "", &[(0, "cap")], &any, &block, Some(-1.0));
    s.unit(
        &mut d,
        "upper",
        "",
        &[(-1, "capital_end")],
        &[],
        &[(-1, "drop_end"), (0, "keeps_case")],
        None,
    );
    s.close(d);
    let outputs = ["drop_end", "lower", "drop_comma", "upper_i", "upper"].map(|n| s.feature(n));
    (s, outputs)
}

/// The network of the default setting, or of the wider one.
fn network(wide: bool) -> &'static (Network, [usize; 5]) {
    static DEFAULT_NETWORK: OnceLock<(Network, [usize; 5])> = OnceLock::new();
    static WIDE_NETWORK: OnceLock<(Network, [usize; 5])> = OnceLock::new();
    if wide {
        WIDE_NETWORK.get_or_init(|| build(&WIDE))
    } else {
        DEFAULT_NETWORK.get_or_init(|| build(&DEFAULT))
    }
}

/// Applies the network's case and punctuation decisions to one word.
fn apply(word: &str, [drop_end, lower, drop_comma, upper_i, upper]: [bool; 5]) -> String {
    let mut word = word.to_string();
    if upper_i && let Some(capital) = first_person(&word) {
        word = capital;
    }
    if upper && let Some(capital) = fillers::with_capital(&word, &Protected::default()) {
        word = capital;
    }
    if lower
        && !upper
        && let Some((at, c)) = word.char_indices().find(|&(_, c)| is_word_char(c))
    {
        word = format!(
            "{}{}{}",
            &word[..at],
            c.to_lowercase(),
            &word[at + c.len_utf8()..]
        );
    }
    // The run of marks at the end goes, keeping any quote marks or bracket after it.
    let drop = |word: &str, marks: [char; 3]| -> Option<String> {
        let inner = word.trim_end_matches(['"', '\'', ')']);
        let kept = inner.trim_end_matches(marks);
        (kept.len() < inner.len()).then(|| format!("{kept}{}", &word[inner.len()..]))
    };
    if drop_end && let Some(dropped) = drop(&word, ['.', '?', '!']) {
        word = dropped;
    }
    if drop_comma && let Some(dropped) = drop(&word, [',', ';', ':']) {
        word = dropped;
    }
    word
}

/// `words` with their capitals and punctuation fixed, one word for each, in the wider setting
/// if `wide`. `holds` says how much of each word may change, and words past its end are free.
pub(crate) fn punctuate(words: &[&str], wide: bool, holds: &[Hold]) -> Vec<String> {
    let (network, outputs) = network(wide);
    let z = network.run(flags(network, words, holds));
    (words.iter().zip(&z))
        .map(|(word, row)| apply(word, outputs.map(|f| row[f] > 0.5)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capitals_and_periods_follow_the_sentence() {
        let default = [
            (
                "we're shipping a patch. Release. That is due on Friday.",
                "we're shipping a patch release. That is due on Friday.",
            ),
            (
                "We could. test. The new branch",
                "We could test. The new branch",
            ),
            (
                "We should check. The report. Next week.",
                "We should check the report. Next week.",
            ),
            (
                "The tests run. Much faster. Than we hoped.",
                "The tests run much faster than we hoped.",
            ),
            ("the, little", "the little"),
            ("Can you, is it ready?", "Can you, is it ready?"),
            ("i think i'm ready.", "I think I'm ready."),
            ("an. the. And. OR. but.", "an the and. OR but."),
            ("I think so. Hope so.", "I think so. Hope so."),
            ("you can go, so.", "you can go, so."),
            ("Yes. No. Okay. Three.", "Yes. No. Okay. Three."),
            ("It works. Great. Thanks.", "It works. Great. Thanks."),
            ("the plan to. Finish it.", "the plan to. Finish it."),
            ("the plan to. finish it.", "the plan to finish it."),
            ("we need, a way", "we need, a way"),
            ("and, I think", "and I think"),
            ("I'll take the. Red one.", "I'll take the red one."),
            (
                "It works. On Friday we meet.",
                "It works. On Friday we meet.",
            ),
            ("(i), 'i' \"i'm\" i’ll i’ve.", "(I), 'I' \"I'm\" I’ll I’ve."),
            ("I met Mr. Smith. Today.", "I met Mr. Smith. Today."),
            ("", ""),
        ];
        let wide = [
            (
                "we're shipping a patch. Release. That is due on Friday.",
                "we're shipping a patch release that is due on Friday.",
            ),
            (
                "We could. test. The new branch",
                "We could test the new branch",
            ),
            (
                "the library stays open. Until nine on Mondays.",
                "the library stays open until nine on Mondays.",
            ),
            (
                "We should check. The report. Next week.",
                "We should check the report next week.",
            ),
            (
                "My brother is. Learning how. To fix bikes.",
                "My brother is learning how to fix bikes.",
            ),
            ("Yes. The red one. I think.", "Yes. The red one. I think."),
            ("I met Mr. Smith. Today.", "I met Mr. Smith. Today."),
            ("Ask Dr. Jones. Thanks.", "Ask Dr. Jones. Thanks."),
        ];
        for (cases, is_wide) in [(&default[..], false), (&wide[..], true)] {
            for (text, want) in cases {
                let words: Vec<&str> = text.split_whitespace().collect();
                assert_eq!(punctuate(&words, is_wide, &[]).join(" "), *want, "{text:?}");
            }
        }
    }

    #[test]
    fn a_period_after_an_article_or_possessive_goes_even_before_a_name() {
        for wide in [false, true] {
            for (text, want) in [
                ("I'll take the. Red one.", "I'll take the red one."),
                ("Check the. Latest changes.", "Check the latest changes."),
                ("Try a. Faster build.", "Try a faster build."),
                ("Use my. Home folder.", "Use my home folder."),
                ("Use the. Linux kernel.", "Use the Linux kernel."),
                ("Try the. GitHub repo.", "Try the GitHub repo."),
                ("Try an. iOS build.", "Try an iOS build."),
                ("Test our. GPU now.", "Test our GPU now."),
                ("Write the. I here.", "Write the I here."),
                ("Type the. I'm here.", "Type the I'm here."),
                ("Run their. CustomTool.", "Run their CustomTool."),
            ] {
                let words: Vec<_> = text.split_whitespace().collect();
                assert_eq!(punctuate(&words, wide, &[]).join(" "), want);
            }
        }
    }

    #[test]
    fn a_verb_phrase_can_end_before_a_new_sentence() {
        for wide in [false, true] {
            for text in [
                "We could. Then again, maybe not.",
                "Use the old one if you must. It works.",
                "Run it if you like. We can wait.",
                "That's how it's going to be. Then we ship.",
                "I don't want to. Let's go.",
                "I want to. Actually, wait.",
                "That's the way it has to be.",
            ] {
                let words: Vec<_> = text.split_whitespace().collect();
                assert_eq!(punctuate(&words, wide, &[]).join(" "), text);
            }
        }
    }

    #[test]
    fn a_dangling_period_and_the_next_capital_change_together() {
        for wide in [false, true] {
            for (text, want) in [
                ("We tried and. It's fine.", "We tried and it's fine."),
                ("I want to. Actually see it.", "I want to actually see it."),
                ("I talked to. Sarah replied.", "I talked to. Sarah replied."),
                ("I talked to. I forgot who.", "I talked to. I forgot who."),
                ("We agreed to. I'll call.", "We agreed to. I'll call."),
                ("We agreed to. IT called.", "We agreed to. IT called."),
            ] {
                let words: Vec<_> = text.split_whitespace().collect();
                assert_eq!(punctuate(&words, wide, &[]).join(" "), want);
            }
        }
    }

    #[test]
    fn a_sentence_end_that_stays_gives_the_next_word_a_capital() {
        for wide in [false, true] {
            for (text, want) in [
                (
                    "The build is done. we can ship it today.",
                    "The build is done. We can ship it today.",
                ),
                (
                    "Sentence boundaries. so for example",
                    "Sentence boundaries. So for example",
                ),
                ("Ready? let's go! it's time.", "Ready? Let's go! It's time."),
                ("I'll take the. red one.", "I'll take the red one."),
                (
                    "Call Dr. smith at 4 p.m. today.",
                    "Call Dr. smith at 4 p.m. today.",
                ),
                ("Wait... maybe later.", "Wait... maybe later."),
                (
                    "Files, folders, etc. and more.",
                    "Files, folders, etc. and more.",
                ),
                ("Example Inc. and its tools.", "Example Inc. and its tools."),
                (
                    "Give it approx. ten minutes.",
                    "Give it approx. ten minutes.",
                ),
                ("It works. --force stays.", "It works. --force stays."),
                ("It works. .gitignore stays.", "It works. .gitignore stays."),
                (
                    "It works. iOS stays. src/lib.rs too.",
                    "It works. iOS stays. src/lib.rs too.",
                ),
            ] {
                let words: Vec<_> = text.split_whitespace().collect();
                assert_eq!(punctuate(&words, wide, &[]).join(" "), want, "{text}");
            }
        }
    }

    #[test]
    fn held_words_keep_what_they_hold() {
        use Hold::{All, Case, Free};
        for wide in [false, true] {
            let fix = |text: &str, holds: &[Hold]| {
                let words: Vec<&str> = text.split(' ').collect();
                punctuate(&words, wide, holds).join(" ")
            };
            // The period after an article goes even before a protected word.
            assert_eq!(
                fix("I'll call the. Ada team.", &[Free, Free, Free, Case]),
                "I'll call the Ada team."
            );
            assert_eq!(fix("the. i said", &[Free, Case]), "the i said");
            assert_eq!(fix("to. The Hague", &[Free, Case, Case]), "to. The Hague");
            // A settled period stays, even before a one-word sentence.
            let own = if wide {
                "Release that is"
            } else {
                "Release. That is"
            };
            assert_eq!(
                fix("patch. Release. That is", &[All]),
                format!("patch. {own}")
            );
            assert_eq!(fix("and. It's working.", &[All]), "and. It's working.");
            assert_eq!(fix("the, little", &[All]), "the, little");
            assert_eq!(fix("and. It's working.", &[]), "and it's working.");
        }
    }

    #[test]
    fn the_networks_look_three_words_ahead_at_most() {
        for wide in [false, true] {
            let (network, _) = network(wide);
            assert!(network.layers.iter().flatten().all(|u| u.look <= 3));
        }
    }
}

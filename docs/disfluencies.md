# Disfluencies

The [filler rules](fillers.md) take out hesitations and stutters. A disfluency tagger goes
further, taking out false starts, repairs, repeated phrases and filler words, once over each
whole utterance. It only deletes, so every word left is a word the speech model wrote.

```text
We need to, we need to fix the the login page first.
We need to fix the login page first.
```

```rust
use std::sync::Arc;
use telmo::disfluency::{Guards, Tagger};
use telmo::{Options, SpecialWords};

let pack = "disfluency-tagger-1-q8_0.pack";
let tagger = Arc::new(Tagger::load(pack.as_ref(), &Options::default())?);
let mut words = SpecialWords::new();
words.set_disfluencies(Some(tagger.clone()));
words.set_guards(Guards::for_language("en"));
let text = model.transcribe_biased(&samples, &words)?.text;

// Or on text alone.
let clean = tagger.remove("Um, so I think we should move the the config.");
```

The tagger is trained on English, so set it only for English speech. The filler rules run as
part of it, whatever `set_fillers` says. Special words and spoken forms' words always stay.
The rules read a word in any spelling as a word, so "So in src/engine.rs" loses its "So" just as
"So in source slash engine dot rs" does.

`Tagger::hand_written()` needs no pack. Its rules use each word's spelling, word class, and
next three words. They remove cut-off words ("the des design"), repeated words and two-word
phrases, and opening and trailing markers. A short word can be a name or an acronym. Apart
from a lone lower-case letter, the rules look for a completion, a trailing hyphen, or a
repeat around it ("who w who") before treating it as a fragment.

## Guards

`words.set_guards(Guards::for_language("en"))` keeps words that some deletion would take where
dictation needs them, whichever stage made it, the filler rules included.

| Guard | Keeps |
|---|---|
| Symbols | a spoken symbol and the words beside it, as in "source slash engine dot rs" and "dash dash force dash push" |
| Units | a short unit after a number, as in "5 mm" |
| Mentions | a filler talked about as a word ("delete ums") and a quoted word |
| Lists | items that share their first word when a third item or an "and" shows a list, as in "cleaner build, cleaner layout, cleaner tests" |
| Straddles | a cut that would leave a broken repeat, as in "we just need to uh we need to" |
| Parallels | a phrase said again in parallel or in contrast, as in "what they prefer what they not prefer" |
| Senses | "so" and "well" in their own sense, as in "I think so", "so strong" and "as well" |

Over a finished utterance or a whole transcript the guards read up to ten words ahead, so a list
keeps its items when the third comes later ("set up like a cleaner build, cleaner layout for that
one screen, cleaner tests"). In a stream's text so far they read three.

On 112,000 words of seven AMI meeting series they undo 58 of the tagger's 12,520 deletions.
`examples/disfluency.rs` with `--guards` writes each word's decision with and without them, and
`Guards::veto` applies them to any deletions.

## What goes

A word goes when the filler rules delete it, when one of these rules does, or when the tagger
tags it as a disfluency with enough confidence.

| Rule | Example |
|---|---|
| A word cut off and started again | "the mi mic microphone" |
| A preposition and determiner started again | "in our in your folder" |
| A repair after "sorry" between commas, or "or rather" | "the red, sorry, the blue one" |
| A two-word phrase said twice in a row | "it has to has to work" |
| A function word said twice | "you would have to to make it" |
| "so", "well", "yeah", "okay", "oh", "right", "anyway" or "I mean" opening a sentence before a clause | "So I think we should stop." |
| A trailing "so", "and yeah", "but yeah" or "you know", and "you know" or "I mean" between commas | "we need, you know, a way" |

The tagger reads the utterance as the speech model wrote it, hesitations included, since they
often mark a repair. It gives each word a probability of being a hesitation, a filler, the
abandoned start of a repair (a reparandum) or an editing term ("I mean", "sorry"). A word in a
run of repeated words goes at one threshold, and any other word at the threshold of its most
likely tag. The pack carries the thresholds the tagger was tuned with.

Punctuation and capitals are tidied as for fillers. A sentence end on a deleted word moves to the
word before, and a capital at a sentence's start moves to the next word.

## Capitals and punctuation

`words.set_punctuation(Punctuation::for_language("en"))` fixes capitals and punctuation after the
cleanup. The pronoun "i" takes a capital. A plain lower-case word takes one after a sentence end
("It's done. we can ship." becomes "It's done. We can ship."). The rules leave the next word's
case alone after initials, common titles, dotted abbreviations, and ellipses. If a pause leaves
an extra period, the next word can get an extra capital too.

A period after an article or possessive goes when the next word comes. "I'll take the. Red one."
becomes "I'll take the red one." The pronoun "I", special words, acronyms, and mixed-case words
keep their spelling. A single capital other than "A" stays uppercase ("the C compiler").
Across a pause the model can give the next word's case from hearing it in context.
Otherwise the rules lower a plain capital, even on a name ("the. Linux kernel"
becomes "the linux kernel"). Add the name to the special words to keep its spelling.

After other words that often leave a sentence unfinished, the period and the next capital go
together. Only common function words and sentence adverbs qualify. The rules keep the period
when a short verb phrase can end the sentence ("We could. Then again, maybe not.").

The rules can also join a one-word sentence or a short fragment without a verb, or drop a period
before "than". A comma goes from a word that can't end a clause when a removed hesitation left
it there ("the, uh, little" gives "the little"). Only case and the marks at a word's end change.

`Punctuation::joining_more()` joins more of what a pause split, as dictation has it.

```text
We're shipping a patch. Release. That is due on Friday.
We're shipping a patch release that is due on Friday.
```

It also joins a fragment's own period, one after an auxiliary with no subject ("My brother is.
Learning how") and one before a preposition after four words or more ("the library stays open.
Until nine."). In conversation a few real sentence ends go with them.

Special words keep their spelling, capitals included.

## In a stream

A stream can't change settled text, and the tagger reads a whole utterance. So with a tagger
set, an utterance's words stay tentative until it ends. The tentative text shows the utterance so
far with its fillers left out, and the last pass settles the cleaned text. That is one tagger
pass per utterance, after its last pass.

With a tagger, each utterance is cleaned on its own, without the words before it, so a repeat
split across two utterances ("fix the login", then "login page") stays. The filler rules alone
read across them. The one exception is a restart, where an utterance starts by saying the last
words before the pause again, after a hesitation or an editing word if any ("we need to, I
guess.", then "well, I guess we need to"). The stream sees both sides there, so the copy and the
words before it go, and the sentence goes on ("we need to, I guess we need to"). They stay, with
a comma before them, when they start a special word or follow a "no", which takes back more than
the copy. A list with neither fillers nor a tagger keeps every word of a restart, with a comma
where the pause was. [Streaming](streaming.md) says how the pause is decided.

Without a tagger, words settle as the stream goes. The guards and the punctuation rules look up to
three words ahead, so a word can settle before the words that would change their decision come,
and a list whose third item comes later than that loses its first item.

A settled period gives the next word a capital. At a pause an utterance's final period stays
tentative until the next word settles. A continuation heard across a pause can join a sentence
even where the words alone would keep the period. The period stays if the recording ends first.

## The pack

The tagger is Ettin's 68M encoder (a ModernBERT) fine-tuned in two members whose probabilities
are averaged. `telmo transcribe --remove-disfluencies` downloads its pack on first use, from a
release of this repository that `disfluency::PACK_DOWNLOAD` pins by size and SHA-256, and
`disfluency::PACK_NOTICE` says what it's made from and under which licences. A pack put in the
cache by hand is checked against the same pins before its first use. A checkpoint
(`model.safetensors`, `config.json`, `tokenizer.json` and `tagger.json`) converts into a pack.

```text
cargo run --release --example pack -- disfluency-tagger disfluency-tagger-1-q8_0.pack
```

The pack's weights are q8_0, as for Parakeet, and it takes 158 MB. Its deletions equal those of
the f32 weights on 99.6% of the development utterances.
`Tagger::load` also takes the checkpoint's directory and converts it in memory.

## Speed

On 4 threads of an Intel Core i9-13980HX, a 40-word text (about 49 tokens) takes 55 ms at the
median and 65 ms at the 95th percentile, both members, the rules and the tokenizer included.
`cargo bench --bench disfluency -- PACK ROWS.jsonl --threads 4 --words 40` measures it. A text
longer than one window of 128 tokens is read in windows that each take up to 60 words before
them as context, so it costs more for each word. 500 words took 1.5 s on 4 threads of a busy
machine.

Streamed with Granite on the same 4 threads, 143 utterances of dictation settled a median 0.2 s
later from the end of speech than with the filler rules alone. `examples/stream` gives both
with `--fillers` and `--disfluencies`.

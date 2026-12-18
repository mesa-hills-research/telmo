# Disfluencies

The [filler rules](fillers.md) remove hesitations and stutters. A disfluency tagger also removes
false starts, repairs, repeated phrases, and filler words. It runs once per complete utterance
and only deletes words. Every remaining word came from the speech model.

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

// Apply the tagger directly to text.
let clean = tagger.remove("Um, so I think we should move the the config.");
```

Use the tagger only for English speech. It was trained on English and applies the filler rules
regardless of the `set_fillers` setting. It keeps special words and the written forms of spoken
entries. The rules recognize words regardless of spelling. For example, the opening "So" drops
out of both "So in src/engine.rs" and "So in source slash engine dot rs".

`Tagger::hand_written()` needs no pack. It uses a network of hand-written rules based on each
word's spelling, word class, and the next three words. It removes:

- Cut-off words ("the des design")
- Repeated words and two-word phrases
- Markers at the start or end of a sentence

A short word can be a name or an acronym. Apart from a lone lower-case letter, the rules look
for a completion, a trailing hyphen, or a repeat around it ("who w who") before treating it as a
fragment.

## Guards

Use `words.set_guards(Guards::for_language("en"))` to protect words you need in dictation.
Guards can override deletions at any stage of cleanup, including filler removal.

| Guard | Keeps |
|---|---|
| Symbols | a spoken symbol and the words beside it, as in "source slash engine dot rs" and "dash dash force dash push" |
| Units | a short unit after a number, as in "5 mm" |
| Mentions | a filler mentioned by name ("delete ums") or a quoted word |
| Lists | items with the same first word if a third item or an "and" signals a list ("cleaner build, cleaner layout, cleaner tests") |
| Straddles | words whose removal would leave an incomplete repetition ("we just need to uh we need to") |
| Parallels | a phrase repeated for parallelism or contrast ("what they prefer what they not prefer") |
| Senses | meaningful uses of "so" and "well" ("I think so", "so strong", "as well") |

For a complete utterance or transcript the guards look up to ten words ahead. This helps them
recognize a list even if the third item comes later ("set up like a cleaner build, cleaner
layout for that one screen, cleaner tests"). For partial text in a stream they look three
words ahead.

On 112,000 words from seven AMI meeting series the guards reversed 58 of the tagger's 12,520
deletions. To see the decision for each word with and without guards, run
`examples/disfluency.rs` with `--guards`. Use `Guards::veto` to apply the guards to any set of
deletions.

## What goes

Telmo removes a word if the tagger is confident it's a disfluency or if the filler rules or
one of the following rules call for its removal.

| Rule | Example |
|---|---|
| A word cut off and started again | "the mi mic microphone" |
| A preposition and determiner followed by the same preposition and another determiner | "in our in your folder" |
| A repair marked by "sorry" between commas or by "or rather" | "the red, sorry, the blue one" |
| A two-word phrase repeated immediately | "it has to has to work" |
| A repeated function word | "you would have to to make it" |
| "so", "well", "yeah", "okay", "oh", "right", "anyway", or "I mean" before the first clause of a sentence | "So I think we should stop." |
| A trailing "so", "and yeah", "but yeah", or "you know", or "you know" or "I mean" between commas | "we need, you know, a way" |

The tagger takes the utterance exactly as the speech model wrote it. Hesitations often signal
a repair, so the tagger needs them too. It estimates the probability that each word is a
hesitation, a filler, the abandoned start of a repair (a reparandum), or an editing term
("I mean", "sorry").

All words in a run of repeated words use one deletion threshold. Each other word uses the
threshold for its most likely tag. The pack stores the thresholds used to tune the tagger.

The same punctuation and capitalization rules apply as for fillers. A sentence-ending mark
on a deleted word moves to the preceding word. A capital at the start of a sentence moves to
the next word.

## Capitals and punctuation

Use `words.set_punctuation(Punctuation::for_language("en"))` to correct capitalization and
punctuation after cleanup. The rules capitalize the pronoun "i" and remove a period when it
marks a pause rather than the end of a sentence:

- After a word that leaves the sentence unfinished ("I'll take the. Red one.")
- Before a one-word sentence or a short fragment without a verb
- Before "than"

After removing a period, Telmo lowercases the next word when appropriate. When enabled, the
rules handle all commas left by deleted hesitations. They remove a comma after a word
that can't end a clause ("the, uh, little" becomes "the little"). Only letter case and
punctuation at the end of a word can change.

The rules also capitalize a plain lower-case word after a sentence end ("It's done. we can
ship." becomes "It's done. We can ship."). They leave the next word's case alone after initials,
common titles, dotted abbreviations, and ellipses. If a pause leaves an extra period, the next
word can get an extra capital too.

A period after an article or possessive ("a", "an", "the", "my", "our", "your", "their", or
"its") goes when the next word comes. "I'll take the. Red one." becomes "I'll take the red one."
The pronoun "I", special words, acronyms, and mixed-case words keep their spelling. A single
capital other than "A" stays uppercase ("the C compiler"). Across a short pause, if the model
heard the same word in context, the word takes the case the model gave it there. Otherwise the
rules lower a plain capital, even on a name ("the. Linux kernel" becomes "the linux kernel").
Add the name to the special words to keep its spelling.

After other words that often leave a sentence unfinished, the period and the next capital go
together. Only common function words and sentence adverbs qualify. The rules keep the period
before a capital when a short verb phrase can end the sentence ("We could. Then again, maybe
not.").

For dictation, `Punctuation::joining_more()` joins more phrases split by pauses.

```text
We're shipping a patch. Release. That is due on Friday.
We're shipping a patch release that is due on Friday.
```

This setting also removes the period at the end of a fragment and the period after an auxiliary
without a subject ("My brother is. Learning how"). After four or more words it removes a period
before a preposition ("the library stays open. Until nine."). In conversation it can remove a
few genuine sentence boundaries.

Special words keep their spelling and capitalization.

## In a stream

The tagger needs the whole utterance and the stream can't change settled text. With a tagger,
all words stay tentative until the utterance ends. Tentative text shows the utterance so far
without fillers. The tagger runs once after the final recognition pass and the cleaned text
settles.

The tagger processes each utterance independently. A repeat split across two utterances
("fix the login" then "login page") stays. The filler rules alone can use words from the
previous utterance.

Restarts are an exception. The speaker repeats the last words before a pause, possibly after
a hesitation or an editing word. For example, "we need to, I guess." might be followed by
"well, I guess we need to". The stream uses both sides of the pause to recognize the restart.

- With a tagger, Telmo removes the copy and the words before it in the new utterance. The
  sentence continues ("we need to, I guess we need to").
- If those words start a special word or follow a "no", they stay with a comma before them.
  The "no" signals that the speaker is taking back more than the repeated words.
- With neither filler removal nor a tagger, Telmo keeps the entire restart and inserts a
  comma at the pause. See [Streaming](streaming.md) for how Telmo handles pauses.

Without a tagger, words settle as the stream progresses. Guards and punctuation rules look
up to three words ahead. A word may settle before the context that would change the decision
arrives. For example, a list loses its first item if the third comes too late.

A settled period gives the next word a capital. At a pause, an utterance's final period stays
tentative until the next word settles. A continuation heard across a pause can join a sentence
even where the words alone would keep the period. The period stays if the recording ends first.

## The pack

The tagger averages the probabilities of two ensemble members. Both are fine-tuned versions
of Ettin's 68M encoder (ModernBERT).

On first use, `telmo transcribe --remove-disfluencies` downloads the pack from
a release of this repository. `disfluency::PACK_DOWNLOAD` pins the size and SHA-256. Telmo
checks the same values before first use if you put the pack in the cache yourself.
`disfluency::PACK_NOTICE` lists the sources and licences.

To convert a checkpoint, put `model.safetensors`, `config.json`, `tokenizer.json`, and
`tagger.json` in the checkpoint directory and run:

```text
cargo run --release --example pack -- disfluency-tagger disfluency-tagger-1-q8_0.pack
```

The 158 MB pack uses q8_0 weights like Parakeet. On 99.6% of development utterances it produced
the same deletions as the f32 weights. `Tagger::load` also accepts the checkpoint directory
and converts the weights in memory.

## Speed

On 4 threads of an Intel Core i9-13980HX, processing 40 words (about 49 tokens) took 55 ms at
the median and 65 ms at the 95th percentile. This includes both members, the rules, and the
tokenizer. To measure it, run `cargo bench --bench disfluency -- PACK ROWS.jsonl --threads 4 --words 40`.

Text longer than 128 tokens spans several windows. Each window uses up to 60 preceding words
as context, so processing costs more per word. On 4 threads of a busy machine, 500 words took
1.5 s.

Granite streamed 143 utterances of dictation on the same 4 threads. The median delay from the
end of speech until the words settled was 0.2 s longer with the tagger than with the filler
rules alone. Use `--fillers` and `--disfluencies` in `examples/stream` to compare them.

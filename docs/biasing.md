# Special words

Speech models often misspell names and technical terms that were rare in training. Examples
include "Fauchelevent" and "kubectl". Add these words to a list to make the decoder favour
them when the audio supports a match. In the tests below, the list had little effect on
accuracy for ordinary speech.

```rust
use telmo::{Model, Options, SpecialWords};

let model = Model::load("granite-int8.pack".as_ref(), &Options::default())?;
let mut words = SpecialWords::new();
words.add("Fauchelevent")?;
words.add("kubectl")?;
// add_code_word accepts even one- and two-letter words.
words.add_code_word("rg")?;
for (word, why) in model.unusable_special_words(&words) {
    eprintln!("{word} is left out. {why}");
}
let text = model.transcribe_biased(&samples, &words)?.text;
```

Use the spelling and capitalization you want in the transcript, in Unicode NFC. Adding "mcp"
favours "mcp" and adding "MCP" favours "MCP". Enter a phrase like "Visual Studio Code" as one
entry to favour all its words together.

Separate words with spaces. Telmo doesn't yet support Japanese, Chinese, Thai, or other scripts
written without spaces. The list rejects characters from those scripts.

For streaming, pass the list to `Stream::set_special_words` or `Streamer::set_special_words`.
The list takes effect with the next utterance, so you can change it between utterances. With
an empty list, both models decode exactly as they do with `transcribe`.

## Spoken forms

Some technical terms sound different from their spelling. For example, people say "engine x"
for Nginx and "cube control" for kubectl. Add a spoken form to replace every occurrence of
that phrase in the transcript with the spelling you want.

```rust
words.add_code_word("kubectl")?;
words.add_spoken("kubectl", "cube control")?;
words.add_spoken("Nginx", "engine x")?;
// The models often write MySQL as "Mysql" or "mysql".
words.add_spoken("MySQL", "MySQL")?;
```

During decoding Telmo favours spoken forms just like special words. It tries each form as
written, with the first letter capitalized, and in title case. This helps the decoder recognize
near misses like "gpt6-luna".

After decoding Telmo replaces each whole-word match with the exact spelling you supplied,
even at the start of a sentence. The replacement tokens use the frames of the original tokens,
so decoding the transcript's tokens still gives the transcript text.

- Matching ignores ASCII case. "engine x", "Engine X", and "ENGINE X" all match.
- A new word, punctuation, or the end of the audio must follow the form. For example, "cube
  controls" stays unchanged.
- If matches overlap, the earliest match wins. If they start together, the longest wins.

A word can be its own spoken form to correct capitalization. Use this only if the lowercase
spelling isn't an everyday word. Otherwise you could turn every "rust" into "Rust". The same
risk applies to everyday phrases. Registering "read me" for README would turn "read me a
story" into "README a story". In the test below, "standard in" for stdin turned "standard in
the art" into "stdin the art".

The spoken form follows the rules of `add` and needs at least three letters or digits. The
written word follows the rules of `add_code_word`. Each form can map to only one word. Adding
an existing form returns `Duplicate` even if the capitalization differs. Forms and words both
count toward `MAX_WORDS`.

Unlike `add`, `add_spoken` doesn't favour the written word itself. For example, you can register
"rip grep" for `rg` without favouring the two letters.

In a stream, the replacement for a spoken form settles as a unit. The same applies to a
multiword entry like "Claude Code" when the model transcribes it as written. A possible
match holds back its words while later words might still change. The wait ends when the match
completes, a stable word rules it out, or the utterance ends. Each entry can hold back at most
its own words.

## Limits

`SpecialWords::add`, `add_code_word`, and `add_spoken` return a `Rejection` for invalid entries.
`Model::unusable_special_words` lists words and forms the model's vocabulary can't spell.

The written replacement for a spoken form can contain any printable ASCII character. Telmo
uses [written-only pieces](paths.md) for missing characters. A word you want the decoder to
favour can't use these pieces because the model can't emit them.

| Limit | Value |
|---|---|
| Words and spoken forms in a list | 1,000 (`SpecialWords::MAX_WORDS`) |
| Characters in a word, spaces included | 64 (`MAX_CHARS`) |
| Words separated by spaces in one entry | 5 (`MAX_PARTS`) |
| Tokens per spelling in the model's vocabulary | 32 (`MAX_TOKENS`). Telmo skips longer spellings. |
| Letters or digits, unless a word is added with `add_code_word` | at least 3 |
| Characters | no control characters, combining marks, or scripts written without spaces |

Telmo doesn't apply the tokenizer files' Unicode normalization to special words. It rejects
decomposed accents ("e" followed by a combining acute) and leaves compatibility characters
like full-width letters unchanged.

## How it works

Telmo tokenizes each word twice, once as written and once with the first letter capitalized
("kubectl" and "Kubectl"). The first token carries the word-start marker. Spoken forms get
the three capitalization variants described above and are replaced after decoding.

### Granite

Granite decodes greedily and then looks for special words in the CTC output. For each word,
dynamic programming finds the best alignment across frames without fixing the start or end.
The search tracks paths that cover a word from greedy decoding separately from paths that
don't.

Granite compares the alignment with the greedy path over the same frames. To replace the
greedy words, the alignment must cover at least one whole word and leave no partial words.
Its score plus a bonus per token must beat the greedy score by the required margin. The best
match wins when spotted words overlap. In a stream a spotted word settles all at once.

### Parakeet

Parakeet uses beam search over a prefix tree of word tokens with Aho-Corasick failure links.
A search state records the text, the next frame to read, the tokens already emitted on that
frame, and the position in the tree. The search merges identical states and keeps the best 4
at each step by default.

Each hypothesis expands to the blank and the 4 highest-scoring tokens at every duration.
Parakeet ranks each token by its best duration. The score includes the token logit, the
change in bonus, and the duration score. If that duration reaches the end of the audio, the
score also accounts for losing the bonus for an unfinished word.

Hypotheses at the earliest frame expand together. The joint and prediction networks each read
their weights once for the whole group.

Each token of a potential special word earns a provisional bonus. A new word, punctuation, or
the end of the audio confirms a match. Tokens in complete matches keep their bonuses. Each
token counts only once even when matches overlap ("New" and "New York").

A complete match inside an unfinished one keeps its bonus. For example, if the list contains
"York" and "New York city" but the speaker stops at "New York", only "York" keeps its bonus.
The rest of the provisional bonus is lost.

As soon as a hypothesis reaches the end of the audio, Parakeet computes its final score.
Like NVIDIA's NeMo, Parakeet chooses the hypothesis with the best final score per token.
Otherwise a path that skips speech with long blanks can score as well as the right text.

### Protecting ordinary words

- Use `add_code_word` for words with only one or two letters or digits. The list rejects them
  otherwise.
- A word that takes only one vocabulary token is already familiar to the model. It earns half
  the bonus, so Granite never spots it at the default margin.
- Short words provide less acoustic evidence. Granite requires a larger margin over greedy
  decoding for words with fewer than five letters or digits. Each missing letter or digit adds
  the short-word margin. At the defaults, a four-letter word needs 2 + 3 = 5 and a three-letter
  word needs 2 + 3 × 2 = 8.

Use `Boost::new` to set the strength and `Boost::with_short_word_margin` to set the extra margin
for short words. Apply the settings with `SpecialWords::set_boost`.

| Setting | Default | Range | Meaning |
|---|---:|---|---|
| `bonus` | 1.5 | 0 to 10 | Parakeet's bonus for each token of a special word, in log probability |
| `beam` | 4 | 1 to 16 | Hypotheses Parakeet's beam search keeps |
| `spotting_bonus` | 4 | 0 to 10 | Granite's bonus for each token of a spotted word |
| `spotting_margin` | 2 | 0 to 50 | Required lead over the greedy score after adding the bonus |
| `short_word_margin` | 3 | 0 to 50 | Extra margin per letter or digit short of five |

## Accuracy

The tables compare word error rates (WER) with and without a list on the same audio. The
baseline uses greedy decoding. Granite used int8 weights and Parakeet used q8_0. Scoring used
the Open ASR leaderboard's English normalizer. The 95% intervals for changes in WER come from
a paired bootstrap over utterances.

The tests define a rare word as one missing from a 170,000-word English list (SCOWL size 70
with British spellings). Most are names like Fauchelevent, Nyiragongo, or Tendulkar.

- Each test divides utterances containing rare words into four groups by chapter or, for
  FLEURS, by sentence. Each group gets a list of 300 words. It includes all the group's rare
  words plus rare words from other sets that don't occur in the group.
- The ordinary speech test uses 300 identifiers from a Rust code base that aren't in the
  English list. Examples include kubectl, serde, tokio, impl, cfg, mutex, uuid, and ratatui.

After tuning on LibriSpeech test-clean and test-other, the tests used separate sets. The
limits were set before each run:

- Ordinary speech WER can rise by at most 0.05 percentage points. The upper end of the
  interval must be at most 0.10 points.
- Rare word recall must rise by at least 10 percentage points. WER on utterances containing
  rare words must not rise.
- At most 2 listed words per 1,000 ordinary utterances can replace other words.

### FLEURS English

FLEURS is an evaluation set for both models, so neither should have been trained on it. The
ordinary speech test used all 1,041 utterances in the English dev and test splits. The rare word test
used the 181 utterances containing rare words (293 occurrences of 133 words). Both models met
every limit.

| | Granite | Granite with the list | Parakeet | Parakeet with the list |
|---|---:|---:|---:|---:|
| Rare words transcribed right | 34.5% | 68.9% | 32.1% | 46.8% |
| WER of the rare-word utterances | 11.98% | 9.54% | 12.30% | 11.36% |
| WER of all 1,041 utterances | 6.38% | 6.38% | 6.59% | 6.53% |
| Listed words put in place of other words | | 0 | | 0 |

The change in WER of all utterances was +0.00 points for Granite and −0.06 (−0.14 to +0.02) for
Parakeet.

### LibriSpeech dev

The first check used dev-clean (2,703 utterances) and dev-other (2,864). Together they
contained 874 utterances with rare words. Parakeet met every limit. Its interval for
dev-other was just within the limit.

Granite had no extra margin for short words at the time. It met the WER and recall limits but
substituted 22 listed words in 5,567 utterances (4 per 1,000). Nearly all were three- or
four-letter identifiers. For example, "mamma" became "mma", "lean" became "lan", and "say"
became "sha".

These errors prompted the extra margin for short words. With that margin, Granite made only
1 such substitution on dev. The second result isn't an independent check because dev had
already informed the choice of settings.

| | Granite | Granite with the list | Parakeet | Parakeet with the list |
|---|---:|---:|---:|---:|
| Rare words transcribed right | 59.8% | 86.8% | 43.7% | 72.7% |
| WER of the rare-word utterances | 3.95% | 2.39% | 5.53% | 3.78% |
| WER change, dev-clean | | +0.01 (+0.00 to +0.02) | | −0.09 (−0.20 to −0.01) |
| WER change, dev-other | | +0.01 (+0.00 to +0.02) | | +0.03 (−0.03 to +0.10) |
| Listed words put in place of other words | | 22 | | 2 |

### LibriSpeech train-clean

The second check used 114 randomly selected chapters of train-clean-100. It included 1,399
utterances with rare words and used the first 2,000 utterances as ordinary speech. Both models
met every limit. The test is lenient because both models were most likely trained on these
recordings.

| | Granite | Granite with the list | Parakeet | Parakeet with the list |
|---|---:|---:|---:|---:|
| Rare words transcribed right | 84.9% | 95.0% | 49.2% | 74.3% |
| WER of the rare-word utterances | 1.51% | 1.12% | 3.82% | 2.74% |
| WER of 2,000 utterances | 0.82% | 0.82% | 2.06% | 2.05% |
| Listed words put in place of other words | | 0 | | 0 |

### Choosing the settings

Tuning used LibriSpeech test-clean and test-other. Parakeet's default bonus was chosen by
comparing results on half the rare word groups and 1,000 ordinary utterances.

| Parakeet bonus | Rare words right | Ordinary WER change, clean and other | Listed words inserted |
|---|---:|---|---:|
| greedy | 45.3% | | 0 |
| 1 | 67.3% | −0.03, −0.11 | 0 |
| 1.5 (default) | 71.2% | +0.00, −0.03 | 1 |
| 2 | 75.0% | +0.03, +0.03 | 3 |

In an earlier version of the search, a bonus of 2 exceeded the interval limit on part of
test-other. The default is therefore 1.5.

Granite's default short-word margin was chosen using both halves of the rare word groups and
all 5,559 ordinary test utterances. The spotting bonus was 4 and the margin was 2.

| Granite short-word margin | Rare words right | Of them, 4-letter words | Listed words inserted in 5,559 utterances |
|---|---:|---:|---:|
| greedy | 65.4% | 56.2% | |
| 0 | 85.8% | 76.4% | 7 |
| 1 | 85.6% | 73.0% | 1 |
| 3 (default) | 85.6% | 73.0% | 0 |
| 4 | 85.1% | 67.4% | 0 |

The extra margin has no effect on words of five letters or more. For Granite, CTC prefix
beam search over the same token tree increased WER on ordinary speech. Word spotting left
WER unchanged, so Granite uses word spotting.

### Other languages

The test used the first 100 FLEURS test utterances in each of the other languages. Neither
model substituted a listed identifier for another word.

| Language | Granite | Granite with the list | Parakeet | Parakeet with the list |
|---|---:|---:|---:|---:|
| German | 6.56% | 6.56% | 6.13% | 6.30% |
| French | 9.52% | 9.52% | 6.27% | 6.38% |
| Spanish | 5.87% | 5.87% | 4.70% | 4.70% |
| Italian | 7.41% | 7.41% | 5.43% | 5.39% |
| Portuguese | 11.12% | 11.12% | 7.77% | 7.73% |
| Japanese, character error rate | 5.65% | 5.65% | | |

Parakeet's changes fall within the intervals. With only 100 utterances the intervals are wide.
In German, for example, WER rose by 0.17 points with an interval of −0.04 to +0.44.

### Spoken technical terms

People say "nginx" as "engine x" and "kubectl" as "cube control". To test biasing on such
terms, espeak-ng read 21 sentences containing eight technical terms in three voices. Each
voice read each sentence twice. First espeak guessed the pronunciation from the spelling.
Then it read the words people say. The speech sounds robotic and both models get about 14%
of the words wrong, so these results are only a rough guide.

| Terms transcribed as written | Granite | Granite with the list | Parakeet | Parakeet with the list |
|---|---:|---:|---:|---:|
| espeak reading the spelling | 44% | 70% | 49% | 54% |
| espeak saying the spoken form | 44% | 60% | 38% | 51% |

Biasing corrected near misses like "Graphfana" for Grafana and "Kbectel" for Kubectl. When
the model heard a different word, biasing rarely changed it. For example, "serde" remained
"third" or "survey" and "tokio" usually remained "Tokyo". Sometimes "cube control" became
cubecl. That identifier was also on the list.

### Spoken forms

Six neural voices from Kokoro-82M and Piper read four dictation sentences for each of 85
technical terms in American and British English. The terms included kubectl, Nginx,
PostgreSQL, systemctl, and GPT-6 Luna. The sentences used spoken forms like "Run cube control
get pods and tell me which ones are failing".

Each list contained the 300 identifiers and the terms. The comparison added the spoken forms
of the terms. Half the terms were used to revise the forms. The table covers the 40 terms
with usable forms in the other half (960 utterances). A term counts as correct only if its
spelling and capitalization match exactly.

| | Granite | Granite with spoken forms | Parakeet | Parakeet with spoken forms |
|---|---:|---:|---:|---:|
| Terms written as spelled | 31.7% | 88.6% | 58.2% | 91.6% |
| WER of those utterances | 8.09% | 2.95% | 8.31% | 2.94% |
| Terms written as spelled, espeak's voices | 36.9% | 80.8% | 55.2% | 80.2% |

Rewriting alone, without favouring the forms during decoding, gave 82.0% for Granite and
86.5% for Parakeet.

Spoken forms had little effect on ordinary speech. On LibriSpeech dev and FLEURS English,
the change in WER was at most +0.01 points. The upper end of the interval was at most +0.03.
Recall of rare words stayed the same. In the one false rewrite in 6,608 utterances, the model
heard "Bee Shire" as "zee shell" and Telmo wrote zsh. On LibriSpeech test, "standard in the
art" became "stdin the art".

A streaming replay used 320 utterances from two voices in half-second steps. Granite spelled
87.5% of the terms correctly compared with 88.1% offline. Parakeet scored 91.6% both ways.
The stream held back the start of a form while later words could change. As a result, 3% of
Granite's words and 2% of Parakeet's settled later. The median delay was half a second and
the maximum was two seconds.

### Streaming

`UtteranceStream` received 50 utterances with rare words from LibriSpeech test-clean and
test-other in half-second steps. It ran a pass after each step and a final pass at the end.

| | Granite | Granite with the list | Parakeet | Parakeet with the list |
|---|---:|---:|---:|---:|
| Rare words transcribed right, streamed | 66.7% | 85.7% | 38.1% | 73.0% |
| Rare words transcribed right, offline | 66.7% | 85.7% | 39.7% | 77.8% |
| WER, streamed | 4.58% | 3.65% | 6.52% | 4.42% |
| WER, offline | 4.19% | 3.18% | 6.21% | 4.19% |

## Speed

The runs used 3 threads on the [benchmark machine](measurements.md#machine) while other jobs
were running. Times below are per minute of audio.

- Granite's CTC head and greedy decoding took 200 ms. Spotting 300 words added about 75 ms.
- Parakeet's beam search took about 860 ms compared with 280 ms for greedy decoding.

The encoders took 6.8 s for Granite and 7.5 s for Parakeet. Overall the list added about 1% to
Granite's time and 8% to Parakeet's. In the streaming test above, passes with the list took
2% longer for Granite and 5% longer for Parakeet.

Adding the spoken forms from the test above to the list increased decoding time by 11% for
Granite and 3% for Parakeet. The increase was about 0.4% of the time spent encoding.

## Gaps

- A term the model hears as an everyday word stays that way. "serde" became "survey" and
  "tokio" became "Tokyo". Adding those spoken forms would also rewrite every occurrence of
  "survey" or "Tokyo".
- Support for scripts written without spaces is left for a later release. This includes a
  shared word boundary for spotting and streaming in those scripts.

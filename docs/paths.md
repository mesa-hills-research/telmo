# Symbols and paths

Speech models transcribe spoken symbols as words ("source slash engine dot rs"). Telmo can
convert them to characters in code and leave them as words in prose. If you supply a folder,
Telmo can also match a dictated path to the name of a file or folder.

```text
So in source slash engine dot rs, add a dash dash dry dash run flag.
So in src/engine.rs, add a --dry-run flag.
```

```rust
use std::sync::Arc;
use telmo::{PathLimits, Paths, SpecialWords, Symbols};

let mut words = SpecialWords::new();
words.set_symbols(Symbols::for_language("en"));
// Scan breadth first and respect .gitignore.
let paths = Paths::scan("/home/ada/proj".as_ref(), &PathLimits::default())?;
words.set_paths(Some(Arc::new(paths)));
let text = model.transcribe_biased(&samples, &words)?.text;

// Convert symbols in text without a path list.
let symbols = Symbols::for_language("en").unwrap();
assert_eq!(symbols.write("open engine dot rs", None), "open engine.rs");
```

Both features are off by default. Path matching uses the sequences detected by the spoken
symbol rules. Setting paths enables English symbols regardless of the `set_symbols` setting.

On the command line, use `telmo transcribe --symbols` or `--paths DIR`. In a stream, pass both
settings to `set_special_words`. They take effect with the next utterance.

## Spoken symbols

| Said | Written |
|---|---|
| slash, forward slash | `/` |
| backslash, back slash | `\` |
| dot | `.` |
| underscore | `_` |
| dash, hyphen | `-` |
| colon | `:` |
| tilde | `~` |
| double or triple before any of them | the symbol twice or three times |

Telmo treats "dash-dash" and "dot-com" as if the model had written the words separately.
Within a run, it combines consecutive letters into one lowercase word ("S R C" becomes `src`)
and writes numbers from zero to nineteen as digits.

## When words read as code

A run alternates words and spoken symbols ("source slash engine dot rs"). It can begin with
symbols ("dash dash force"). Punctuation ends a run. If filler removal or a tagger is enabled,
Telmo removes hesitations within a run without breaking it up.

Some symbols start a new token instead of joining the preceding word:

- A flag can start with "dash dash" or with "dash" before a single letter. For example,
  "git push dash dash force" becomes `git push --force`.
- A path relative to the home, current, or parent folder starts with "tilde slash", "dot slash",
  or "dot dot slash".

In prose a function word next to a symbol ends the run. This applies to articles, pronouns,
prepositions, conjunctions, and auxiliaries. It preserves the words in "a dot on the map",
"and slash or", "a dash of salt", and "to underscore the point". Function words still join the
rest of a long flag (`--force-with-lease`) or a run containing two names that rarely occur in
prose (`get_or_insert`).

Telmo writes a run as code if any of the following conditions hold.

| Sign | Said | Written |
|---|---|---|
| A listed path or folder | source slash engine dot rs | src/engine.rs |
| A dot and a file extension or a domain | engine dot rs, example dot com | engine.rs, example.com |
| A flag | dash dash allow dash empty, dash v | --allow-empty, -v |
| A path from home, here, or the parent | tilde slash notes, dot slash build dot sh | ~/notes, ./build.sh |
| An absolute path with two slashes | slash var slash log | /var/log |
| A leading dot and a dotfile or an extension | dot gitignore, the dot rs files | .gitignore, the .rs files |
| Two symbols or more | source slash biasing slash spoken | source/biasing/spoken |
| A name rare in prose | lead underscore system, std colon colon fs | lead_system, std::fs |
| A URL's scheme or a port | https colon slash slash x dot org, localhost colon 8080 | https://x.org, localhost:8080 |
| A word already written as code | source slash api.py | source/api.py |
| A word beside it naming a file, a folder, or a flag | the source slash engine module | the source/engine module |

A single letter after "dash" counts as a flag even if it's "a" or "i" when the following word
indicates a flag ("the dash i command parameter").

The tests check all 96 cases in `tests/symbols/cases.tsv` in prose mode and repeat the check in
code mode for cases with an expected result there.

### In a code field

For a terminal or code editor, use `Symbols::for_language("en").map(Symbols::for_code)`.
Telmo treats every run as code without looking for the signs above. Function words don't end
a run. For example, "self dot name" becomes `self.name` and "force dash push" becomes
`force-push`. Flags and paths relative to the home folder still start a new token.

### What prose leaves as words

| Said | Written | To write it as code |
|---|---|---|
| self dot name, force dash push, input slash output | as said | a listed path, a code field, or a word such as "file" beside it |
| use underscore separated names | use_separated names | rare |
| ada at example dot com | ada at example.com | a spoken form |
| plan dash B | plan -B | rare |

Telmo keeps the model's capitalization when joining a run unless it matches a listed path.
For a match, Telmo uses the spelling in the list.

## Paths

Use `Paths::scan` to list files and folders under a directory. If you already have relative
paths from an editor's open files or from `git ls-files`, pass them to `Paths::from_list`.

| Limit | Default |
|---|---|
| Files and folders combined | 20,000 (`PathLimits::max_entries`). A breadth-first scan lists shallower paths first. Check `is_complete()` to see whether the list is complete. |
| Depth | 12 folders (`max_depth`) |
| .gitignore | Each folder's rules apply below it. Telmo supports `*`, `?`, `**`, classes, `!`, a leading `/`, and a trailing `/`. It skips the global excludes file and `.git/info/exclude`. Set `gitignore: false` to include ignored entries. |
| Hidden folders | Excluded by default (`hidden_folders`). Telmo always excludes `.git` and lists hidden files like `.gitignore`. |
| Symlinks | Listed by name but never followed |

The scan reads only directory listings and `.gitignore` files. Names stay in memory for the
lifetime of the list. Telmo doesn't watch the directory tree, so scan again when files change.

### How a path is matched

Telmo splits names at `.`, `_`, `-`, spaces, changes of case, and transitions between letters and
digits. For example, `SpecialWords.rs` splits into Special, Words, and rs. You can say each part
as written in any case, spell it out ("R S"), or say the digits as words ("v two").

A lookup table also accepts words for common abbreviations. Examples include source for src,
library for lib, config for cfg, rust for rs, markdown for md, and c plus plus for cpp. Say each
slash and dot but leave changes of case unspoken. You can omit underscores and dashes within a
name ("tdt beam dot rs" for `tdt_beam.rs`).

To match a path, the transcript must contain a spoken symbol and spell out every word and
symbol in one or more complete components at the end of a listed path. Telmo uses the listed
spelling without adding unspoken folders. "engine dot rs" becomes `engine.rs` and "source slash
engine dot rs" becomes `src/engine.rs`.

A word before a spoken slash can match a folder on its own, even if the rest of the code
names no listed file. If `src/biasing` exists, "source slash biasing slash new dot rs" becomes
`src/biasing/new.rs`. Symbols that the model wrote inside a word don't count as spoken symbols.
For example, "telmo 0.2.0" stays unchanged even if a folder named `telmo-0.2.0` exists.

Telmo prefers the match that covers the most words. It breaks ties by preferring the path
that uses the fewest words from the lookup table, then the closest match in capitalization,
then the shallowest path. If different spellings still tie, Telmo uses neither. There's no
fuzzy matching. For a near miss, the usual spoken symbol rules apply.

`Paths::words()` returns name parts in order of decreasing frequency. If the model mishears
one, use `add_code_word` to favour it. Telmo doesn't favour these words automatically.

## With the cleanup, in a stream, and with each model

Telmo replaces spoken forms first. If "cube control" is a spoken form for kubectl, "cube
control dot yaml" becomes `kubectl.yaml`. Cleanup runs after symbol conversion and protects
code just as it protects special words. This includes paths, file names, identifiers with
underscores, and flags. The [disfluency guards](disfluencies.md) still apply to symbol names
left as words in prose.

In a stream the words in a run settle together. A word stays tentative if spoken symbols or
words joined by them connect it to words that may still change. Telmo can't match a multiword
path if its first word settled before the model heard the rest.

Decoding the transcript's tokens gives the transcript text. The tokens for a converted run
use the frames of the words they replace. For each printable ASCII character missing from the
model's vocabulary, Telmo's tokenizer adds a written-only piece after the last vocabulary
entry. Examples for Parakeet include `_`, `~`, `\`, `@`, and brackets.

Speech decoding never emits or favours these pieces, but later edits can use them. As a
result, `Transcript::tokens` can contain IDs greater than or equal to the vocabulary size. Only
Telmo's tokenizer (`Model::tokenizer`) can decode them. Use `Tokenizer::is_written_only` to
identify them.

## Accuracy

The symbols pass should leave prose unchanged when it contains no code.

| Text | Words | Symbol names | Runs written as code |
|---|---:|---:|---:|
| LibriSpeech test-clean and test-other, Granite's transcripts | 104,909 | 2 | 0 |
| The same, Parakeet's transcripts | 105,001 | 2 | 0 |
| FLEURS English dev and test, references | 22,503 | 0 | 0 |
| AMI meetings of three sets, references | 225,444 | 34 | 4 |

In all four AMI runs the speakers spelled labels aloud ("T underscore V underscore", "R dash
C"). This is closer to dictating symbols than to prose. The other 30 symbol names remained
words, including "segments slash utterances", "on slash off", and "a dot in between".

```text
cargo run --release --example symbols -- --quiet TRANSCRIPTS.tsv...
```

## Speed

On the [benchmark machine](measurements.md#machine), the symbols pass took 26 ms for 52,564
words of LibriSpeech test-clean, or about half a microsecond per word.

`Paths::scan` listed 20,000 names in a tree of Rust crates in 490 ms on the first scan and
42 ms with the directories cached. The list used about 4 MB. With that list, processing three
sentences containing five paths took 5 ms. Processing 1,132 messages (39,019 words) took
34 ms. To measure this, add `--paths DIR` to the example above.

## Gaps

- Only English is supported.
- In email addresses, "at" stays a word.
- A stream can't match a multiword path if its first word has already settled.
- A joined run that matches no listed path keeps the model's capitalization.

# Fillers

By default both models transcribe every word, including hesitations and stutters. For English
dictation, enable filler removal on your special words list. This works offline and in a stream.

```rust
use telmo::{Fillers, SpecialWords};

let mut words = SpecialWords::new();
words.set_fillers(Fillers::for_language("en"));
let text = model.transcribe_biased(&samples, &words)?.text;
```

Pass your dictation language to `Fillers::for_language` as an ISO 639-1 code with or without a
region. It returns `None` for languages without rules. Only English has rules so far. Applying
them to other languages could delete real words like "um" in the German "um acht Uhr".

Use `Fillers::remove` to apply the same rules to text or `telmo transcribe --remove-fillers`
to apply them to a recording.

## What goes

| Words | Examples |
|---|---|
| A hesitation that forms a whole word in lowercase or with one capital. The word "ah" counts only in lowercase. | um, umm, uh, uhh, uhm, er, erm, ah, hm, hmm, mm, mmm |
| The first of two consecutive copies of a word that can't end a clause. Case doesn't matter. A comma or a hesitation can separate the copies. | the the, a a, and and, I, I, we we, it's it's, I'm I'm |

The second rule applies to these words:

- a, an, the, and, or, but
- I, my, our, your, their, we, they, he, she
- it's, that's, there's, what's, let's, I'm, we're, they're, you're, he's, she's
- I've, we've, they've, you've, I'll, we'll, they'll, you'll, it'll

Telmo removes punctuation along with the word. A period, question mark, or exclamation mark
moves to the preceding word instead ("We go there um. And then" becomes "We go there. And
then"). If a deleted word started a sentence with a capital, Telmo capitalizes the next word
if it's lowercase ("Um, so I think" becomes "So I think"). Other words keep their spelling.

When commas surround a hesitation, the preceding comma can mark either a pause or a phrase
boundary:

- A phrase can't end after "a", "an", "the", "my", "our", "your", "their", "its", "and",
  "or", or "but".
  Telmo removes the comma ("click the, uh, little arrow" becomes "click the little arrow").
- After any other word the comma stays. "Okay, um, so" becomes "Okay, so" and "Do we, um, is
  it necessary?" becomes "Do we, is it necessary?".

## What stays

- Telmo keeps "mm" after a number as millimetres and treats a hesitation in all capitals
  (UM, ER) as an acronym.
- "Ah" with a capital is usually an interjection ("Ah, that's why"). Both models capitalize
  it even in mid-sentence ("to you, Ah, madam"). This also preserves a hesitant "Ah" at the
  start of a sentence or elsewhere. Leaving in a hesitation is preferable to losing an
  intended word.
- Both copies stay if a quote mark, bracket, period, question mark, or exclamation mark
  separates them. This includes punctuation on a deleted hesitation ("I um. I think" becomes
  "I. I think").
- Telmo keeps every word of a complete special word or the written form of a spoken entry.
  For example, you can register "the the" as a name. The first word keeps its case.
- Backchannels and interjections like mm-hmm, uh-huh, oh, and huh stay.
- The rules preserve repeated words that can end a clause ("chew it, it breaks", "put them in,
  in a minute") and intentional repetitions ("had had", "very very", "no no").
- They also preserve repeated phrases, false starts, repairs, and words like "so", "like", and
  "you know".

### Quoted words

Telmo treats a quoted word as a mention and keeps it ("I often go “Um, so”", "'um'"). A quote
runs from the opening mark to a closing mark of the same kind or to the end of the utterance
if the quote never closes.

A closing mark by itself doesn't protect a word, so Telmo removes "uh'". A standalone ' or ’
can close a quote but can't open one. Recognizers sometimes insert these marks as noise
("So so ' okay i i might" loses an "i").

Telmo also treats ' and ’ as apostrophes before these words and endings:

- The elisions 'bout, 'cause, 'cos, 'cuz, 'em, 'kay, 'n, 'neath, 'nother, 'round, 'til, 'tis, and
  'twas
- Contraction endings written separately ('s, 'll, 're, 've, 'd, 'm, and 't), as in "we 'll"

For example, Telmo removes "um" in "'cause um". This rule applies even if the apostrophe could
open a quote, so straight marks in 're um…' don't protect the words. Other opening marks like
‘ and ‹ always start a quote.

## In a stream

Each pass removes fillers before any words settle. Tentative text therefore omits the same
hesitations. The rules use the settled text as context, so a quote that started there still
protects its words.

A word that might be part of a longer special word stays tentative until the model hears the
whole expression or something else. This protects any fillers in the expression. The last
word of an intermediate pass never settles, even if hesitations follow it. That gives the
rules time to see the next word before deciding whether to remove it.

Settled text can't change. If the first copy of a stutter has settled, Telmo removes the
second instead. A sentence-ending mark from a deleted hesitation follows the settled text
unless that text ends in a comma. A settled comma stays even if the next hesitation would
normally cause its removal.

A later pass can transcribe settled words again. Telmo discards these but keeps both copies
when the speaker repeats a word like "no, no". Each settled word matches just one word in the
later pass. Its audio must overlap the settled word's audio or start less than 240 ms after it.
A partial match on the same audio ("be" for "beep") counts too. A copy immediately after that
match is a repetition by the speaker.

The rules carry the last settled words into the next utterance but not open quotes. If a pause
splits a stutter ("to design the" then "the product"), Telmo removes the second copy unless a
sentence boundary separates the two. If the next words show that the sentence continues, Telmo
removes both the mark and the second copy ("and." then "and then" gives "and then").

## Accuracy

The offline comparison used 781 utterances (69 minutes) of headset audio from the IS1009
meetings in the AMI corpus.

| | Granite | Parakeet |
|---|---:|---:|
| Words removed | 565 | 562 |
| Hesitations removed when the model transcribed a spoken um or uh | 430 of 430 | 428 of 428 |
| Stutters removed when the model wrote a listed word twice | 57 of 57 | 57 of 57 |
| Intended words removed | 0 | 0 |

The reference counts two other deletions by Granite and one by Parakeet as intended words. In
each case the model had added a copy of a stutter ("a a a sophisticated chip" instead of
"a a sophisticated chip").

When a model mistook a word for a hesitation ("uh" for "a"), cleanup removed it. This happened
15 times with Granite and 17 with Parakeet. Each model also kept one sentence-initial "Ah,"
that AMI annotators marked as a hesitation.

In a streaming replay of 50 of those utterances in half-second steps, neither settled nor
tentative text showed any hesitations. No stutters remained. Whenever streaming and offline
transcription produced the same words, cleanup removed the same ones.

### Read speech

Before Telmo began keeping capitalized "Ah", the rules changed 24 of 5,567 LibriSpeech dev
utterances with Granite and 27 with Parakeet. For each model, 20 changes removed an "Ah" from
the book ("Ah, maiden, said he") and four removed stutters in the text ("I I don't know").

With the current rules, 6 of 2,912 LibriSpeech train-clean-100 utterances changed with Granite
and 8 of 2,904 with Parakeet. All but one change removed a hesitation or stutter from the book
("We—er—I came", "I—I did not know") or a word the model wrote twice. The exception was an
intended "ah" that Parakeet wrote in lowercase.

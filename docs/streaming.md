# Streaming

`Stream` transcribes incoming audio on a separate thread. Push chunks of any size at any sample
rate. The stream returns text as events. Settled words never change. Each pass appends newly
settled words in order and replaces the tentative text after them.

Streaming is experimental. Its API and behaviour may change in any release.

```rust
use std::sync::Arc;
use telmo::stream::{Event, Stream, StreamConfig};
use telmo::{Model, Options};

let model = Arc::new(Model::load("granite-int8.pack".as_ref(), &Options::default())?);
let config = StreamConfig { input_rate: 48000, ..StreamConfig::default() };
let stream = Stream::start(model, config, |event| match event {
    Event::Settled { text, .. } => print!("{text}"),
    Event::Tentative { text, .. } => eprintln!("[{text}]"),
    _ => {}
});
// Push each chunk of microphone audio as it arrives.
stream.push(&samples);
// After the last chunk, wait for the remaining events.
stream.finish()?;
```

## How it works

Use `Streamer` instead of `Stream` if you want to schedule passes yourself. It does the same work
without starting a thread.

### Detecting speech

Telmo resamples the audio to 16 kHz and uses voice activity to split it into utterances. The
noise floor adapts to the audio. Its initial value is the level of the quietest frame in the
first 300 ms or in the entire recording if it's shorter.

An utterance starts after 150 ms above the start threshold relative to the noise floor. Telmo
keeps the 300 ms before the onset. If the recording opens mid-word, Telmo starts at the first
sample when the first frame exceeds the start threshold and speech is detected in the first
2 s without a pause of 600 ms or more.

An utterance ends after 600 ms below the end threshold if the model hasn't heard a word in
the last 400 ms. At 30 s the detector cuts the utterance at the quietest point in the last
2 s. If speech resumes within 2 s of the end of the previous speech, Telmo also keeps the 2 s
before the next utterance. This includes the end of the previous utterance and the pause.

### Transcribing an utterance

By default, passes start at least `min_interval` (0.5 s) apart and at least 1.5 times the duration
of the previous pass apart. A slower computer updates tentative text less often rather than
falling behind.

Parakeet re-encodes the utterance so far and decodes it from the start. It keeps only the tokens
after the settled text. Starting the window mid-sentence can leave Parakeet with too little
context to produce any tokens.

Granite saves the encoder state and recomputes only the attention blocks affected by new audio.
The previous 10.24 s block stays active through the first 1.28 s of the next block.

### When words settle

A word can settle during the utterance once all three conditions hold:

- Two consecutive passes agree on the word and every word before it.
- At least 1 s of audio follows the word.
- The model has heard another word after it.

Parakeet can still change its prediction several seconds after a word ends. In particular, it
often transcribes a repeated word ("yeah, yeah") only once. Parakeet therefore needs at least
4 s of audio after each word. Nothing settles until the utterance contains 3 s of audio.

After 30 s the margin returns to 1 s because a window can start mid-utterance and Parakeet
may produce no tokens. This happens if you feed more than 30 s to an `UtteranceStream` or if
the model still hears a word where the voice activity detector ended the utterance. In the
latter case the utterance continues but the detector counts 30 s from the new start.

On 1,695 streamed AMI meeting clips with a repeated word, Parakeet wrote both copies 96.4% of
the time with the 4 s margin and 94.4% with 1 s. The median delay from the end of a word until
it settled rose from 1.3 s to 4.0 s. Tentative text appeared just as early.

The final pass settles all words when the utterance ends. If the special words list enables
[disfluency removal](disfluencies.md), all words stay tentative until that pass settles the
cleaned transcript.

If one pass hears "Done. We" and settles the period, and a later pass hears "Done, we", the next
word keeps its capital, even if it changes from "we" to "they". Special spellings keep their own
case. If "Done" settled without a mark and a later pass hears "Done. We", the new period settles
with "We". The same applies to a question mark or an exclamation mark before a capital.

### Punctuation at pauses

A pause can split a sentence. The punctuation mark that ends an utterance stays tentative until
the first words of the next utterance settle or the stream finishes.

After a pause of at most 2 s, the pass that first settles words in the next utterance decodes
both sides of the pause together once. It uses the 2 s before the utterance and up to the first
3 s of the utterance itself.

- Parakeet keeps the mark if it predicts a sentence end in the pause.
- Granite rarely predicts a sentence end when it hears both sides of a pause, even between
  sentences. Telmo keeps the mark if the probability of a sentence end reaches 0.003 on the
  frames in the pause. Dictation and the AMI windows below were used to choose this threshold.
  On those windows it gets as many pauses right as 0.0003, the best threshold for offline
  decoding of the pauses in the same meetings.

If the sentence continues, Telmo uses the capitalization from that extra pass for the first
word of the next utterance. It skips any leading hesitations and changes the case only if the
model produced the same word. For example, "Sometimes" after "because" becomes "sometimes".

After a longer pause Telmo removes the mark if the next text starts with a comma or a
lowercase connecting word like "and", "rather", "of", or "which". Otherwise it keeps the mark.
After either kind of pause Telmo capitalizes a lowercase word if it starts a new sentence.

With the [punctuation rules](disfluencies.md#capitals-and-punctuation) on, a period after an
article, a possessive, or another word that often leaves a sentence unfinished follows those
rules rather than the model's prediction or the next word's case. Only a restart comes first.
Where the rules keep such a period, a continuation the model hears across a short pause still
removes it.

Unless the speaker starts over, the words stay as the passes settled them. Only the punctuation
mark and capitalization change.

In a restart the speaker repeats the last words of an unfinished clause after the pause.
A hesitation or editing word may precede the repeat. For example, "we should ship it, I guess."
might be followed by "Well, I guess we should".

A restart continues the sentence regardless of the length of the pause or the model's
prediction. Telmo marks the pause with a comma. With a tagger it removes the copy and the
words before it instead ("we should ship it, I guess we should"). A repeated phrase after a
complete clause ("the budget." then "The budget is") or an echo ("Okay." then "Okay") keeps
the sentence boundary.

The table shows how often the stream got both punctuation and capitalization right at short
pauses.

| | Granite, before | Granite, after | Parakeet, before | Parakeet, after |
|---|---:|---:|---:|---:|
| 47 AMI windows, pauses marked by AMI punctuation (140, 128) | 50.0% | 65.0% | 68.8% | 76.6% |
| IS1009 turns joined with pauses (246, 59) | 78.9% | 80.5% | 83.1% | 84.7% |

## Latency and accuracy

The test replayed ten recordings of about two minutes each in real time at 48 kHz in 20 ms
chunks. Each recording combined consecutive LibriSpeech test-clean or test-other utterances
with pauses of 0.8 to 2 s and low background noise. There were 163 utterances in all.

The runs used 5 threads on an otherwise idle AMD EPYC 7642 with `TELMO_ISA=avx2`.
`examples/stream` builds and replays these recordings
(`stream run MODEL sessions.tsv --threads 5 --realtime`). The last column shows Parakeet with
its previous 1 s margin instead of the 4 s minimum. Both runs used the same machine at the
same time. Granite's results were unchanged.

| | Granite, int8 | Parakeet, q8_0 | Parakeet, 1 s margin |
|---|---:|---:|---:|
| First tentative word after speech starts, median | 0.73 s | 0.75 s | 0.75 s |
| First tentative word, 90th percentile | 0.74 s | 1.82 s | 1.82 s |
| Words settled after speech ends, median | 0.90 s | 1.05 s | 1.05 s |
| Words settled, 90th percentile | 1.14 s | 1.70 s | 1.63 s |
| Tentative words replaced per 100 settled | 74 | 145 | 116 |
| WER streamed | 2.59% | 2.51% | 2.91% |
| WER offline, on the same utterances | 2.15% | 2.44% | 2.44% |
| CPU | 1.6 cores | 2.0 cores | 2.0 cores |

These measurements predate the extra pass for [punctuation at pauses](#punctuation-at-pauses).
After a short pause this pass decodes up to 5 s of audio once per utterance. In a side-by-side
replay with a simulated clock, Parakeet's words settled a median of 0.22 s later with the
extra pass.

Other work kept [the shared machine](measurements.md#machine) busy during the replay, so the
figures are approximate. Under that load, two runs of the same stream differed by 0.2 s. The
difference for Granite was smaller than that. The transcripts differed by only the few words
that normally vary between runs.

The offline comparison uses a single pass over each utterance detected by the stream. In the
stream, words settle by the end of the utterance. Most of the wait is the 600 ms of quiet
that marks the end. A sentence-ending mark at the end of an utterance settles with the first
words of the next utterance or when the stream finishes.

By default passes run at least 0.5 s apart (`StreamConfig::min_interval`). A longer interval
delays the first word but reduces CPU use and the number of tentative words replaced. The
4 s margin leaves words tentative longer, so more of them change. It doesn't delay the first
tentative word or the end of the utterance because the final pass settles all words.

The table shows word error rates on FLEURS recordings of six or seven test utterances per
language. A single word changes the rate by about one percentage point. The offline results
here use the original clips.

| Language | Granite, streamed | Granite, offline | Parakeet, streamed | Parakeet, offline |
|---|---:|---:|---:|---:|
| German | 1.5% | 3.9% | 1.5% | 2.3% |
| Spanish | 5.9% | 5.3% | 5.3% | 4.6% |
| French | 14.4% | 8.1% | 13.2% | 7.5% |

The first clip in the French recording was about 35 dB quieter than the others and barely
above the added noise. The voice activity detector missed its first second.

Clicks and breaths before speech can trigger an early start in some FLEURS clips. This
increases the wait for the first word. The median was 0.76 s for Granite and 1.27 s for
Parakeet. The 90th percentiles were 2.9 s and 2.3 s respectively.

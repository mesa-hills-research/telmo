<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mesa-hills-research/telmo/main/assets/readme-header-dark.svg">
    <img src="https://raw.githubusercontent.com/mesa-hills-research/telmo/main/assets/readme-header-light.svg" alt="Telmo" width="284">
  </picture>
</h1>

Telmo is a speech recognition engine written in pure Rust. The core library runs on the CPU
and uses only the standard library. Both supported models produce transcripts with punctuation
and capitalization.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/mesa-hills-research/telmo/main/docs/images/telmo-demo.png">
  <img src="https://raw.githubusercontent.com/mesa-hills-research/telmo/main/docs/images/telmo-demo.gif" alt="A waveform of dictated speech fills in as Telmo writes what was said. Then the filler words are struck out and the cleaned sentence appears below." width="830">
</picture>

- IBM's [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
  supports English, French, German, Spanish, Portuguese, Italian, and Japanese. Telmo uses it
  by default.
- NVIDIA's [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) supports
  English and 24 other European languages. It provides a timestamp for every token. Telmo uses
  Parakeet for the 19 languages Granite doesn't support.

Telmo converts the model weights once and stores them in a file called a pack. It memory-maps
the pack to load it in milliseconds.

## Install

```text
cargo install telmo
```

The `telmo` command downloads models over HTTPS with [ureq](https://crates.io/crates/ureq) and
[rustls](https://crates.io/crates/rustls).

## Transcribe

```text
telmo transcribe speech.wav
```

On first use Telmo asks before downloading Granite Speech from Hugging Face to your cache
directory. The download is about 950 MB and the pack is 477 MB. Use `--model parakeet` to
select Parakeet instead. Telmo converts NVIDIA's 714 MB 8-bit file to a 723 MB pack.

Run `telmo models` to list installed models or `telmo help` to see all the options.

To download and pack Granite Speech yourself:

```text
curl -L --create-dirs -o granite/config.json https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/1dd23f46f6d4e6eae2531982ba2e33220086dd97/config.json
curl -L -o granite/tokenizer.json https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/1dd23f46f6d4e6eae2531982ba2e33220086dd97/tokenizer.json
curl -L -o granite/model.safetensors https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/resolve/1dd23f46f6d4e6eae2531982ba2e33220086dd97/model.safetensors
telmo pack granite granite-int8.pack
telmo transcribe --model granite-int8.pack speech.wav
```

## Record prompted speech

To collect test recordings, install the command with the `record` feature. Telmo uses
[Capta](https://crates.io/crates/capta) to record from the microphone. Capta is written in
pure Rust, so you don't need any system packages to build it. On Linux you need PulseAudio or
PipeWire with pipewire-pulse to record. The default desktops on Ubuntu, Fedora, and Debian
already run one of these.

```text
cargo install telmo --features record
telmo record prompts.md recordings
```

Pass a text or Markdown file (`prompts.md` here) with numbered prompts like `12. Say this.`.
To split the prompts into parts, start each heading with `Part` and a number (`Part 2`, for
example). Telmo displays each heading above the prompts in that part.

Press Enter to start recording a prompt and Enter again to stop. A bar shows the input level
while you record. Telmo tells you if it detects silence. Press Enter to keep the recording,
`r` to record it again, `s` to skip the prompt, or `q` to quit.

Telmo saves each recording as a 16-bit mono WAV file at 48 kHz. On macOS and Windows it uses
the device's native rate if the system can't resample the input.

The file name comes from the prompt number, as in `recordings/07.wav`. To add a prefix, put a
file name in backticks before the first prompt in a part. Telmo uses the leading letters as
the prefix (`t01.m4a` gives `t01.wav`). If you omit the prefix and repeat a prompt number from
an earlier part, Telmo prefixes the file name with `p` and the part number (`p2-01.wav`).

Run the command again to resume with the prompts that have no recording. To record a prompt
again, delete its file. Use `telmo record --device list` to see the available inputs and
`--device 2` or `--device usb` to select one.

## Use it as a library

Disable the default `download` feature to build the library without dependencies. Only the
command needs it.

```toml
[dependencies]
telmo = { version = "0.5", default-features = false }
```

```rust
use telmo::{Model, Options};

let model = Model::load("granite-int8.pack".as_ref(), &Options::default())?;
let audio = telmo::wav::read("speech.wav".as_ref())?;
let samples = telmo::resample::resample(&audio.samples, audio.sample_rate, 16000);
println!("{}", model.transcribe(&samples)?.text);
```

`Model::load` also accepts a model directory or NVIDIA's GGUF file and converts the weights in
memory. Use `ModelType::for_language` to select a model by language. To transcribe audio as it
arrives, use [`telmo::stream`](docs/streaming.md). It distinguishes settled text from tentative
text that may still change.

To improve recognition of rare names and technical terms, pass a `SpecialWords` list to
`model.transcribe_biased(&samples, &words)`. This has little effect on ordinary words. You can
also specify a spoken form for a word. For example, Telmo can write Nginx wherever it hears
"engine x". See [biasing](docs/biasing.md) for accuracy and limits.

For English dictation you can also use the list to clean up the transcript:

- To remove [hesitations and stutters](docs/fillers.md) like "um", "uh", "the the", and "I, I",
  call `words.set_fillers(Fillers::for_language("en"))`. This works offline and in a stream.
  The command-line option is `telmo transcribe --remove-fillers`.
- To remove false starts, repairs, and repeated phrases as well, call
  `words.set_disfluencies(Some(tagger))`. The [disfluency tagger](docs/disfluencies.md) runs
  once per utterance. Use `Tagger::hand_written()` to apply hand-written rules without a model.
  `telmo transcribe --remove-disfluencies` downloads the tagger and runs it with the filler
  rules and guards. The guards preserve spoken flags, units, and other words you need when
  dictating code.

Use `words.set_symbols(Symbols::for_language("en"))` to turn "slash" and "dot" into characters
in code while keeping phrases like "a dot on the map" intact. Pass a project directory to
`Paths::scan` to match dictated paths to files. For example, "source slash engine dot rs"
becomes `src/engine.rs`. The corresponding options for `telmo transcribe` are
[`--symbols` and `--paths DIR`](docs/paths.md).

## Accuracy and speed

| Model | Weights | Pack | LibriSpeech clean | LibriSpeech other |
|---|---|---:|---:|---:|
| Granite Speech 5.0 TurboCTC | int8 (default) | 477 MB | 1.33% | 2.57% |
| Granite Speech 5.0 TurboCTC | bf16 | 946 MB | 1.32% | 2.56% |
| Parakeet TDT 0.6B v3 | NVIDIA's q8_0 | 723 MB | 1.92% | 3.59% |
| Parakeet TDT 0.6B v3 | f32 | 2,509 MB | 1.93% | 3.60% |

The table shows word error rates on the full test sets. Parakeet's results are within
0.01 percentage points of its model card. Granite's error rates are about 0.3 percentage points
higher than the rates IBM reports on its model card for a GPU run. Telmo's Granite transcripts
matched the reference implementation (Hugging Face transformers) on every utterance compared.

Parakeet may be a better choice for French and Portuguese. On short FLEURS samples its word
error rate was lower than Granite's in French (6.3% vs. 9.3%) and Portuguese (7.7% vs. 11.1%).

On 6 cores of an Intel Core i9-13980HX, Parakeet transcribed 60 s of audio in one pass at about
20 times real time. Granite was about 1.5 times as fast as Parakeet. See the
[measurements](docs/measurements.md) for the method, hardware, and other results.

## Status

- Both models are ready for offline transcription. Their output matches the reference
  implementations.
- Streaming is experimental. The API may change and accuracy is slightly lower than for
  offline transcription of the same audio.
- Telmo selects the fastest kernels the CPU supports (AVX-512, AVX2, or NEON) and falls back to
  plain Rust. Use `--isa`, `Options::isa`, or the `TELMO_ISA` environment variable to override
  that choice.
- Output is bit-identical at every thread count because threads split matrix products by
  output column.

## Tests

Run `cargo test` for the standard tests. To compare each layer with the reference implementation,
clone the repository for the speech models' golden tensors and supply the model files. The
disfluency test needs the tagger export with its own golden tensors.

```text
PARAKEET_TDT_DIR=parakeet-tdt-0.6b-v3 cargo test --release --test goldens -- --include-ignored
GRANITE_SPEECH_DIR=granite-speech-5.0-470m-turboctc cargo test --release --test granite_goldens -- --include-ignored
DISFLUENCY_TAGGER_DIR=disfluency-tagger cargo test --release --test disfluency_goldens -- --include-ignored
```

## License

You can use Telmo under the MIT License or the Apache License 2.0. The models are separate.
IBM licenses Granite Speech under the Apache License 2.0. NVIDIA licenses Parakeet under
CC BY 4.0. If you share Parakeet or a pack made from it, credit NVIDIA. The test clips come
from LibriSpeech and FLEURS (both CC BY 4.0). See [NOTICE](NOTICE) for details.

# Measurements

Both models used greedy decoding. The runs used these revisions:

- Parakeet TDT 0.6B v3 (`nvidia/parakeet-tdt-0.6b-v3` at `541d1f9`)
- The multilingual release of Granite Speech 5.0 470M TurboCTC
  (`ibm-granite/granite-speech-5.0-470m-turboctc` at `1dd23f4`)

See [streaming latency and accuracy](streaming.md#latency-and-accuracy) for streaming results.

## Machine

The VMware guest ran Ubuntu 26.04 and Rust 1.97.1 with 22 GiB of memory and 6 vCPUs on an
Intel Core i9-13980HX (one thread per core). It had 12 MiB of L2 cache and 36 MiB of L3 cache.
AVX2, FMA, and F16C were available but AVX-512 wasn't.

The VM shared its host with other work. The Parakeet f32 speed measurements ran when the host
was quiet. For the comparisons across precisions and models, other jobs kept the load average
at 7 to 9 on the 6 cores. Those runs took up to 1.7 times as long as on a quiet machine, so
compare them only with each other.

## Word error rate

| Model | Weights | test-clean | test-other | Model card |
|---|---|---:|---:|---:|
| Parakeet TDT 0.6B v3 | f32 | 1.93% | 3.60% | 1.93%, 3.59% |
| Parakeet TDT 0.6B v3 | int8 | 1.94% | 3.60% | |
| Parakeet TDT 0.6B v3 | NVIDIA's q8_0 GGUF | 1.92% | 3.59% | |
| Granite Speech 5.0 TurboCTC | bf16 | 1.32% | 2.56% | 1.03%, 2.26% |
| Granite Speech 5.0 TurboCTC | int8 | 1.33% | 2.57% | |
| Granite Speech 5.0 TurboCTC | q8_0 | 1.34% | 2.55% | |

LibriSpeech test-clean contains 2,620 utterances (53,027 words) and test-other contains 2,939
utterances (52,882 words). Word error rate (WER) is the total number of word errors across
all utterances divided by the total number of reference words.

The scorer normalizes both texts as the Open ASR leaderboard did in 2025 when Parakeet's
model card appeared (`examples/wer/normalize.rs`). Use `--normalizer 2026` for the leaderboard's
current normalizer. It lowers WER by at most 0.04 percentage points. Granite's rates fall to
1.28% and 2.55%.

```text
cargo run --release --example wer -- MODEL test-clean.tsv test-other.tsv --precision int8 --out hyp
```

For each lower precision, `--compare` reports the change in WER and its 95% interval using a
paired bootstrap over utterances (10,000 resamples). The baseline is f32 for Parakeet and
bf16 for Granite.

| Model | Weights | Set | Change | 95% interval | Transcripts matching the baseline |
|---|---|---|---:|---:|---:|
| Parakeet | int8 | test-clean | +0.02 | −0.02 to +0.05 | 92.1% (97.3% after normalization) |
| Parakeet | int8 | test-other | −0.00 | −0.04 to +0.04 | 90.4% (96.1%) |
| Parakeet | q8_0 GGUF | test-clean | −0.00 | −0.03 to +0.02 | 96.5% (98.5%) |
| Parakeet | q8_0 GGUF | test-other | −0.01 | −0.04 to +0.02 | 95.0% (97.7%) |
| Granite | int8 | test-clean | +0.02 | −0.00 to +0.03 | 96.7% (99.4%) |
| Granite | int8 | test-other | +0.01 | −0.01 to +0.03 | 94.6% (97.7%) |
| Granite | q8_0 | test-clean | +0.02 | +0.00 to +0.03 | 97.6% (99.5%) |
| Granite | q8_0 | test-other | −0.01 | −0.03 to +0.02 | 96.3% (98.5%) |

Granite's checkpoint uses bf16, so converting it to f32 gives bit-identical results.

### Choosing a precision

8-bit weights use about a quarter of the memory of f32 with no measurable loss in Parakeet's
accuracy. Parakeet's q8_0 weights use one scale per block of 32 inputs. They match f32 more
often than int8 weights with one scale per output channel. NVIDIA's 714 MB Parakeet GGUF file
converts directly to a q8_0 pack, so you can download it instead of the 2.5 GB f32 checkpoint.

With 8-bit weights Granite's WER rises by about 0.02 percentage points on test-clean with no
measurable increase on test-other. For test-clean, the bootstrap interval for int8 includes
zero. The interval for q8_0 falls just above zero (+0.002 to +0.034). There's no measurable
difference between the two 8-bit formats.

`ModelType::recommended_precision` returns q8_0 for Parakeet (723 MB) and int8 for Granite
(477 MB compared with 534 MB for q8_0). The pack example uses these settings by default.

### Choosing a model

Granite with int8 weights is Telmo's default (`ModelType::DEFAULT`). It has the smallest pack
and a lower WER than Parakeet on both LibriSpeech sets. The difference from Granite in bf16
is within the bootstrap interval. For the 19 European languages Granite doesn't support,
`ModelType::for_language` falls back to Parakeet. Its recommended precision is q8_0.

On the FLEURS samples below, Parakeet made fewer errors in every language both models support.
The largest differences were in French (6.31% vs. 9.30%) and Portuguese (7.65% vs. 11.08%).
For those languages Parakeet may be worth the larger pack.

### Agreement with the reference implementations

NVIDIA NeMo 3.0.0 and transformers 5.22.0 ran in f32 on the same machine. Each transcribed
a fixed random sample of 500 utterances from each test set.

| Model | Subset | Reference | Telmo | Identical transcripts |
|---|---|---:|---:|---:|
| Parakeet (NeMo) | test-clean, 500 | 1.89% | 1.89% | 500 |
| Parakeet (NeMo) | test-other, 500 | 3.45% | 3.45% | 499 |
| Granite (transformers) | test-clean, 500 | 1.33% | 1.33% | 500 |
| Granite (transformers) | test-other, 500 | 2.65% | 2.65% | 500 |

The only difference for Parakeet was a space. Telmo wrote "authority - that is" and NeMo
wrote "authority- that is". The transcripts were identical after normalization.

Granite's model card reports 1.03% and 2.26% for IBM's GPU run in bf16. Telmo matched
transformers on every utterance in the comparison. The 2026 normalizer only reduced WER on
the full sets to 1.28% and 2.55%. Neither the implementation nor the choice of normalizer
explains the gap.

On the full sets, Granite's WER was lower than Parakeet's by 0.61 percentage points on
test-clean (95% interval 0.49 to 0.72) and 1.04 points on test-other (0.88 to 1.20).

### FLEURS

The test used the first 100 utterances in each FLEURS test set. Scoring started from the raw
transcriptions with digits and punctuation. English used the leaderboard's English normalizer
and the other languages used Whisper's multilingual normalizer. The table shows character
error rate for Japanese and word error rate for the other languages.

| Language | Parakeet, f32 | Granite, f32 |
|---|---:|---:|
| English | 7.41% | 7.65% |
| German | 6.17% | 6.60% |
| French | 6.31% | 9.30% |
| Spanish | 4.66% | 5.95% |
| Italian | 5.47% | 7.45% |
| Portuguese | 7.65% | 11.08% |
| Japanese | | 5.61% |

Both models write numbers and some compounds differently from the FLEURS references. This
raises the error rates in both columns. Parakeet did better in every language tested on both
models. IBM's chart uses other test sets and puts Granite ahead in German, Spanish, French, and
Italian. Granite's transcripts matched transformers on all 700 utterances.

## Agreement layer by layer

`tests/goldens.rs` and `tests/granite_goldens.rs` compare each stage with tensors computed by
NeMo and transformers on the CPU in f32. The tables show absolute error for features and
relative L2 error (‖Telmo − reference‖ / ‖reference‖) elsewhere.

| Parakeet clip | Features, max | Features, mean | Subsampling | Layer 0 | Layer 12 | Layer 23 | Joint logits | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean-3575-170457-0009 | 4.5e-5 | 3.3e-7 | 1.1e-6 | 1.1e-6 | 1.4e-6 | 2.3e-5 | 8.3e-7 | identical |
| clean-1995-1826-0007 | 4.6e-5 | 3.3e-7 | 1.2e-6 | 1.3e-6 | 1.2e-6 | 1.6e-6 | 6.6e-7 | identical |
| clean-260-123286-0018 | 5.7e-5 | 2.8e-7 | 1.1e-6 | 1.2e-6 | 1.3e-6 | 3.2e-6 | 5.5e-7 | identical |
| other-367-130732-0011 | 1.6e-4 | 8.4e-7 | 3.5e-6 | 3.1e-6 | 1.4e-6 | 2.4e-6 | 5.4e-7 | identical |
| other-4350-9170-0030 | 4.4e-5 | 4.3e-7 | 1.2e-6 | 1.2e-6 | 1.6e-6 | 2.1e-6 | 6.7e-7 | identical |
| clean-joined-40s | 6.2e-5 | 2.8e-7 | 1.0e-6 | 9.8e-7 | | 7.6e-6 | 7.0e-7 | identical |

| Granite clip | Features, max | Block 0 | Block 1 | Block 7 | Self-conditioning | Block 15 | Max logit | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean-1995-1826-0007 | 1.1e-5 | 1.1e-6 | 9.0e-7 | 1.1e-6 | 9.1e-7 | 1.4e-6 | 5.1e-7 | identical |
| clean-260-123286-0018 | 8.3e-6 | 1.0e-6 | 8.6e-7 | 1.3e-6 | 8.6e-7 | 4.6e-6 | 4.0e-6 | identical |
| other-367-130732-0011 | 3.2e-6 | 8.6e-7 | 7.8e-7 | 1.2e-6 | 8.8e-7 | 1.4e-6 | 4.4e-7 | identical |
| other-4350-9170-0030 | 6.6e-6 | 1.1e-6 | 9.4e-7 | 1.2e-6 | 9.9e-7 | 1.7e-6 | 5.3e-7 | identical |
| clean-joined-40s | | | 1.1e-6 | | | 3.0e-6 | 2.1e-6 | identical |
| fleurs-ja_jp-11258446014622421491 | 2.7e-6 | | | | | 1.9e-6 | 5.9e-7 | identical |

The token comparison includes the frame and duration of each token for Parakeet and the CTC
argmax of each frame for Granite. The largest feature differences occur in the lowest mel
filters. They sum just one or two FFT bins, so rounding in the reference implementations'
f32 STFT has the largest effect there.

The scalar and AVX2 kernels produce the same tokens on every clip. Encoder output is
bit-identical with 1, 2, 3, and 6 threads.

For lower-precision weights, the same tests compare every saved layer by cosine similarity.

| Weights | Parakeet, worst layer | Parakeet, clips with identical tokens | Granite, worst layer | Granite, clips with identical tokens |
|---|---:|---:|---:|---:|
| f16 | 0.99988 | 6 of 6 | 1.00000 | 6 of 6 |
| bf16 | 0.99976 | 6 of 6 | exact | 6 of 6 |
| int8 | 0.99629 | 6 of 6 | 0.99829 | 5 of 6 |
| q8_0 | 0.99928 | 6 of 6 | 0.99870 | 5 of 6 |
| NVIDIA's q8_0 GGUF | 0.99841 | 6 of 6 | | |

Parakeet's lowest similarity is always in the last layer. A few output channels there have
much larger values than the rest. For Granite, int8 added two commas to the Japanese clip
and q8_0 split one name in another clip.

## Speed

The first table shows Parakeet with f32 weights on a quiet machine.

| Audio | 1 thread, ms | Times real time | 6 threads, ms | Times real time |
|---:|---:|---:|---:|---:|
| 2 s | 495 | 4.0 | 121 | 16.5 |
| 5 s | 1,009 | 5.0 | 245 | 20.4 |
| 10 s | 1,867 | 5.4 | 447 | 22.4 |
| 20 s | 3,657 | 5.5 | 883 | 22.7 |
| 30 s | 5,691 | 5.3 | 1,382 | 21.7 |
| 60 s | 12,646 | 4.7 | 3,024 | 19.8 |

`cargo bench --bench rtf -- MODEL test-clean.tsv` joins consecutive test-clean utterances to
make clips of each length and reports the best of several passes. The fixed cost per call
matters most on short clips. On long clips attention covers every pair of frames. Clips of
10 to 30 s take the least time per second of audio.

The next table compares models and precisions while other jobs kept the load average at 7
to 9. It shows the best of 3 runs as a multiple of real time.

| Model | Weights | 5 s, 1 thread | 60 s, 1 thread | 5 s, 6 threads | 60 s, 6 threads |
|---|---|---:|---:|---:|---:|
| Parakeet | f32 | 3.9 | 3.8 | 10.2 | 11.6 |
| Parakeet | int8 | 5.0 | 3.9 | 13.1 | 11.2 |
| Parakeet | q8_0 GGUF | 4.3 | 4.0 | 13.1 | 13.2 |
| Granite | bf16 | 4.3 | 5.0 | 17.8 | 17.1 |
| Granite | int8 | 5.1 | 4.1 | 19.1 | 21.8 |

Lower precision has little effect on encoder time for a whole utterance. Matrix multiplication
widens each block of weights once and reuses it for every frame. Arithmetic still limits
throughput. For a given model, most of the variation comes from system load. Smaller weights
help when the computation uses them for only a few rows at a time, as in Parakeet's decoder.

Granite limits attention to individual blocks and has no transducer decoder. That's why it
processes 60 s of audio about 1.5 times as fast as Parakeet on 6 threads.

The table breaks down a 60 s pass with Parakeet in f32 on a quiet machine.

| Step | 1 thread, ms | 6 threads, ms |
|---|---:|---:|
| Features | 33 | 44 |
| Subsampling | 329 | 108 |
| Feed-forward in (2 per layer, with SiLU) | 3,204 | 700 |
| Feed-forward out (2 per layer) | 3,207 | 765 |
| q, k, and v projections | 1,189 | 269 |
| Position projections | 825 | 203 |
| Attention scores, softmax, and values | 1,447 | 319 |
| Attention output projection | 396 | 98 |
| Convolution module, first pointwise | 801 | 184 |
| Convolution module, second pointwise | 403 | 93 |
| LayerNorm, GLU, and depthwise convolution | 96 | 44 |
| Prediction network (LSTM) | 405 | 109 |
| Joint | 282 | 61 |
| Other | 23 | 21 |

Granite spends about half of each pass in its feed-forward layers and 14% in the first
pointwise layer of the convolution module. The q, k, and v projections take 11%,
self-conditioning takes 5%, and the CTC head and attention each take 3%.

### Parakeet's decoder

The prediction network runs two LSTM layers and a projection for each emitted token. The joint
network reads its weights at each step. Both use single-row matrix products that read each
weight once, so weight precision determines the cost.

| Weights | MB read per token (LSTM, projection, joint) | LSTM step, 1 thread, us | Joint step, 1 thread, us | Decoder in a 60 s pass, 1 thread, ms |
|---|---:|---:|---:|---:|
| f32 | 48.9 | 1,821 | 1,111 | 934 |
| f16 or bf16 | 24.4 | | | |
| int8 | 12.3 | 665 | 465 | 368 |
| q8_0 | 13.8 | 690 | 488 | 384 |

The timings come from the 60 s passes in the table above. With 8-bit weights, one thread can't
saturate memory bandwidth. Widening the weights costs more than reading them, so the speedup
is 2.6 times rather than 4. Use `cargo bench --bench weights` to time the same matrix shapes
in isolation.

### Matrix product

`cargo bench --bench matmul` measures matrix multiplication in GFLOPS for the shapes the
encoder uses. These runs used f32 weights on a quiet machine.

| m | k | n | 1 thread | 6 threads |
|---:|---:|---:|---:|---:|
| 8 | 1024 | 4096 | 72 | 227 |
| 32 | 1024 | 4096 | 84 | 328 |
| 128 | 1024 | 4096 | 90 | 391 |
| 512 | 1024 | 4096 | 94 | 446 |
| 8 | 4096 | 1024 | 66 | 286 |
| 32 | 4096 | 1024 | 84 | 332 |
| 128 | 4096 | 1024 | 99 | 470 |
| 512 | 4096 | 1024 | 92 | 407 |
| 8 | 1024 | 1024 | 77 | 241 |
| 32 | 1024 | 1024 | 89 | 244 |
| 128 | 1024 | 1024 | 96 | 279 |
| 512 | 1024 | 1024 | 93 | 416 |

`m` is the number of encoder frames (12.5 per second). The kernel keeps a 6 x 16 tile of sums
in registers (8 x 16 with AVX-512) and processes weights in blocks of 256 inputs. If all rows
fit in one tile, the kernel widens f16, bf16, and 8-bit weights in registers. Otherwise it
widens them into a buffer that stays in L1 for reuse across all rows.

## Instruction sets

Telmo prefers AVX-512 over AVX2 when both are available. It uses NEON on aarch64 and falls
back to plain Rust (scalar) kernels elsewhere. To override the default, use `TELMO_ISA`,
`--isa`, or `Options::isa`.

The comparison used two rented machines running Ubuntu 26.04 and Rust 1.97.1:

- Vultr vhp-8c-16gb-intel with 4 Intel Xeon cores (Cascade Lake, 8 vCPUs), AVX-512F, and 16 GB
  of memory
- AWS c8g with 8 Graviton4 cores (Neoverse V2) and 15 GB of memory

Across both machines and the original VM, every instruction set produced identical transcripts
for the golden clips and the first 300 utterances of the test-clean subset above. WER on those
300 utterances was 1.26% for Granite in int8 and 1.60% for Parakeet in q8_0. The golden tests passed
for every instruction set with layer errors comparable to those in the tables above.

The table shows the best of 3 runs as a multiple of real time using the packs downloaded by
`telmo`.

| Machine | Model | Kernels | 5 s, 1 thread | 60 s, 1 thread | 5 s, 8 threads | 60 s, 8 threads |
|---|---|---|---:|---:|---:|---:|
| Xeon | Granite | AVX2 | 4.2 | 3.7 | 30.1 | 26.9 |
| Xeon | Granite | AVX-512 | 4.8 | 3.9 | 31.6 | 28.1 |
| Xeon | Parakeet | AVX2 | 3.6 | 3.0 | 23.6 | 21.7 |
| Xeon | Parakeet | AVX-512 | 3.9 | 3.1 | 24.2 | 20.9 |
| Graviton4 | Granite | scalar | 0.46 | 0.46 | 3.3 | 3.3 |
| Graviton4 | Granite | NEON | 3.4 | 3.6 | 20.7 | 20.6 |
| Graviton4 | Parakeet | scalar | 0.39 | 0.38 | 2.8 | 2.6 |
| Graviton4 | Parakeet | NEON | 2.9 | 2.8 | 17.0 | 16.6 |

AVX-512 was 4 to 15% faster than AVX2 for Granite. For Parakeet the speedup was 1 to 8% on
one to four threads. With all 8 vCPUs (two per core), times varied by about 10% between runs.
Parakeet's 20 and 60 s passes were 4 to 6% slower in this run and 12 to 16% faster in another.
NEON ran both models 6 to 8 times as fast as the scalar kernels.

The next tables show matrix multiplication throughput in GFLOPS on the Xeon and Graviton4
(`cargo bench --bench matmul`).

| m | k | n | AVX2, 1 thread | AVX-512, 1 thread | AVX2, 8 threads | AVX-512, 8 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1024 | 4096 | 46 | 62 | 313 | 424 |
| 128 | 1024 | 4096 | 65 | 73 | 451 | 585 |
| 512 | 1024 | 4096 | 61 | 63 | 445 | 507 |
| 8 | 4096 | 1024 | 50 | 61 | 344 | 462 |
| 128 | 4096 | 1024 | 65 | 65 | 488 | 545 |
| 512 | 4096 | 1024 | 61 | 62 | 461 | 499 |

| m | k | n | Scalar, 1 thread | NEON, 1 thread | Scalar, 8 threads | NEON, 8 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1024 | 4096 | 6.2 | 51 | 47 | 283 |
| 128 | 1024 | 4096 | 6.7 | 53 | 48 | 332 |
| 512 | 1024 | 4096 | 6.7 | 53 | 48 | 327 |
| 8 | 4096 | 1024 | 6.2 | 47 | 47 | 262 |
| 128 | 4096 | 1024 | 6.7 | 50 | 48 | 299 |
| 512 | 4096 | 1024 | 6.7 | 53 | 47 | 295 |

The 32 AVX-512 registers could hold a tile of 12 rows. On the Xeon that made products with
512 rows up to 15% slower than AVX2, so Telmo uses 8 rows.

## Memory and loading

Telmo memory-maps a pack, so the weights count as shared file memory. Once the file is in
the page cache, loading takes milliseconds. Converting a downloaded checkpoint in memory takes
seconds.

| Model | Weights | Pack | Private memory, 5 s pass | Mapped weights | Load from pack | Convert from the download |
|---|---|---:|---:|---:|---:|---:|
| Parakeet | f32 | 2,509 MB | 7 MB | 2,493 MB | 11 ms | 4.1 s |
| Parakeet | f16 | 1,267 MB | 7 MB | 1,251 MB | 10 ms | 3.7 s |
| Parakeet | int8 | 647 MB | 8 MB | 638 MB | 13 ms | 6.3 s |
| Parakeet | q8_0 from the GGUF | 723 MB | 8 MB | 707 MB | 12 ms | 1.7 s |
| Granite | bf16 | 946 MB | 12 MB | 949 MB | 15 to 37 ms | 2.5 s |
| Granite | int8 | 477 MB | 12 MB | 480 MB | 15 to 31 ms | 3.0 s |

A 60 s pass adds about 25 MB of private memory. Converting a model in memory keeps all the
weights in private memory instead (2,662 MB for Parakeet in f32).

After eviction from the page cache, the first pass had to read the weights from disk. It
took 1.1 to 2.1 s for 5 s of audio instead of about 0.6 s.

```text
cargo run --release --example pack -- MODEL model.pack --precision q8_0
```

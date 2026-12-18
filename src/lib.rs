//! Speech recognition on the CPU in pure Rust with no dependencies.
//!
//! Telmo defaults to IBM's Granite Speech 5.0 470M TurboCTC. It supports English, French,
//! German, Spanish, Portuguese, Italian, and Japanese. NVIDIA's Parakeet TDT 0.6B v3 supports
//! 25 European languages.
//!
//! The crate doesn't include model weights. Download a model and convert it once with
//! [`pack`] or the `telmo pack` command. Load the pack with [`Model::load`].
//!
//! ```no_run
//! use telmo::{Model, Options};
//!
//! let model = Model::load("granite-int8.pack".as_ref(), &Options::default())?;
//! let audio = telmo::wav::read("speech.wav".as_ref())?;
//! let samples = telmo::resample::resample(&audio.samples, audio.sample_rate, 16000);
//! println!("{}", model.transcribe(&samples)?.text);
//! # Ok::<(), telmo::Error>(())
//! ```
//!
//! The `telmo` command uses the default `download` feature to fetch models over HTTPS.
//! Disable it to build the library without dependencies.
//!
//! ```toml
//! [dependencies]
//! telmo = { version = "0.5", default-features = false }
//! ```
//!
//! Use [`Model::transcribe_biased`] to favour names and technical terms in a [`SpecialWords`]
//! list. It also replaces spoken forms like "engine x" with the corresponding written words.
//!
//! Offline transcription is ready to use. Streaming ([`stream`]) is experimental. Telmo
//! selects AVX-512, AVX2, or NEON kernels if the CPU supports them and falls back to plain
//! Rust. Use [`Options::isa`] or the `TELMO_ISA` environment variable to override this
//! choice.

pub mod biasing;
pub mod disfluency;
pub mod error;
pub mod features;
pub mod fft;
pub mod fillers;
pub mod gguf;
pub mod granite;
pub mod granite_features;
pub mod granite_stream;
pub mod json;
pub mod kernels;
pub mod model;
pub mod pack;
pub mod parakeet;
pub mod paths;
pub mod quant;
pub mod region;
mod remote_file;
pub mod resample;
pub mod safetensors;
pub mod source;
pub mod stream;
pub mod symbols;
pub mod threads;
pub mod tokenizer;
pub mod vad;
pub mod wav;

pub use biasing::{Boost, Rejection, SpecialWords};
pub use error::{Error, Result};
pub use fillers::Fillers;
pub use granite::Granite;
pub use granite_stream::GraniteStream;
pub use model::Model;
pub use parakeet::{Options, Parakeet, Transcript};
pub use paths::{PathLimits, Paths};
pub use quant::Precision;
pub use remote_file::RemoteFile;
pub use symbols::Symbols;

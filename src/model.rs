//! Selects a model by the name in its pack or by its `config.json`.

use std::path::Path;

use crate::biasing::{Compiled, Rejection, SpecialWords};
use crate::error::{Error, Result};
use crate::granite::{self, Granite};
use crate::json;
use crate::kernels::Isa;
use crate::pack::{Pack, Sink};
use crate::parakeet::{self, Options, Parakeet, Transcript};
use crate::quant::Precision;
use crate::tokenizer::Tokenizer;

/// The models Telmo runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    /// NVIDIA's Parakeet TDT, `model_type` `parakeet_tdt`.
    Parakeet,
    /// IBM's Granite Speech CTC, `model_type` `granite_speech5_ctc`.
    Granite,
}

impl ModelType {
    /// Detects the model at `path` from a pack, a checkpoint directory, or a GGUF file. Only
    /// Parakeet supports GGUF.
    pub fn detect(path: &Path) -> Result<ModelType> {
        if path.is_dir() {
            let config = path.join("config.json");
            let bytes = std::fs::read(&config).map_err(|e| Error::io(&config, e))?;
            let root = json::parse(&bytes)?;
            return match root.get("model_type").and_then(|t| t.as_str()) {
                Some("parakeet_tdt") => Ok(ModelType::Parakeet),
                Some("granite_speech5_ctc") => Ok(ModelType::Granite),
                other => Err(Error::Model(format!(
                    "config.json names a model type Telmo doesn't run ({}).",
                    other.unwrap_or("none")
                ))),
            };
        }
        if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            return Ok(ModelType::Parakeet);
        }
        ModelType::of_pack(&Pack::open(path)?)
    }

    fn of_pack(pack: &Pack) -> Result<ModelType> {
        match pack.model() {
            parakeet::PACK_MODEL => Ok(ModelType::Parakeet),
            granite::PACK_MODEL => Ok(ModelType::Granite),
            other => Err(Error::Model(format!(
                "The pack holds a model Telmo doesn't run ({other})."
            ))),
        }
    }

    /// Returns the model name stored in packs.
    pub fn pack_model(self) -> &'static str {
        match self {
            ModelType::Parakeet => parakeet::PACK_MODEL,
            ModelType::Granite => granite::PACK_MODEL,
        }
    }

    /// Granite Speech is the default for languages it supports. Its int8 pack (477 MB) is
    /// more accurate on LibriSpeech than Parakeet in f32.
    pub const DEFAULT: ModelType = ModelType::Granite;

    /// Returns the ISO 639-1 codes for the languages this model transcribes.
    pub fn languages(self) -> &'static [&'static str] {
        match self {
            ModelType::Granite => &["en", "fr", "de", "es", "pt", "it", "ja"],
            ModelType::Parakeet => &[
                "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv",
                "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
            ],
        }
    }

    /// Selects a model by ISO 639-1 code with or without a region (`fr`, `pt-BR`, `de_de`).
    /// Returns the default model if it supports the language, Parakeet for the other European
    /// languages it supports, and `None` otherwise.
    pub fn for_language(code: &str) -> Option<ModelType> {
        let language = code
            .split(['-', '_'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        [ModelType::DEFAULT, ModelType::Parakeet]
            .into_iter()
            .find(|m| m.languages().contains(&language.as_str()))
    }

    /// Returns q8_0 for Parakeet and int8 for Granite. These 8-bit packs use about a quarter
    /// of the memory of f32. On LibriSpeech the change in word error rate from full precision
    /// falls within the 95% interval from a paired bootstrap.
    pub fn recommended_precision(self) -> Precision {
        match self {
            ModelType::Parakeet => Precision::Q8_0,
            ModelType::Granite => Precision::Int8,
        }
    }

    /// Converts the checkpoint at `path` into pack entries in `precision`.
    pub fn convert_path(
        self,
        path: &Path,
        precision: Precision,
        sink: &mut dyn Sink,
    ) -> Result<()> {
        match self {
            ModelType::Parakeet => parakeet::convert_path(path, precision, sink),
            ModelType::Granite => granite::convert_path(path, precision, sink),
        }
    }
}

/// A loaded model of either kind.
pub enum Model {
    Parakeet(Box<Parakeet>),
    Granite(Box<Granite>),
}

impl Model {
    /// Loads a model from a pack or any path accepted by [`Parakeet::load`] or
    /// [`Granite::load`].
    pub fn load(path: &Path, options: &Options) -> Result<Model> {
        let is_pack = path.is_file() && path.extension().and_then(|e| e.to_str()) != Some("gguf");
        if is_pack {
            return Model::from_pack(&Pack::open(path)?, options);
        }
        Ok(match ModelType::detect(path)? {
            ModelType::Parakeet => Model::Parakeet(Box::new(Parakeet::load(path, options)?)),
            ModelType::Granite => Model::Granite(Box::new(Granite::load(path, options)?)),
        })
    }

    /// Builds the model from a pack.
    pub fn from_pack(pack: &Pack, options: &Options) -> Result<Model> {
        Ok(match ModelType::of_pack(pack)? {
            ModelType::Parakeet => Model::Parakeet(Box::new(Parakeet::from_pack(pack, options)?)),
            ModelType::Granite => Model::Granite(Box::new(Granite::from_pack(pack, options)?)),
        })
    }

    /// Returns the model name for use in messages.
    pub fn name(&self) -> &'static str {
        match self {
            Model::Parakeet(_) => "Parakeet TDT",
            Model::Granite(_) => "Granite Speech",
        }
    }

    /// Transcribes 16 kHz mono samples.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript> {
        match self {
            Model::Parakeet(m) => m.transcribe(samples),
            Model::Granite(m) => m.transcribe(samples),
        }
    }

    /// Transcribes 16 kHz mono samples. Favours special words, replaces spoken forms with
    /// their written equivalents, and removes the fillers selected in the list. Passing
    /// [`SpecialWords::new`] gives the same result as [`Model::transcribe`].
    pub fn transcribe_biased(&self, samples: &[f32], words: &SpecialWords) -> Result<Transcript> {
        match self {
            Model::Parakeet(m) => m.transcribe_biased(samples, words),
            Model::Granite(m) => m.transcribe_biased(samples, words),
        }
    }

    /// Lists the special words the decoder skips because the model's vocabulary can't spell
    /// them. Includes the reason for each rejection. A spoken form appears under its spoken
    /// name even if the written replacement caused the rejection.
    pub fn unusable_special_words(&self, words: &SpecialWords) -> Vec<(String, Rejection)> {
        Compiled::new(words, self.tokenizer()).1
    }

    /// Returns the model's tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        match self {
            Model::Parakeet(m) => m.tokenizer(),
            Model::Granite(m) => m.tokenizer(),
        }
    }

    pub fn isa(&self) -> Isa {
        match self {
            Model::Parakeet(m) => m.isa(),
            Model::Granite(m) => m.isa(),
        }
    }

    pub fn threads(&self) -> usize {
        match self {
            Model::Parakeet(m) => m.threads(),
            Model::Granite(m) => m.threads(),
        }
    }

    /// Returns the precision of the weight matrices if they all use the same one.
    pub fn precision(&self) -> Option<Precision> {
        match self {
            Model::Parakeet(m) => m.precision(),
            Model::Granite(m) => m.precision(),
        }
    }

    /// Returns the number of bytes of weights in memory.
    pub fn weight_bytes(&self) -> usize {
        match self {
            Model::Parakeet(m) => m.weight_bytes(),
            Model::Granite(m) => m.weight_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granite_is_the_default_and_parakeet_takes_the_languages_granite_lacks() {
        assert_eq!(ModelType::DEFAULT, ModelType::Granite);
        assert_eq!(ModelType::for_language("en"), Some(ModelType::Granite));
        assert_eq!(ModelType::for_language("pt-BR"), Some(ModelType::Granite));
        assert_eq!(ModelType::for_language("ja_jp"), Some(ModelType::Granite));
        assert_eq!(ModelType::for_language("pl"), Some(ModelType::Parakeet));
        assert_eq!(ModelType::for_language("UK"), Some(ModelType::Parakeet));
        assert_eq!(ModelType::for_language("zh"), None);
        assert_eq!(ModelType::for_language(""), None);
    }

    #[test]
    fn each_model_recommends_an_8_bit_precision_its_packs_can_hold() {
        assert_eq!(ModelType::Parakeet.recommended_precision(), Precision::Q8_0);
        assert_eq!(ModelType::Granite.recommended_precision(), Precision::Int8);
        for model in [ModelType::Parakeet, ModelType::Granite] {
            assert_eq!(model.recommended_precision().value_bytes(), 1);
        }
    }
}

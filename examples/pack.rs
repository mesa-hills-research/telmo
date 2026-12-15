//! Converts a model to a pack that Telmo can memory-map on load.
//!
//! ```text
//! cargo run --release --example pack -- MODEL OUT.pack [--precision P]
//! cargo run --release --example pack -- --list FILE.pack
//! ```
//!
//! For Parakeet TDT or Granite Speech, `MODEL` is a directory with `model.safetensors`,
//! `config.json`, and `tokenizer.json`. A disfluency tagger directory also needs
//! `tagger.json`. For Parakeet you can instead pass NVIDIA's GGUF file with `tokenizer.json`
//! alongside it.
//!
//! `--precision` accepts f32, f16, bf16, int8, or q8_0. The defaults are the recommended
//! 8-bit precisions for each model. Granite uses int8 and both Parakeet and the tagger use
//! q8_0. Converting NVIDIA's GGUF file at q8_0 preserves its blocks unchanged.
//!
//! `--list` prints the metadata and entries in a pack.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use telmo::Precision;
use telmo::disfluency;
use telmo::model::ModelType;
use telmo::pack::{self, FileSink, Kind, Pack};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut precision = None;
    let mut list = false;
    let mut paths: Vec<PathBuf> = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--precision" => {
                precision = Some(
                    args.next()
                        .as_deref()
                        .and_then(Precision::from_name)
                        .ok_or("--precision takes f32, f16, bf16, int8 or q8_0")?,
                )
            }
            "--list" => list = true,
            _ => paths.push(arg.into()),
        }
    }
    if list {
        let [path] = paths.as_slice() else {
            return Err("--list takes one pack".into());
        };
        let pack = Pack::open(path).map_err(|e| e.to_string())?;
        println!("model {}", pack.model());
        for (k, v) in pack.metadata() {
            println!("{k} {v}");
        }
        for e in pack.entries() {
            let kind = match &e.kind {
                Kind::Matrix { precision, n, k } => format!("{precision} {n}x{k}"),
                Kind::F32 { shape } => format!("f32 {shape:?}"),
                Kind::Bytes => "bytes".into(),
            };
            println!("{}\t{kind}\t{}", e.name, e.size());
        }
        return Ok(());
    }
    let [input, output] = paths.as_slice() else {
        return Err("Usage: pack MODEL OUT.pack [--precision P], or pack --list FILE.pack".into());
    };
    let start = Instant::now();
    let precision = if input.join("tagger.json").is_file() {
        let precision = precision.unwrap_or(disfluency::RECOMMENDED_PRECISION);
        let metadata = pack::metadata_for(input, precision);
        let mut sink = FileSink::create(output, disfluency::PACK_MODEL, metadata)
            .map_err(|e| e.to_string())?;
        disfluency::convert_path(input, precision, &mut sink).map_err(|e| e.to_string())?;
        sink.finish().map_err(|e| e.to_string())?;
        precision
    } else {
        let model = ModelType::detect(input).map_err(|e| e.to_string())?;
        let precision = precision.unwrap_or(model.recommended_precision());
        let mut sink = FileSink::create(
            output,
            model.pack_model(),
            pack::metadata_for(input, precision),
        )
        .map_err(|e| e.to_string())?;
        model
            .convert_path(input, precision, &mut sink)
            .map_err(|e| e.to_string())?;
        sink.finish().map_err(|e| e.to_string())?;
        precision
    };
    let bytes = std::fs::metadata(output).map_err(|e| e.to_string())?.len();
    eprintln!(
        "Wrote {} ({:.0} MB, {precision}) in {:.1} s.",
        output.display(),
        bytes as f64 / 1e6,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

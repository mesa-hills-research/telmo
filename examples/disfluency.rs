//! Reports each word the disfluency tagger would delete so you can compare implementations.
//!
//! ```text
//! cargo run --release --example disfluency -- TAGGER ROWS.jsonl [--threads N] [--guards] > OUT.jsonl
//! cargo run --release --example disfluency -- --hand-written ROWS.jsonl [--guards] > OUT.jsonl
//! ```
//!
//! `TAGGER` is a pack or an export directory. The loader converts an export to f32. Use
//! `--hand-written` instead to select the hand-written tagger. Each line of `ROWS.jsonl`
//! contains an `id` and the `words` from the speech model.
//!
//! Each output line gives the same `id` and the following results per word:
//!
//! - `deleted` indicates a deletion.
//! - `p` is the tagger's probability or 1 for a word the filler rules delete.
//! - `letters` contains the first letter of the most likely deletion tag for each word.
//! - `filler` records deletions by filler rules. `rule` records deletions by other rules or
//!   the hand-written network. `rules` includes either kind of deletion.
//! - `--guards` adds `guarded` with vetoed deletions removed.
//! - `--punctuation` adds the words after capitalization and punctuation changes. `default`
//!   uses the default rules and `wide` joins more sentences.

use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use telmo::disfluency::{Guards, Punctuation, Tagger};
use telmo::json::{self, Value};
use telmo::{Options, Precision};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn flags(values: impl Iterator<Item = bool>) -> String {
    let list: Vec<&str> = values.map(|v| if v { "true" } else { "false" }).collect();
    format!("[{}]", list.join(","))
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut options = Options {
        precision: Precision::F32,
        ..Options::default()
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    let (mut hand_written, mut guards, mut punctuation) = (false, None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--hand-written" => hand_written = true,
            "--guards" => guards = Guards::for_language("en"),
            "--punctuation" => punctuation = Punctuation::for_language("en"),
            "--threads" => {
                options.threads =
                    (args.next().and_then(|t| t.parse().ok())).ok_or("--threads takes a number")?
            }
            _ => paths.push(arg.into()),
        }
    }
    let (tagger, rows) = match (hand_written, paths.as_slice()) {
        (true, [rows]) => (Tagger::hand_written(), rows),
        (false, [tagger, rows]) => (
            Tagger::load(tagger, &options).map_err(|e| e.to_string())?,
            rows,
        ),
        _ => {
            return Err(
                "Usage: disfluency TAGGER ROWS.jsonl [--threads N] [--guards], or disfluency --hand-written ROWS.jsonl [--guards]".into(),
            );
        }
    };
    let text = std::fs::read_to_string(rows).map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    let (start, mut count) = (Instant::now(), 0);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let row = json::parse(line.as_bytes()).map_err(|e| e.to_string())?;
        let id = row.get("id").ok_or("a row has no id")?;
        let words: Vec<&str> = (row.get("words").and_then(Value::as_array))
            .ok_or("a row has no words")?
            .iter()
            .map(|w| w.as_str().ok_or("a word isn't a string"))
            .collect::<Result<_, _>>()?;
        let decided = tagger.decide(&words);
        let p: Vec<String> = (decided.iter())
            .map(|d| format!("{:?}", if d.filler { 1.0 } else { d.probability }))
            .collect();
        let deleted: Vec<bool> = decided.iter().map(|d| d.deleted).collect();
        let guarded = match &guards {
            Some(g) => {
                let vetoed = g.veto(&words, &deleted);
                let kept = (deleted.iter().zip(vetoed)).map(|(&d, v)| d && !v);
                format!(r#","guarded":{}"#, flags(kept))
            }
            None => String::new(),
        };
        let strings = |words: Vec<String>| -> String {
            let list: Vec<String> = (words.into_iter())
                .map(|w| Value::String(w).to_json())
                .collect();
            format!("[{}]", list.join(","))
        };
        let fixed = match &punctuation {
            Some(p) => format!(
                r#","default":{},"wide":{}"#,
                strings(p.apply(&words)),
                strings(p.joining_more().apply(&words))
            ),
            None => String::new(),
        };
        writeln!(
            out,
            r#"{{"id":{},"deleted":{},"p":[{}],"letters":"{}","filler":{},"rule":{},"rules":{}{guarded}{fixed}}}"#,
            id.to_json(),
            flags(deleted.iter().copied()),
            p.join(","),
            decided.iter().map(|d| d.tag).collect::<String>(),
            flags(decided.iter().map(|d| d.filler)),
            flags(decided.iter().map(|d| d.rule)),
            flags(decided.iter().map(|d| d.filler || d.rule)),
        )
        .map_err(|e| e.to_string())?;
        count += 1;
    }
    out.flush().map_err(|e| e.to_string())?;
    eprintln!(
        "{count} utterances in {:.1} s with {} threads ({:?}).",
        start.elapsed().as_secs_f64(),
        tagger.threads(),
        tagger.precision()
    );
    Ok(())
}

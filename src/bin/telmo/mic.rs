//! Records microphone input through Capta. The system mixes the input down to mono and
//! resamples it to 48 kHz. On macOS and Windows, recording uses the device's native rate if
//! the system can't resample it.

use std::sync::Arc;

use crate::capture::Capture;
use crate::record::pick_device;

/// The target sample rate. Most microphones use this rate, so resampling is rare.
const SAMPLE_RATE: u32 = 48_000;

/// An input device that starts listening on `open`. `capture` keeps only samples between the
/// start and end of each take.
pub struct Mic {
    pub name: String,
    pub sample_rate: u32,
    pub capture: Arc<Capture>,
    _recording: capta::Capture,
}

fn input_devices() -> Result<Vec<capta::Device>, String> {
    capta::devices().map_err(|e| format!("Couldn't list the input devices ({e})."))
}

/// Lists input device names and indicates which device is the system default.
pub fn devices() -> Result<Vec<(String, bool)>, String> {
    Ok(input_devices()?
        .into_iter()
        .map(|d| (d.name, d.is_default))
        .collect())
}

/// Opens the default input or the device selected by number or part of its name.
pub fn open(device: Option<&str>) -> Result<Mic, String> {
    let device = match device {
        None => None,
        Some(pick) => {
            let mut all = input_devices()?;
            let names: Vec<String> = all.iter().map(|d| d.name.clone()).collect();
            Some(all.swap_remove(pick_device(&names, pick)?).id)
        }
    };
    let options = capta::Options {
        device,
        sample_rate: SAMPLE_RATE,
        ..capta::Options::default()
    };
    let capture = Arc::new(Capture::new());
    let (on_audio, on_error) = (Arc::clone(&capture), Arc::clone(&capture));
    let recording = capta::open(
        &options,
        move |samples, _| on_audio.push(samples.iter().copied()),
        move |error| on_error.fail(error.to_string()),
    )
    .map_err(|e| format!("Couldn't open the microphone ({e})."))?;
    Ok(Mic {
        name: recording.device().name.clone(),
        sample_rate: recording.sample_rate(),
        capture,
        _recording: recording,
    })
}

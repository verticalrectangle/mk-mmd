//! `mk timeline`: a song span's stems, beats, bars, loudness, note onsets, hit lanes and word timings.

pub mod analyze;
pub mod cmd;
pub mod demucs;
mod difflib;
pub mod hits;
pub mod signal;
pub mod stems;
pub mod tokens;
pub mod wav2vec2;
pub mod whisper;
pub mod words;

//! The finished frames into their encoder: ffmpeg reading NV12 (or rgb24) on its stdin, written by a thread of its own a
//! few frames behind the GPU, each padded here to whole macroblocks where the card's H.264 needs them.

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow, bail};

/// Frames between the GPU's readback and the encoder's pipe: what evens out an encoder that takes a few at a time.
const QUEUE: usize = 6;

/// An NV12 frame's size as the GPU makes it, and the columns and rows repeated from its edge after it.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub w: usize,
    pub h: usize,
    pub right: usize,
    pub bottom: usize,
}

impl Shape {
    /// `nv12` with its last column and row repeated over the padding, into `out`.
    pub fn pad(&self, nv12: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let (luma, chroma) = nv12.split_at(self.w * self.h);
        for (plane, pixel, below) in [(luma, 1, self.bottom), (chroma, 2, self.bottom / 2)] {
            for row in plane.chunks_exact(self.w) {
                out.extend_from_slice(row);
                for _ in 0..self.right / pixel {
                    out.extend_from_slice(&row[self.w - pixel..]);
                }
            }
            let last = out.len() - (self.w + self.right);
            for _ in 0..below {
                out.extend_from_within(last..last + self.w + self.right);
            }
        }
    }
}

/// A running encoder: `put` frames, then `finish`.
pub struct Encoder {
    ffmpeg: Child,
    shape: Option<Shape>,
    full: Option<mpsc::SyncSender<Vec<u8>>>,
    empty: mpsc::Receiver<Vec<u8>>,
    pipe: Option<JoinHandle<std::io::Result<()>>>,
}

impl Encoder {
    /// `argv` started, its stdin the frames; `shape` when they are NV12 to pad.
    pub fn start(argv: &[String], shape: Option<Shape>) -> Result<Encoder> {
        let (program, args) = argv.split_first().context("the post job's encoder is empty")?;
        let mut ffmpeg = Command::new(program).args(args).stdin(Stdio::piped()).stdout(Stdio::null()).spawn()
            .with_context(|| format!("cannot start {program}"))?;
        let mut stdin = ffmpeg.stdin.take().context("the encoder's stdin")?;
        let (full, frames) = mpsc::sync_channel::<Vec<u8>>(QUEUE);
        let (back, empty) = mpsc::channel();
        let pipe = std::thread::spawn(move || {
            for frame in frames {
                stdin.write_all(&frame)?;
                back.send(frame).ok();
            }
            Ok(())
        });
        Ok(Encoder { ffmpeg, shape, full: Some(full), empty, pipe: Some(pipe) })
    }

    pub fn put(&mut self, frame: &[u8]) -> Result<()> {
        let mut buf = self.empty.try_recv().unwrap_or_default();
        match &self.shape {
            Some(shape) => shape.pad(frame, &mut buf),
            None => {
                buf.clear();
                buf.extend_from_slice(frame);
            }
        }
        if self.full.as_ref().is_none_or(|f| f.send(buf).is_err()) {
            bail!("ffmpeg stopped taking frames");
        }
        Ok(())
    }

    /// The last frames in, the file closed.
    pub fn finish(mut self) -> Result<()> {
        self.full = None;
        let wrote = self.pipe.take().map(|p| p.join().map_err(|_| anyhow!("the encoder's writer panicked"))).transpose()?;
        let status = self.ffmpeg.wait().context("waiting for ffmpeg")?;
        if !status.success() {
            bail!("ffmpeg failed ({status})");
        }
        wrote.unwrap_or(Ok(())).context("writing to ffmpeg")
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if self.pipe.is_some() {                        // not finished: the run failed
            self.ffmpeg.kill().ok();
            self.ffmpeg.wait().ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Shape;

    #[test]
    fn the_edge_is_repeated_over_the_padding() {
        // 4 x 2 with 2 columns and 2 rows more: luma rows, then a row of chroma pairs
        let mut out = Vec::new();
        Shape { w: 4, h: 2, right: 2, bottom: 2 }.pad(&[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13], &mut out);
        assert_eq!(out, [1, 2, 3, 4, 4, 4, 5, 6, 7, 8, 8, 8, 5, 6, 7, 8, 8, 8, 5, 6, 7, 8, 8, 8,
                         10, 11, 12, 13, 12, 13, 10, 11, 12, 13, 12, 13]);
    }
}

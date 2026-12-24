//! `mk post`'s draft of an output (out/<name>_<output>_draft.mp4) as the scene viewer decodes it with WebCodecs (Tern's
//! browser block plays no `<video>`): the H.264 decoder's setup (the codec string and the avcC record from the file's sample
//! description) and every video sample in decode order as [file offset, size, presentation time in microseconds, keyframe],
//! from ffprobe; kept in the site cache by the file's size and time.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow, bail};
use mk_base::project::Project;
use mk_base::pyjson::{self, Style};
use serde_json::{Value, json};

use crate::common::{base64, items, make_room, name, output, sha1, stamp, tail, which, write};

pub fn path(proj: &Project, output: &str) -> PathBuf {
    proj.root.join("out").join(crate::play::video_name(proj, output, "draft"))
}

/// The boxes of a piece of an MP4: each one's kind and what it holds.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(data.get(..4)?.try_into().ok()?) as u64;
        let kind = data.get(4..8)?;
        let (head, size) = match size {
            0 => (8, data.len() as u64),
            1 => (16, u64::from_be_bytes(data.get(8..16)?.try_into().ok()?)),
            n => (8, n),
        };
        if size < head {
            return None;
        }
        let end = size.min(data.len() as u64) as usize;
        let held = data.get(head as usize..end)?;
        data = &data[end..];
        Some((kind, held))
    })
}

/// The avcC record of the first H.264 sample description in an MP4 (moov/trak/mdia/minf/stbl/stsd/avc1).
fn avcc(data: &[u8]) -> Option<&[u8]> {
    boxes(data).find_map(|(kind, held)| match kind {
        b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" => avcc(held),
        // after its version, flags and count; and after a picture entry's own fields
        b"stsd" => boxes(held.get(8..)?).filter(|e| matches!(e.0, b"avc1" | b"avc3")).find_map(|(_, entry)| {
            boxes(entry.get(78..)?).find(|c| c.0 == b"avcC").map(|c| c.1)
        }),
        _ => None,
    })
}

/// `{codec, description (base64 avcC), width, height, samples}` of an H.264 MP4 (see above).
pub fn index(mp4: &Path, cache: &Path) -> Result<Value> {
    let (size, time) = stamp(mp4)?;
    let key = sha1(format!("{}|{size}|{time}", mk_base::config::resolve(mp4).display()).as_bytes());
    let out = cache.join("drafts").join(format!("{}.json", &key[..20]));
    if out.is_file() {
        return pyjson::read(&out);
    }
    let probe = which("ffprobe").context("ffprobe is not on PATH (it comes with ffmpeg)")?;
    let mut ask = Command::new(probe);
    ask.args(["-v", "error", "-select_streams", "v:0", "-show_entries"]);
    ask.args(["stream=codec_name,width,height:packet=pts_time,pos,size,flags", "-of", "json"]).arg(mp4);
    let r = output(&mut ask)?;
    let unread = || {
        let why = String::from_utf8_lossy(&r.stderr);
        anyhow!("ffprobe cannot read {}: {}", name(mp4), tail(why.trim(), 200))
    };
    let doc = pyjson::loads(&r.stdout).map_err(|_| unread())?;
    let stream = doc["streams"].get(0).ok_or_else(unread)?;
    let data = crate::common::read(mp4)?;
    let record = avcc(&data).filter(|r| r.len() >= 4 && stream["codec_name"] == "h264");
    let Some(record) = record else { bail!("{} is not H.264 in an MP4", name(mp4)) };
    // ffprobe writes numbers as text, one it does not know as N/A
    let num = |v: &Value| v.as_str().and_then(|s| s.parse::<f64>().ok());
    let samples = items(&doc["packets"]).iter().filter_map(|p| {
        let key = p["flags"].as_str().is_some_and(|f| f.contains('K'));
        let time = (num(&p["pts_time"])? * 1e6).round_ties_even() as i64;
        Some(json!([num(&p["pos"])? as u64, num(&p["size"])? as u64, time, key]))
    });
    let hex: String = record[1..4].iter().map(|b| format!("{b:02x}")).collect();
    let doc = json!({"codec": format!("avc1.{hex}"), "description": base64(record), "width": stream["width"],
                     "height": stream["height"], "samples": samples.collect::<Vec<_>>()});
    make_room(&out)?;
    write(&out, pyjson::dumps(&doc, Style::PLAIN)?)?;
    Ok(doc)
}

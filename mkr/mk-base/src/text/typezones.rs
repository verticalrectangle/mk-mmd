//! Lyric type per shot (docs/design.md: Text, Lyrics: zones): which words of a line stand in which shot.
//!
//! A line of lyrics that runs across a cut is set again in every shot it is on screen in: `lyrics = {zones = {<shot> =
//! {...}}}` gives each shot its own placement and look (a band at the bottom where the faces are high, a plain stencil over a
//! silhouette), and the words that were already up at the cut come with it, set in the new shot's zone. This module only
//! decides who stands where, in frames. Grade A.

/// The words of a line that stand in one shot.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Block<'a> {
    pub shot: &'a str,
    /// their indices, in order, never empty (always a run of the line, since the words land in order)
    pub words: Vec<usize>,
    /// the frames the block runs, `first..end`: the shot's own clipped to when the words are up
    pub first: i64,
    pub end: i64,
}

/// The words of a line shot by shot. `lands`, `hides`: per word, the clip frame it lands on and the first frame it is gone;
/// `shots`: each shot's name and frames `first..end` in cut order; `min_run` (2): a word has to be on screen for this many
/// frames inside a shot to be set in it (one that lands the frame before a cut is carried to the next shot instead of
/// flashing up). A shot nobody stands in is left out; so is a word that never gets that many frames.
pub fn plan_blocks<'a>(lands: &[i64], hides: &[i64], shots: &[(&'a str, i64, i64)], min_run: i64) -> Vec<Block<'a>> {
    let stands = |k: usize, a: i64, b: i64| hides[k].min(b) - lands[k].max(a) >= min_run;
    let block = |&(shot, a, b): &(&'a str, i64, i64)| {
        let words: Vec<usize> = (0..lands.len()).filter(|&k| stands(k, a, b)).collect();
        let first = words.iter().map(|&k| lands[k]).min()?.max(a);
        let end = words.iter().map(|&k| hides[k]).max()?.min(b);
        Some(Block { shot, words, first, end })
    };
    shots.iter().filter_map(block).collect()
}

/// The indices of the words that no block holds: they never get on screen.
pub fn split_words(blocks: &[Block], n: usize) -> Vec<usize> {
    (0..n).filter(|k| !blocks.iter().any(|b| b.words.contains(k))).collect()
}

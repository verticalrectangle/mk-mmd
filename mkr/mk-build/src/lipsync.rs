//! Lip sync: timeline words -> espeak-ng IPA phonemes -> the five vowel morphs (semantic a i u e o).
//!
//! Each word spans [start, voiced_end]; consonants take a short fixed slice, vowels share the rest (the last vowel gets the
//! held note). The mouth closes for m/b/p and returns to rest between words further apart than `gap_close`. Mouth size
//! follows the vocal loudness (`vocal_db` per frame, optional). The words come from a local timeline file and are phonemised
//! at build time; nothing here prints or stores lyric text.
//!
//! Timeline: {"fps": 30, "lines": [{"words": [{"text", "start", "voiced_end"}, ...]}, ...], "vocal_db": [...]} with times in
//! clip seconds. Grade A for the keys' times, B for their values.

use crate::nums::{float, truthy, whole};
use crate::stepped::{self as st, Window};
use anyhow::{Context, Result, anyhow, bail};
use mk_base::np::rint;
use mk_base::pyjson::{Repr, g};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub const VOWELS: [&str; 5] = ["a", "i", "u", "e", "o"];
const TIE: char = '\u{200d}';
const DROP: &str = "ˈˌ.|‖-";
/// s: a held vowel is open by the first, its glide or its close begins the second before its end, a key every third.
const HOLD: (f64, f64, f64) = (0.08, 0.14, 0.3);
/// s: `hold = true`: a vowel longer than this is held.
const HELD: f64 = 0.3;

/// The five morphs' weights, in [`VOWELS`]' order.
pub type Shape = [f64; 5];

fn vowel(c: char) -> Option<Shape> {
    //                a     i     u     e     o
    Some(match c {
        'i' => [0.0, 0.75, 0.0, 0.0, 0.0],
        'ɪ' => [0.0, 0.55, 0.0, 0.15, 0.0],
        'e' | 'ɛ' => [0.0, 0.0, 0.0, 0.75, 0.0],
        'æ' => [0.7, 0.0, 0.0, 0.3, 0.0],
        'a' => [0.9, 0.0, 0.0, 0.0, 0.0],
        'ɑ' => [1.0, 0.0, 0.0, 0.0, 0.0],
        'ɐ' => [0.7, 0.0, 0.0, 0.0, 0.0],
        'ʌ' => [0.65, 0.0, 0.0, 0.0, 0.0],
        'ɒ' => [0.2, 0.0, 0.0, 0.0, 0.8],
        'ɔ' | 'o' => [0.0, 0.0, 0.0, 0.0, 0.85],
        'u' => [0.0, 0.0, 0.85, 0.0, 0.0],
        'ʊ' => [0.0, 0.0, 0.65, 0.0, 0.0],
        'ə' => [0.4, 0.0, 0.0, 0.15, 0.0],
        'ɚ' => [0.0, 0.0, 0.3, 0.25, 0.0],
        'ɜ' => [0.0, 0.0, 0.2, 0.45, 0.0],
        'ᵻ' => [0.0, 0.45, 0.0, 0.0, 0.0],
        _ => return None,
    })
}

fn consonant(c: char) -> Option<Shape> {
    Some(match c {
        'm' | 'b' | 'p' => [0.0; 5],
        'f' | 'v' => [0.0, 0.18, 0.0, 0.0, 0.0],
        'w' => [0.0, 0.0, 0.7, 0.0, 0.0],
        'j' => [0.0, 0.4, 0.0, 0.0, 0.0],
        'ɹ' | 'r' => [0.0, 0.0, 0.3, 0.0, 0.0],
        'ʃ' | 'ʒ' => [0.0, 0.15, 0.35, 0.0, 0.0],
        'l' => [0.12, 0.22, 0.0, 0.0, 0.0],
        'h' => [0.3, 0.0, 0.0, 0.0, 0.0],
        'k' | 'ɡ' | 'ŋ' => [0.25, 0.0, 0.0, 0.0, 0.0],
        _ => return None,
    })
}

/// The IPA of a word, as espeak-ng says it (each word asked once).
pub fn ipa(word: &str, voice: &str) -> Result<String> {
    static SAID: Mutex<Option<HashMap<(String, String), String>>> = Mutex::new(None);
    let w: String = word.to_lowercase().chars().filter(|c| c.is_alphabetic() || *c == '\'').collect();
    if w.is_empty() {
        return Ok(String::new());
    }
    let key = (voice.to_owned(), w);
    if let Some(said) = SAID.lock().unwrap().as_ref().and_then(|s| s.get(&key)) {
        return Ok(said.clone());
    }
    let said = match voice::say(&key.1, voice) {
        Some(s) => s,
        None => {
            let out = std::process::Command::new("espeak-ng")
                .args(["-q", "--ipa=3", "-v", voice, &key.1])
                .output()
                .context("lip sync needs espeak-ng")?;
            String::from_utf8_lossy(&out.stdout).trim().to_owned()
        }
    };
    SAID.lock().unwrap().get_or_insert_default().insert(key, said.clone());
    Ok(said)
}

/// espeak-ng's own library, when this machine has it: a word takes microseconds, where starting the program takes a tenth of a
/// second.
mod voice {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::sync::Mutex;

    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    type Initialize = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
    type SetVoice = unsafe extern "C" fn(*const c_char) -> c_int;
    type SelectVoice = unsafe extern "C" fn(*const Voice) -> c_int;
    type Phonemes = unsafe extern "C" fn(*mut *const c_void, c_int, c_int) -> *const c_char;

    /// The library's `espeak_VOICE`: what a voice is chosen by.
    #[repr(C)]
    struct Voice {
        name: *const c_char,
        languages: *const c_char,
        identifier: *const c_char,
        gender: u8,
        age: u8,
        variant: u8,
        unused: u8,
        score: c_int,
        spare: *const c_void,
    }

    struct Library {
        set_voice: SetVoice,
        select_voice: SelectVoice,
        phonemes: Phonemes,
        /// The voice it speaks with now.
        voice: String,
    }

    const NOW: c_int = 2; // RTLD_NOW
    const SYNCHRONOUS: c_int = 2; // no sound card opened
    const DONT_EXIT: c_int = 0x8000; // without its data: an error, not the end of the program
    const UTF8: c_int = 1;
    /// IPA, the parts of a sound tied with a joiner: the program's `--ipa=3`.
    const TIED_IPA: c_int = 0x02 | 0x80 | (super::TIE as c_int) << 8;

    fn open() -> Option<Library> {
        // SAFETY: the library is never closed, and these are the types its header gives the functions.
        unsafe {
            let library = dlopen(c"libespeak-ng.so.1".as_ptr(), NOW);
            if library.is_null() {
                return None;
            }
            let get = |name: &CStr| Some(dlsym(library, name.as_ptr())).filter(|f| !f.is_null());
            let start: Initialize = std::mem::transmute(get(c"espeak_Initialize")?);
            let set_voice: SetVoice = std::mem::transmute(get(c"espeak_SetVoiceByName")?);
            let select_voice: SelectVoice = std::mem::transmute(get(c"espeak_SetVoiceByProperties")?);
            let phonemes: Phonemes = std::mem::transmute(get(c"espeak_TextToPhonemes")?);
            (start(SYNCHRONOUS, 0, std::ptr::null(), DONT_EXIT) > 0).then_some(Library {
                set_voice,
                select_voice,
                phonemes,
                voice: String::new(),
            })
        }
    }

    /// A word's IPA; None when the library is not here or does not know the voice.
    pub fn say(word: &str, voice: &str) -> Option<String> {
        static LIBRARY: Mutex<Option<Option<Library>>> = Mutex::new(None);
        let mut held = LIBRARY.lock().unwrap();
        let l = held.get_or_insert_with(open).as_mut()?;
        let (text, name) = (CString::new(word).ok()?, CString::new(voice).ok()?);
        // SAFETY: called one at a time (the lock); `at` walks `text`, which outlives the loop, and is null at its end; what
        // is returned is a string of the library's own, read before the next call.
        unsafe {
            if l.voice != voice {
                l.voice.clear();
                // a voice's name, else a language, as the program takes its `-v`
                let none = std::ptr::null();
                let language = Voice {
                    name: none,
                    languages: name.as_ptr(),
                    identifier: none,
                    gender: 0,
                    age: 0,
                    variant: 0,
                    unused: 0,
                    score: 0,
                    spare: std::ptr::null(),
                };
                if (l.set_voice)(name.as_ptr()) != 0 && (l.select_voice)(&language) != 0 {
                    return None;
                }
                l.voice = voice.to_owned();
            }
            let mut at: *const c_void = text.as_ptr().cast();
            let mut out = String::new();
            while !at.is_null() {
                let part = (l.phonemes)(&mut at, UTF8, TIED_IPA);
                if !part.is_null() {
                    out.push_str(&CStr::from_ptr(part).to_string_lossy());
                }
            }
            Some(out.trim().to_owned())
        }
    }
}

/// The sounds of an IPA text; diphthongs (tied with a joiner) and long marks stay in one.
pub fn phonemes(ipa: &str) -> Vec<String> {
    let s: Vec<char> = ipa.chars().filter(|c| !DROP.contains(*c) && !c.is_whitespace()).collect();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < s.len() {
        let from = i;
        i += 1;
        while i < s.len() && ("ːˑ".contains(s[i]) || s[i - 1] == TIE || s[i] == TIE) {
            i += 1;
        }
        let sound: String = s[from..i].iter().filter(|c| **c != TIE).collect();
        if !sound.is_empty() {
            out.push(sound);
        }
    }
    out
}

/// What the mouth does for a sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sound {
    pub shape: Shape,
    /// A diphthong's second shape.
    pub then: Option<Shape>,
    pub vowel: bool,
}

pub fn shapes(sound: &str) -> Sound {
    let base = || sound.chars().filter(|c| !"ːˑ".contains(*c));
    let mut vowels = base().filter_map(vowel);
    if let Some(shape) = vowels.next() {
        return Sound { shape, then: vowels.next(), vowel: true };
    }
    Sound { shape: base().find_map(consonant).unwrap_or([0.1, 0.22, 0.0, 0.0, 0.0]), then: None, vowel: false }
}

/// A word of a timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Word<'a> {
    pub text: &'a str,
    pub start: f64,
    pub end: f64,
    /// Its line and its place in it, from 0.
    pub at: (usize, usize),
}

fn lines_of(timeline: &Value) -> Result<Vec<Vec<Word<'_>>>> {
    let lines = timeline.get("lines").and_then(Value::as_array).context("the timeline has no `lines`")?;
    let mut out = Vec::with_capacity(lines.len());
    for (ln, l) in lines.iter().enumerate() {
        let mut words = Vec::new();
        for (wd, w) in l.get("words").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let n = |k: &str| {
                let v = w.get(k).and_then(Value::as_f64);
                v.with_context(|| format!("word {}.{}: no `{k}`", ln + 1, wd + 1))
            };
            let text = w.get("text").and_then(Value::as_str).unwrap_or("");
            words.push(Word { text, start: n("start")?, end: n("voiced_end")?, at: (ln, wd) });
        }
        out.push(words);
    }
    Ok(out)
}

fn whole_numbers<const N: usize>(v: &Value) -> Option<[i64; N]> {
    let list = v.as_array().filter(|a| a.len() == N)?;
    let mut out = [0; N];
    for (slot, v) in out.iter_mut().zip(list) {
        *slot = whole(v)?;
    }
    Some(out)
}

/// The words of the chosen lines (from 1: a range [a, b], both in it, or a list), or the chosen `words`: [[line, word],
/// ...] (from 1; a negative word counts from the end of its line, so [2, -1] is line 2's last word), in time order.
pub fn select_words<'a>(timeline: &'a Value, lines: Option<&Value>, words: Option<&Value>) -> Result<Vec<Word<'a>>> {
    let all = lines_of(timeline)?;
    if let Some(words) = words {
        if lines.is_some() {
            bail!("give `lines` or `words`, not both");
        }
        let mut out: Vec<Word> = Vec::new();
        for pick in words.as_array().ok_or_else(|| anyhow!("words: {} is not a list", words.repr()))? {
            let said = pick.repr();
            let [ln, wd] = whole_numbers(pick).ok_or_else(|| anyhow!("words: {said} is not [line, word]"))?;
            let Some(ws) = usize::try_from(ln - 1).ok().and_then(|i| all.get(i)) else {
                bail!("words: {said}: no line {ln} (the timeline has {})", all.len());
            };
            if wd == 0 || wd.unsigned_abs() as usize > ws.len() {
                bail!("words: {said}: line {ln} has {} words", ws.len());
            }
            let w = ws[if wd > 0 { wd as usize - 1 } else { ws.len() - wd.unsigned_abs() as usize }];
            if !out.iter().any(|o| o.at == w.at) {
                out.push(w);
            }
        }
        out.sort_by(|a, b| a.start.total_cmp(&b.start));
        return Ok(out);
    }
    let Some(lines) = lines else { return Ok(all.into_iter().flatten().collect()) };
    let chosen: Vec<i64> = match whole_numbers::<2>(lines) {
        Some([a, b]) => (a..=b).collect(),
        None => lines.as_array().into_iter().flatten().filter_map(whole).collect(),
    };
    let mut out = Vec::new();
    for ln in chosen {
        let ws = usize::try_from(ln - 1).ok().and_then(|i| all.get(i));
        out.extend(ws.ok_or_else(|| anyhow!("lines: no line {ln} (the timeline has {})", all.len()))?);
    }
    Ok(out)
}

/// `sing`'s `steps`: the mouth on the poses of the member's `[[stepped]]` windows, checked against these.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Steps {
    pub fps: Option<f64>,
    pub from: Option<f64>,
}

/// None or false (off), true or `{fps = 12, from = 0.0}` (each key optional).
pub fn steps_of(v: Option<&Value>) -> Result<Option<Steps>> {
    match v {
        None | Some(Value::Null | Value::Bool(false)) => return Ok(None),
        Some(Value::Bool(true)) => return Ok(Some(Steps::default())),
        Some(Value::Object(t)) => {
            let known = t.iter().all(|(k, v)| ["fps", "from"].contains(&k.as_str()) && v.is_number());
            let out = Steps { fps: t.get("fps").and_then(Value::as_f64), from: t.get("from").and_then(Value::as_f64) };
            if known && out.fps.is_none_or(|f| (1.0..=240.0).contains(&f)) {
                return Ok(Some(out));
            }
        }
        _ => {}
    }
    let v = v.map_or_else(String::new, Repr::repr);
    bail!("steps = {v}: expected true or {{fps = 12, from = 0.0}} (the member's [[stepped]] grid)")
}

/// Checks `steps` against the windows with the member in them (`frame0` the scene's frame of clip second 0): its `fps` must
/// be the rate of every one and its `from` (clip s) the start of one.
pub fn step_windows(steps: &Steps, windows: &[&Window], fps: f64, frame0: i64) -> Result<()> {
    if windows.is_empty() {
        bail!("steps: the member is in no [[stepped]] window");
    }
    let mut rates: Vec<f64> = windows.iter().map(|w| w.fps).collect();
    rates.sort_by(f64::total_cmp);
    rates.dedup();
    if let Some(rate) = steps.fps.filter(|r| rates != [*r]) {
        let rates: Vec<String> = rates.iter().map(|r| g(*r)).collect();
        let rates = rates.join(" and ");
        bail!("steps: fps = {}, but the member's [[stepped]] windows draw {rates} poses a second", g(rate));
    }
    let starts: Vec<f64> = windows.iter().map(|w| (w.from - frame0) as f64 / fps).collect();
    if let Some(from) = steps.from.filter(|f| !starts.iter().any(|s| (s - f).abs() <= 0.5 / fps)) {
        let starts: Vec<String> = starts.iter().map(|s| g(*s)).collect();
        let starts = starts.join(", ");
        bail!("steps: from = {}, but the member's [[stepped]] windows start at {starts} s", g(from));
    }
    Ok(())
}

/// `sing`'s `hold`: None or false (off), true or seconds (0.1 .. 5): how long a vowel is sung before it is held open.
pub fn hold_of(v: Option<&Value>) -> Result<Option<f64>> {
    match v {
        None | Some(Value::Null | Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(HELD)),
        Some(v) => match v.as_f64().filter(|h| (0.1..=5.0).contains(h)) {
            Some(h) => Ok(Some(h)),
            None => bail!("hold = {}: expected true, false or seconds from 0.1 to 5", v.repr()),
        },
    }
}

/// `sing`'s `open`: None (off) or a number from 0 to 1 (a singer's open mouth).
pub fn open_of(v: Option<&Value>) -> Result<Option<f64>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64().filter(|o| (0.0..=1.0).contains(o)) {
            Some(o) => Ok(Some(o)),
            None => bail!("open = {}: expected a number from 0 to 1", v.repr()),
        },
    }
}

/// How a member sings.
#[derive(Clone, Debug)]
pub struct Sing<'a> {
    /// Which words ([`select_words`]).
    pub lines: Option<&'a Value>,
    pub words: Option<&'a Value>,
    /// The peak weight at full voice (0.5 mouthing, 0.9 singing out).
    pub mouth: f64,
    pub gap_close: f64,
    /// s: a consonant's slice.
    pub consonant: f64,
    /// The rate of the loudness and of the clip; None: the timeline's.
    pub fps: Option<f64>,
    pub voice: &'a str,
    /// Shifts every key (s; a small negative lead reads better on screen).
    pub offset: f64,
    /// s: a vowel sung longer than this is HELD: open soon after its onset until just before its end, its size following the
    /// voice at keys a third of a second apart, a diphthong gliding to its second shape only then. None: a vowel is one key
    /// (two for a diphthong) and a long note's mouth sinks all through the note.
    pub hold: Option<f64>,
    /// The member's `[[stepped]]` windows ([`step_windows`]) for a figure on twos: each word's first open key is brought
    /// forward onto the frame of the pose that holds its onset, the closed key before it to just before.
    pub steps: Option<&'a [&'a Window]>,
    /// [[line, word, t], ...] (from 1): a word's end in place of its `voiced_end` (a held note the analysis ended early).
    pub ends: Option<&'a Value>,
    /// A singer's open mouth: every vowel carries the open morph `a` (at least half of this) and is scaled so its widest
    /// morph is at least this; with `hold`, a held vowel keeps at least this of its size however the voice sinks; every
    /// consonant of a word (not m, b, p) keeps the mouth 0.6 as open.
    pub open: Option<f64>,
    pub frame0: i64,
}

impl Default for Sing<'_> {
    fn default() -> Self {
        Sing {
            lines: None,
            words: None,
            mouth: 0.55,
            gap_close: 0.14,
            consonant: 0.055,
            fps: None,
            voice: "en-gb",
            offset: 0.0,
            hold: None,
            steps: None,
            ends: None,
            open: None,
            frame0: 0,
        }
    }
}

/// The keys of the five vowel morphs, each (clip second, weight) in time order.
pub type Mouth = [Vec<(f64, f64)>; 5];

/// The mouth's keys for the chosen words of a timeline.
pub fn keyframes(timeline: &Value, sing: &Sing) -> Result<Mouth> {
    let words = select_words(timeline, sing.lines, sing.words)?;
    let mut sounds = Vec::with_capacity(words.len());
    for w in &words {
        sounds.push(phonemes(&ipa(w.text, sing.voice)?).iter().map(|p| shapes(p)).collect::<Vec<_>>());
    }
    mouth_of(timeline, &words, &sounds, sing)
}

/// [`keyframes`] of words whose sounds are known.
pub fn mouth_of(timeline: &Value, words: &[Word], sounds: &[Vec<Sound>], sing: &Sing) -> Result<Mouth> {
    let loudness: Vec<f64> = timeline
        .get("vocal_db")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |v| v.iter().map(|x| x.as_f64().unwrap_or(-32.0)).collect());
    let own = timeline.get("fps").map_or(Ok(30.0), float)?;
    let fps = sing.fps.filter(|f| *f != 0.0).unwrap_or(own);
    let ends = ends_of(timeline, sing.ends)?;
    let loud = |t: f64| {
        let Some(last) = loudness.len().checked_sub(1) else { return 1.0 };
        ((loudness[last.min((t * fps).max(0.0) as usize)] + 32.0) / 24.0).min(1.0).max(0.35)
    };
    let sung = |s: &Shape| {
        let Some(open) = sing.open.filter(|_| *s != [0.0; 5]) else { return *s };
        let mut s = *s;
        s[0] = s[0].max(0.5 * open);
        let top = s.iter().copied().fold(0.0, f64::max);
        if top < open { s.map(|v| v * open / top) } else { s }
    };
    let mut keys = Mouth::default();
    let mut shut: Vec<f64> = Vec::new(); // closed keys a stepped opening follows
    let put = |keys: &mut Mouth, t: f64, s: Shape, amp: f64| {
        keys.iter_mut().zip(s).for_each(|(k, v)| k.push((t + sing.offset, v * amp)));
    };
    const CLOSED: Shape = [0.0; 5];
    let mut prev_end = -1.0;
    for (w, sounds) in words.iter().zip(sounds) {
        let t0 = w.start;
        let end = ends.iter().rev().find(|e| e.0 == w.at).map_or(w.end, |e| e.1);
        let t1 = end.max(w.start + 0.08);
        let first = keys[0].len();
        if t0 - prev_end > sing.gap_close {
            put(&mut keys, if prev_end > 0.0 { prev_end + 0.06 } else { t0 - 0.12 }, CLOSED, 0.0);
            put(&mut keys, t0 - 0.05, CLOSED, 0.0);
        }
        let hum = [Sound { shape: [0.5, 0.0, 0.0, 0.0, 0.0], then: None, vowel: true }];
        let sounds = if sounds.is_empty() { &hum[..] } else { sounds };
        let vowels = sounds.iter().filter(|s| s.vowel).count().max(1);
        let consonants = sounds.iter().filter(|s| !s.vowel).count();
        let span = t1 - t0;
        let slice = sing.consonant.min(0.35 * span / consonants.max(1) as f64);
        let left = span - slice * consonants as f64;
        let sum = (vowels - 1) as f64 + 2.2; // the held note goes to the last vowel
        let (mut t, mut vi) = (t0, 0);
        for s in sounds {
            let share = if vi + 1 == vowels { 2.2 } else { 1.0 };
            let d = if s.vowel { left * share / sum } else { slice };
            let amp = sing.mouth * loud(t + d * 0.3);
            let voiced = |t: f64| sing.mouth * sing.open.map_or_else(|| loud(t), |open| open.max(loud(t)));
            let of = |shape: &Shape| if s.vowel { sung(shape) } else { *shape };
            if s.vowel && sing.hold.is_some_and(|h| d > h) {
                let (a, b) = (t + HOLD.0.min(0.25 * d), t + d - HOLD.1.min(0.3 * d));
                let n = rint((b - a) / HOLD.2).max(1.0) as usize;
                for k in 0..=n {
                    let tk = a + (b - a) * k as f64 / n as f64;
                    put(&mut keys, tk, sung(&s.shape), voiced(tk));
                }
                if let Some(then) = &s.then {
                    let tk = t + d - 0.02;
                    put(&mut keys, tk, sung(then), voiced(tk) * 0.9);
                }
            } else if let Some(then) = &s.then {
                put(&mut keys, t + d * 0.25, of(&s.shape), amp);
                put(&mut keys, t + d * 0.75, of(then), amp * 0.9);
            } else if s.vowel {
                put(&mut keys, t + d * 0.35, sung(&s.shape), amp);
            } else if sing.open.is_none() || s.shape == CLOSED {
                put(&mut keys, t + d * 0.5, s.shape, amp * 0.8);
            } else {
                // sung through: a consonant inside a word barely closes it
                put(&mut keys, t + d * 0.5, sung(&s.shape), voiced(t + d * 0.5) * 0.6);
            }
            vi += s.vowel as usize;
            t += d;
        }
        if let Some(windows) = sing.steps {
            on_step(&mut keys, first, t0, windows, fps, sing.frame0, &mut shut);
        }
        prev_end = t1;
    }
    if prev_end > 0.0 {
        put(&mut keys, prev_end + 0.08, CLOSED, 0.0);
    }
    for k in &mut keys {
        k.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        k.dedup_by(|next, last| {
            // near keys are one, but a closed one a step's opening follows stays
            let near = next.0 - last.0 < 1.0 / 60.0 && !(shut.contains(&last.0) && next.0 > last.0 + 1e-9);
            if near {
                *last = (next.0, next.1.max(last.1));
            }
            near
        });
    }
    Ok(keys)
}

/// The words' own ends: (line and word from 0, clip second).
fn ends_of(timeline: &Value, ends: Option<&Value>) -> Result<Vec<((usize, usize), f64)>> {
    let mut out = Vec::new();
    let Some(ends) = ends.filter(|e| truthy(e)) else { return Ok(out) };
    let all = lines_of(timeline)?;
    for e in ends.as_array().into_iter().flatten() {
        let said = e.repr();
        let Some([ln, wd, te]) = e.as_array().map(Vec::as_slice) else { bail!("ends: {said} is not [line, word, t]") };
        let at = |v: &Value| whole(v).and_then(|n| usize::try_from(n - 1).ok());
        let place = at(ln).and_then(|l| Some((l, at(wd)?))).filter(|(l, w)| all.get(*l).is_some_and(|ws| *w < ws.len()));
        let Some((l, w)) = place else {
            bail!("ends: {said}: the timeline has no word {}.{}", ln.repr(), wd.repr());
        };
        let te = te.as_f64().ok_or_else(|| anyhow!("ends: {said}: t is clip seconds"))?;
        if te <= all[l][w].start {
            bail!("ends: {said}: the end is not after the word's start");
        }
        if let Some(next) = all[l].get(w + 1).filter(|n| te > n.start) {
            bail!("ends: {said}: the end is past the start of word {}.{} ({} s)", l + 1, w + 2, g(next.start));
        }
        out.push(((l, w), te));
    }
    Ok(out)
}

/// A word's keys (from `first`) moved for a figure on twos: its first open key (the first at half its widest opening: a
/// vowel, not the breath of an h) onto the frame of the pose that holds its onset `t0`, the smaller openings before it with
/// it, the closed keys before them to half a frame before that frame, their times added to `shut` (so the mouth stays shut
/// up to the step). A word whose onset is in no window is left alone.
fn on_step(
    keys: &mut Mouth,
    first: usize,
    t0: f64,
    windows: &[&Window],
    fps: f64,
    frame0: i64,
    shut: &mut Vec<f64>,
) {
    let f = frame0 + (t0 * fps + 1e-6).floor() as i64;
    let Some(window) = windows.iter().find(|w| w.from <= f && f < w.to) else { return };
    let s = (st::held(window, f) - frame0) as f64 / fps;
    let n = keys[0].len(); // every morph has a key at every time
    let time = |keys: &Mouth, i: usize| keys[0][i].0;
    let size: Vec<f64> = (first..n)
        .map(|i| {
            let t = time(keys, i);
            let same = |j: &usize| time(keys, *j) == t;
            (0..5).map(|m| (first..n).filter(same).map(|j| keys[m][j].1).sum::<f64>()).sum()
        })
        .collect();
    let widest = size.iter().copied().fold(0.0, f64::max);
    if widest <= 0.0 {
        return;
    }
    let open = (first..n).filter(|i| size[i - first] >= 0.5 * widest).map(|i| time(keys, i)).fold(f64::INFINITY, f64::min);
    if open <= s {
        return;
    }
    for i in first..n {
        let t = time(keys, i);
        let to = if t < open - 1e-9 && size[i - first] == 0.0 {
            let to = t.min(s - 0.5 / fps);
            shut.push(to);
            to
        } else if t < open + 1e-9 && t > s {
            s
        } else {
            continue;
        };
        keys.iter_mut().for_each(|k| k[i].0 = to);
    }
}

#[cfg(test)]
mod tests {
    /// The library gives the mouth the sounds the program does. (It leaves small words, `it's`, without their stress mark, which no
    /// mouth shows.)
    #[test]
    fn library_speaks_as_the_program() {
        let words = "kettle ladder umbrella an it's they're cookin' teacher's ma'am salt'n'pepper spoon bread choir vapour eight \
            cinnamon shouldn't hedges button's hmm ooze ahh piñata crêpe voilà jalapeño thumb knee autumn quay lawn uh";
        if super::voice::say("a", "en-us").is_none() {
            return;
        }
        for (i, w) in words.split_whitespace().enumerate() {
            let voice = ["en-us", "en", "en-gb", "ja"][i % 4];
            let said = super::voice::say(w, voice).expect("the library is on this machine");
            let out = std::process::Command::new("espeak-ng").args(["-q", "--ipa=3", "-v", voice, w]).output().unwrap();
            let told = String::from_utf8_lossy(&out.stdout);
            assert_eq!(super::phonemes(&said), super::phonemes(&told), "{w}: {said} {told}");
        }
    }
}

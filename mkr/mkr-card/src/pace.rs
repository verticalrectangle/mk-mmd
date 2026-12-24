//! Work given to the card in submissions short enough for the desktop to draw between them. What each kernel takes is
//! measured; one known to be short runs whole, a longer one, or one not seen yet, in parts.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::cut::{Cut, Part};
use crate::lost;

/// A pass up to this long (ms) runs whole.
const WHOLE: f64 = 8.0;
/// A pass that took up to this long (ms) is cut by what it took and its parts given one after another. To wait for each, as
/// for a longer one or one not seen yet, is to wait for all the renderer gave the card before it too.
const KNOWN: f64 = 200.0;
/// How long a part, or passes recorded together, should take (ms): a frame of the desktop has room for it.
const SHORT: f64 = 6.0;
/// How long a part may take (ms) where a smaller one would take nearly as long: a few pixels of a long loop take what many do.
const LONG: f64 = 70.0;
/// The workgroups of the first part of a kernel not measured yet.
const FIRST: u64 = 8;
/// How many times larger than the last a part may be, however short that was.
const GROWTH: f64 = 8.0;
/// So does one whose text is not ours up to this long: what it took on the last frame says little of this one, but it would have to
/// take a thousand times as long for the driver to end it.
const WHOLE_THEIRS: f64 = 2.0;
/// The parts, at least, of a longer one.
const PARTS: u64 = 8;
/// Passes timed in one submission.
const SPANS: u32 = 256;
/// A pass that takes no more (ms) is timed one time in sixteen: the timing costs as much.
const SLIGHT: f64 = 0.5;

/// What a part of a pass takes: `floor` ms however small it is, and `each` ms more a workgroup, by the last two of
/// different sizes.
#[derive(Default)]
struct Line {
    last: Option<(f64, f64)>,
    floor: f64,
    each: f64,
}

impl Line {
    /// How many workgroups the next part should have, now that one of `n` took `ms`.
    fn next(&mut self, n: u64, ms: f64) -> u64 {
        let (n, ms) = (n as f64, ms.max(1e-6));
        let rate = ms / n;
        match self.last {
            None => {
                self.last = Some((n, ms));
                (self.floor, self.each) = (0.0, rate);
                // nothing to compare it with yet: another size will tell
                return if ms < SHORT { (SHORT / rate).min(n * GROWTH) } else if ms < LONG / 2.0 { 2.0 * n } else { (n / 2.0).max(1.0) } as u64;
            }
            Some((n0, _)) if n0 == n => {
                let off = ms / (self.floor + self.each * n);
                (self.floor, self.each) = (self.floor * off, self.each * off);
            }
            Some((n0, ms0)) => {
                self.each = ((ms - ms0) / (n - n0)).clamp(rate / 50.0, rate);
                self.floor = ms - self.each * n;
            }
        }
        self.last = Some((n, ms));
        let most = (2.0 * self.floor).clamp(SHORT, LONG).max(1.25 * self.floor);
        // parts come in halves of halves, not all even: a little more than twice reaches the next size
        let grown = n * if ms < SHORT { GROWTH } else { 2.5 };
        ((most - self.floor) / self.each).min(grown).max(1.0) as u64
    }
}

/// The device with what its kernels take.
pub struct Card {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Milliseconds a tick of the card's clock is; None where it cannot be read.
    tick: Option<f64>,
    /// Whether steps can be timed too (a clock between passes).
    steps: bool,
    /// The workgroups of every part, whatever they take (0: by what they take).
    fixed: AtomicU64,
    pace: Mutex<Pace>,
    /// Timings the card has written, by their number.
    ready: Arc<Mutex<Vec<u64>>>,
}

/// What a time is of.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Kernel(wgpu::ComputePipeline),
    Step(&'static str),
}

/// What a kernel takes, by how much of it is run: ms a workgroup (a step's pixel) for each doubling of their number, for a
/// few of them cost far more each than many do.
#[derive(Clone)]
struct Cost {
    each: [f32; 40],
    /// Its text is a project's own.
    theirs: bool,
    uses: u32,
}

impl Default for Cost {
    fn default() -> Cost {
        Cost { each: [f32::NAN; 40], theirs: false, uses: 0 }
    }
}

impl Cost {
    fn class(n: u64) -> usize {
        ((u64::BITS - n.leading_zeros()) as usize).min(39)
    }

    /// `n` took `ms`: what is given goes with it, up at once, down by halves.
    fn learn(&mut self, n: u64, ms: f64) {
        let each = (ms / n.max(1) as f64) as f32;
        let known = &mut self.each[Cost::class(n)];
        *known = if known.is_nan() { each } else { each.max(0.5 * (*known + each)) };
    }

    /// What `n` should take (ms), at most: as so many did, or as more did, or by the rate of fewer.
    fn expect(&self, n: u64) -> Option<f64> {
        let at = Cost::class(n);
        let of = |c: usize, n: f64| Some(self.each[c] as f64 * n).filter(|ms| !ms.is_nan());
        of(at, n.max(1) as f64)
            .or_else(|| (at + 1..40).find_map(|c| of(c, (1u64 << c) as f64)))
            .or_else(|| (0..at).rev().find_map(|c| of(c, n as f64)))
    }
}

#[derive(Default)]
struct Pace {
    /// What each kernel and step takes.
    costs: HashMap<Key, Cost>,
    /// Passes cut in parts not yet all timed, by their number: the parts still to come, their workgroups and ms so far.
    cuts: HashMap<u64, (u64, u64, f64)>,
    /// How long the longest submission was, and all of them (ms).
    longest: f64,
    spent: f64,
    free: Vec<Meter>,
    out: HashMap<u64, Meter>,
    count: u64,
}

/// Timestamps round the passes of one submission.
struct Meter {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Each pass's kernel and its workgroups (0: the card's count), each step and its pixels; the cut it is a part of (0:
    /// none).
    spans: Vec<(Key, u64, u64)>,
}

/// Commands being recorded, given to the card a part at a time as they add up.
pub struct Frame {
    enc: wgpu::CommandEncoder,
    label: &'static str,
    meter: Option<Meter>,
    /// What the passes recorded so far should take (ms).
    ms: f64,
    /// What they draw, once there is a pass.
    of: Option<Arc<str>>,
}

impl std::ops::Deref for Frame {
    type Target = wgpu::CommandEncoder;
    fn deref(&self) -> &wgpu::CommandEncoder {
        &self.enc
    }
}

impl std::ops::DerefMut for Frame {
    fn deref_mut(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.enc
    }
}

/// How many workgroups a pass runs: so many, or the `at`th dispatch (three u32: x, y, z) of a buffer a kernel before it
/// wrote (a pass that runs only when the GPU found it needed, its own count or none).
#[derive(Clone, Copy)]
pub enum How<'a> {
    Groups(u32, u32),
    Indirect(&'a wgpu::Buffer, u64),
}

impl Card {
    /// The pace of work on `device`; its kernels are `banded`. MK_CARD_PARTS=N: `in_parts_of(N)`, `whole` not cut at all.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Card {
        let timed = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let steps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let fixed = match std::env::var("MK_CARD_PARTS").as_deref() {
            Ok("whole") => u64::MAX,
            Ok(n) => n.parse().unwrap_or(0),
            Err(_) => 0,
        };
        Card {
            device: device.clone(),
            queue: queue.clone(),
            tick: timed.then(|| queue.get_timestamp_period() as f64 * 1e-6),
            steps,
            fixed: AtomicU64::new(fixed),
            pace: Mutex::default(),
            ready: Arc::default(),
        }
    }

    /// Every pass from here on in parts of `groups` workgroups whatever they take (u64::MAX: whole): what is drawn is the
    /// same, and this is how that is seen.
    pub fn in_parts_of(&self, groups: u64) {
        self.fixed.store(groups, Ordering::Relaxed);
    }

    fn pace(&self) -> MutexGuard<'_, Pace> {
        self.pace.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How long the longest submission timed so far kept the card (ms).
    pub fn longest(&self) -> f64 {
        let mut p = self.pace();
        self.settle(&mut p, 0);
        p.longest
    }

    /// How long all timed so far kept it (ms).
    pub fn spent(&self) -> f64 {
        let mut p = self.pace();
        self.settle(&mut p, 0);
        p.spent
    }

    /// `kernel` is of a text a project wrote: it may take any time at all, and another on every frame.
    pub fn theirs(&self, kernel: &wgpu::ComputePipeline) {
        self.pace().costs.entry(Key::Kernel(kernel.clone())).or_default().theirs = true;
    }

    /// Commands to record.
    pub fn frame(&self, label: &'static str) -> Frame {
        Frame { enc: self.encoder(label), label, meter: None, ms: 0.0, of: None }
    }

    fn encoder(&self, label: &'static str) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// Commands recorded elsewhere given to the card, of what is being drawn (`drawing`).
    pub fn send(&self, enc: wgpu::CommandEncoder) -> wgpu::SubmissionIndex {
        self.give(enc, None, None).0
    }

    /// A step of `pixels` pixels known as `name` begins in `f` (a sample of a picture: some passes that belong together),
    /// until `end`.
    pub fn begin(&self, f: &mut Frame, name: &'static str, pixels: u64) {
        if !self.steps {
            return;
        }
        let key = Key::Step(name);
        let ms = {
            let mut p = self.pace();
            self.settle(&mut p, 0);
            p.costs.get(&key).and_then(|c| c.expect(pixels))
        };
        if f.ms > 0.0 && f.ms + ms.unwrap_or(SHORT) > WHOLE {
            self.flush(f);
        }
        f.of.get_or_insert_with(lost::recording);
        let m = f.meter.get_or_insert_with(|| self.free_meter());
        let at = 2 * m.spans.len() as u32;
        m.spans.push((key, pixels, 0));
        f.enc.write_timestamp(&m.set, at);
        f.ms += ms.unwrap_or(SHORT);
    }

    /// The step begun last in `f` ends, and what `f` holds goes to the card once it is enough, or the step's time was not
    /// known yet.
    pub fn end(&self, f: &mut Frame) {
        match &f.meter {
            Some(m) if self.steps => {
                f.enc.write_timestamp(&m.set, 2 * m.spans.len() as u32 - 1);
                self.breathe(f);
            }
            _ => {
                self.flush(f);
            }
        }
    }

    /// `f` given to the card.
    pub fn submit(&self, f: Frame) -> wgpu::SubmissionIndex {
        let Frame { enc, meter, of, .. } = f;
        self.give(enc, meter, of).0
    }

    /// What `f` holds given to the card, and the rest of it recorded anew.
    pub fn flush(&self, f: &mut Frame) -> wgpu::SubmissionIndex {
        self.pass_on(f).0
    }

    fn pass_on(&self, f: &mut Frame) -> (wgpu::SubmissionIndex, u64) {
        f.ms = 0.0;
        self.give(std::mem::replace(&mut f.enc, self.encoder(f.label)), f.meter.take(), f.of.take())
    }

    /// Commands given to the card, `meter` timing them: their index, and the number their timing is known by.
    fn give(&self, mut enc: wgpu::CommandEncoder, meter: Option<Meter>, of: Option<Arc<str>>) -> (wgpu::SubmissionIndex, u64) {
        if let Some(m) = &meter {
            let n = 2 * m.spans.len() as u32;
            enc.resolve_query_set(&m.set, 0..n, &m.resolve, 0);
            enc.copy_buffer_to_buffer(&m.resolve, 0, &m.read, 0, 8 * n as u64);
        }
        let number = lost::given(of.unwrap_or_else(lost::recording));
        let commands = enc.finish();
        commands.on_submitted_work_done(move || lost::done(number));
        let index = self.queue.submit([commands]);
        let mut timing = 0;
        if let Some(m) = meter {
            let mut p = self.pace();
            p.count += 1;
            timing = p.count;
            let ready = self.ready.clone();
            m.read.slice(..16 * m.spans.len() as u64).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    ready.lock().unwrap_or_else(PoisonError::into_inner).push(timing);
                }
            });
            p.out.insert(timing, m);
        }
        (index, timing)
    }

    /// What the card has timed since taken into the kernels' rates; how long the passes of the timing `of` took (ms), if
    /// it is among them.
    fn settle(&self, p: &mut Pace, of: u64) -> Option<f64> {
        let ready = std::mem::take(&mut *self.ready.lock().unwrap_or_else(PoisonError::into_inner));
        let mut took = None;
        for id in ready {
            let Some(mut m) = p.out.remove(&id) else { continue };
            if let Ok(view) = m.read.slice(..16 * m.spans.len() as u64).get_mapped_range() {
                let mut all = 0.0;
                for ((key, groups, cut), t) in m.spans.drain(..).zip(view.chunks_exact(16)) {
                    let at = |i: usize| u64::from_le_bytes(t[i..i + 8].try_into().unwrap());
                    let ms = at(8).saturating_sub(at(0)) as f64 * self.tick.unwrap_or(0.0);
                    all += ms;
                    let cost = p.costs.entry(key).or_default();
                    cost.learn(groups, ms);
                    if let Some(c) = p.cuts.get_mut(&cut) {
                        *c = (c.0.saturating_sub(1), c.1 + groups, c.2 + ms);
                        if c.0 == 0 {
                            cost.learn(c.1, c.2);
                            p.cuts.remove(&cut);
                        }
                    }
                }
                p.longest = p.longest.max(all);
                p.spent += all;
                if id == of {
                    took = Some(all);
                }
            }
            m.spans.clear();
            m.read.unmap();
            p.free.push(m);
        }
        took
    }

    /// One dispatch of `kernel` as `how` says with the buffers of `bind`, in parts where it takes long.
    pub fn dispatch(&self, f: &mut Frame, kernel: &wgpu::ComputePipeline, bind: &wgpu::BindGroup, how: How) {
        let n = if let How::Groups(x, y) = how { x as u64 * y as u64 } else { 0 };
        let (expected, theirs, timed) = {
            let mut p = self.pace();
            self.settle(&mut p, 0);
            let cost = p.costs.entry(Key::Kernel(kernel.clone())).or_default();
            cost.uses = cost.uses.wrapping_add(1);
            let ms = cost.expect(n);
            // one known to be nothing much is timed now and then
            (ms, cost.theirs, ms.is_none_or(|ms| ms > SLIGHT) || cost.uses.is_multiple_of(16))
        };
        f.of.get_or_insert_with(lost::recording);
        let How::Groups(x, y) = how else {
            // its count is the card's own to know: it cannot be cut, only kept apart
            let ms = expected.unwrap_or(0.0);
            if f.ms > 0.0 && f.ms + ms > WHOLE {
                self.flush(f);
            }
            self.record(f, kernel, bind, timed.then_some((0, 0)), |pass| {
                if let How::Indirect(args, at) = how {
                    pass.dispatch_workgroups_indirect(args, 12 * at);
                }
            });
            f.ms += ms;
            self.breathe(f);
            return;
        };
        if n == 0 {
            return;
        }
        let fixed = self.fixed.load(Ordering::Relaxed);
        if fixed > 0 {
            let mut cut = Cut::new(x, y);
            while let Some(part) = cut.next(fixed) {
                self.part(f, kernel, bind, part, 0);
            }
            return;
        }
        match expected {
            Some(ms) if ms <= if theirs { WHOLE_THEIRS } else { WHOLE } => {
                if f.ms > 0.0 && f.ms + ms > WHOLE {
                    self.flush(f);
                }
                self.record(f, kernel, bind, timed.then_some((n, 0)), |pass| pass.dispatch_workgroups(x, y, 1));
                f.ms += ms;
                self.breathe(f);
            }
            Some(ms) if ms <= KNOWN && self.tick.is_some() => {
                self.flush(f);
                let parts = ((ms / SHORT).ceil() as u64).max(if theirs { PARTS } else { 2 });
                let mut cut = Cut::new(x, y);
                let parts: Vec<Part> = std::iter::from_fn(|| cut.next((3 * n).div_ceil(2 * parts))).collect();      // rows do not halve evenly
                let number = {
                    let mut p = self.pace();
                    p.count += 1;
                    let number = p.count;
                    p.cuts.insert(number, (parts.len() as u64, 0, 0.0));
                    number
                };
                for part in parts {
                    self.part(f, kernel, bind, part, number);
                }
            }
            _ if self.tick.is_none() && !theirs => {
                self.record(f, kernel, bind, timed.then_some((n, 0)), |pass| pass.dispatch_workgroups(x, y, 1));
                self.flush(f);
            }
            _ => self.parts(f, kernel, bind, (x, y), expected),
        }
    }

    /// Give `f` to the card once it holds enough.
    fn breathe(&self, f: &mut Frame) {
        if f.ms >= SHORT || f.meter.as_ref().is_some_and(|m| m.spans.len() as u32 == SPANS) {
            self.flush(f);
        }
    }

    /// A pass of `kernel` over `x` by `y` workgroups, each part waited for and the next made by what it took.
    fn parts(&self, f: &mut Frame, kernel: &wgpu::ComputePipeline, bind: &wgpu::BindGroup, (x, y): (u32, u32), expected: Option<f64>) {
        let mut cut = Cut::new(x, y);
        let all = x as u64 * y as u64;
        let before = self.flush(f);
        if self.tick.is_none() {
            self.wait(before);
        }
        let mut n = expected.map_or(FIRST, |ms| ((SHORT / ms.max(1e-9) * all as f64) as u64).min(all / PARTS));
        let mut total = 0.0;
        let mut line = Line::default();
        while let Some(part) = cut.next(n) {
            let began = std::time::Instant::now();
            let (index, timing) = self.part(f, kernel, bind, part, 0);
            self.wait(index);
            // the clock on the wall where the card's own cannot be read
            let wall = began.elapsed().as_secs_f64() * 1e3;
            let ms = self.settle(&mut self.pace(), timing).unwrap_or(wall);
            total += ms;
            n = line.next(part.count(), ms);
        }
        self.pace().costs.entry(Key::Kernel(kernel.clone())).or_default().learn(all, total);
    }

    fn part(&self, f: &mut Frame, kernel: &wgpu::ComputePipeline, bind: &wgpu::BindGroup, part: Part, cut: u64)
            -> (wgpu::SubmissionIndex, u64) {
        f.of.get_or_insert_with(lost::recording);
        self.record(f, kernel, bind, Some((part.count(), cut)), |pass| {
            let (x, y) = part.groups();
            pass.set_immediates(0, bytemuck::bytes_of(&part.place()));
            pass.dispatch_workgroups(x, y, 1);
        });
        self.pass_on(f)
    }

    fn wait(&self, index: wgpu::SubmissionIndex) {
        // a card lost here has ended the run (lost)
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).ok();
    }

    /// One pass of `kernel`, timed where it says so: its workgroups and the cut it is a part of.
    fn record(&self, f: &mut Frame, kernel: &wgpu::ComputePipeline, bind: &wgpu::BindGroup, timed: Option<(u64, u64)>,
              run: impl FnOnce(&mut wgpu::ComputePass)) {
        let timed = timed.filter(|_| self.tick.is_some());
        if timed.is_some() && f.meter.is_none() {
            f.meter = Some(self.free_meter());
        }
        let writes = f.meter.as_mut().zip(timed).map(|(m, (groups, cut))| {
            let at = 2 * m.spans.len() as u32;
            m.spans.push((Key::Kernel(kernel.clone()), groups, cut));
            wgpu::ComputePassTimestampWrites { query_set: &m.set, beginning_of_pass_write_index: Some(at), end_of_pass_write_index: Some(at + 1) }
        });
        let mut pass = f.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: writes });
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, bind, &[]);
        pass.set_immediates(0, &[0; 12]);
        run(&mut pass);
    }

    fn free_meter(&self) -> Meter {
        let free = self.pace().free.pop();
        free.unwrap_or_else(|| self.meter())
    }

    fn meter(&self) -> Meter {
        let bytes = 16 * SPANS as u64;
        let buffer = |usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("timings"), size: bytes, usage, mapped_at_creation: false });
        Meter {
            set: self.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("timings"), ty: wgpu::QueryType::Timestamp, count: 2 * SPANS }),
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            spans: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_workgroups_say_little_of_what_many_take() {
        let mut c = Cost::default();
        assert_eq!(c.expect(100), None);
        c.learn(1, 0.3);
        assert!((c.expect(8000).unwrap() - 2400.0).abs() < 1.0);
        c.learn(8000, 2.0);
        assert!((c.expect(8000).unwrap() - 2.0).abs() < 1e-3 && (c.expect(1).unwrap() - 0.3).abs() < 1e-3);
        assert!(c.expect(500).unwrap() < 2.1);
        c.learn(8000, 40.0);
        assert!((c.expect(8000).unwrap() - 40.0).abs() < 1e-2);
    }

    /// A pass of 120 by 68 workgroups on a card that takes `ms(n)` for `n` of them: its parts, the longest and all (ms).
    fn run(ms: impl Fn(u64) -> f64) -> (usize, f64, f64) {
        let (mut line, mut n, mut cut) = (Line::default(), FIRST, Cut::new(120, 68));
        let (mut parts, mut longest, mut total) = (0, 0f64, 0.0);
        while let Some(part) = cut.next(n) {
            let took = ms(part.count());
            (parts, longest, total) = (parts + 1, longest.max(took), total + took);
            n = line.next(part.count(), took);
        }
        (parts, longest, total)
    }

    #[test]
    fn parts_are_short_and_few() {
        // so much a workgroup, 4 s in all
        let (parts, longest, _) = run(|n| 0.5 * n as f64);
        assert!(longest <= 2.0 * SHORT && parts < 1600, "{parts} {longest}");
        // a light pass seen for the first time
        let (parts, longest, _) = run(|n| 0.0001 * n as f64);
        assert!(longest < SHORT && parts < 14, "{parts} {longest}");
        // a long loop: a few workgroups take what a hundred take side by side
        for floor in [9.0, 40.0, 70.0] {
            let (_, longest, total) = run(|n| floor * (n as f64 / 100.0).max(1.0));
            assert!(longest < 100.0 && total < 3.0 * floor * 81.6, "{floor}: {longest} {total}");
        }
    }
}

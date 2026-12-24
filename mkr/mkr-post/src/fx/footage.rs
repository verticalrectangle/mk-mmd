//! footage: the figure as a sticker over a video clip (framefx.FrameFx._footage; footage works out
//! the clip's frame, its fit and the figure's map). The clip's frame comes decoded and fitted by Python (OpenCV, as the
//! CPU path reads it: Input::Rgb); a cover fills the picture, a contained one is laid on its back (a colour, or the
//! picture as it reaches the op); the figure is pasted over it with its edge and shadow (fx/figure.rs), worked out over
//! the box they reach (the figure's support from its layer's Cover), and the whole mixed in by the strength.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;

use super::collage::{self, Dyed, Prints};
use super::figure::{self, Cutout, Edge, Shadow};
use super::mandala::Back;
use super::plane::Area;
use super::{Ctx, Decoded, Drawn, Effect, Input};

/// The clip's frame as footage.fitted leaves it: rgb24 bytes of `size` (w, h) in the file at `path`, removed once
/// read unless `keep` (a frame the run's outputs share: footage.Kept, removed by mk post).
#[derive(Debug, Clone, Deserialize)]
pub struct Clip {
    /// The file of its rgb24 bytes; empty where `made`.
    pub path: String,
    pub size: [u32; 2],
    #[serde(default)]
    pub keep: bool,
    /// Who makes the bytes once they are read: a film's frames are planned long before, and all of them at once are too
    /// much for the memory.
    #[serde(skip)]
    pub made: Option<Made>,
}

impl Clip {
    pub(super) fn input(&self) -> Input {
        match &self.made {
            Some(by) => Input::Made { by: by.clone(), size: self.size },
            None => Input::Rgb { path: self.path.clone(), size: self.size, keep: self.keep },
        }
    }
}

/// Makes a picture's rgb24 bytes when they are read. Its `Debug` text names all they depend on (what of a video stays is
/// known by it).
pub trait Make: std::fmt::Debug + Send + Sync {
    fn rgb(&self) -> Result<Vec<u8>>;
    /// They will be asked for soon.
    fn want(&self);
}

/// Equal to itself and its clones alone.
#[derive(Clone)]
pub struct Made(pub Arc<dyn Make>);

impl std::fmt::Debug for Made {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl PartialEq for Made {
    fn eq(&self, o: &Made) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }
}

impl Eq for Made {}

impl std::hash::Hash for Made {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        Arc::as_ptr(&self.0).cast::<()>().hash(h);
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Footage {
    /// The clip's frame fitted: the whole picture (cover) or `size` of it at `at` (contain).
    pub clip: Clip,
    #[serde(default)]
    pub at: [u32; 2],
    /// Round a contained clip.
    pub back: Back,
    pub figure: Cutout,
    pub fill: Dyed,
    #[serde(default)]
    pub edge: Option<Edge>,
    #[serde(default)]
    pub shadow: Option<Shadow>,
    pub strength: f64,
}

impl Effect for Footage {
    fn inputs(&self) -> Vec<Input> {
        let mut v = vec![self.clip.input()];
        v.extend(self.figure.inputs());
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        cx.mark("footage start");
        let clip = cx.upload(&self.clip.input(), &files[0]);
        let [vw, vh] = self.clip.size;
        if (vw, vh) == (w, h) {
            figure::unpack(cx, &clip, &dst, w, h);
        } else {
            collage::back(cx, &dst, &self.back);
            figure::blit(cx, &clip, (vw, vh), &dst, (w, h), self.at);
        }
        cx.mark("footage clip");
        // the figure over the box it, its ring and its shadow reach; none of it: nothing laid
        let reach = figure::paste_reach(self.edge.as_ref(), self.shadow.as_ref());
        let print = if let Dyed::Print(s) = &self.fill { Some(s) } else { None };
        let at = match figure::support(cx, &self.figure, &files[1]) {
            Some(None) => None,
            _ if print.is_some() => Some(Area::whole(w, h)),
            Some(Some([x0, y0, x1, y1])) => Some(Area::of((w, h), [x0.saturating_sub(reach), y0.saturating_sub(reach),
                                                                   (x1 + reach).min(w), (y1 + reach).min(h)])),
            None => Some(Area::whole(w, h)),
        };
        if let Some(at) = at {
            let cov = cx.scratch("figure.cov", at.bytes());
            let rgb = cx.scratch("figure.rgb", at.bytes4());
            let plates = print.map(|s| Prints::default().of(cx, 0, &self.figure, &files[1..], &s.bands)).transpose()?;
            let flat = match &self.fill {
                Dyed::Picture => None,
                Dyed::Flat(c) => Some(*c),
                Dyed::Print(s) => s.inks.get(1).copied(),
            };
            figure::cut_box(cx, &self.figure, &files[1..], &at, &cov, flat.is_none().then_some(&rgb));
            figure::paste_figure(cx, &dst, &at, &cov, &rgb, flat, self.edge.as_ref(), self.shadow.as_ref());
            if let (Some(s), Some(plates)) = (print, plates) {
                collage::printed(cx, &dst, &cov, plates, s)?;
            }
        }
        if self.strength < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.strength);
        }
        Ok(Drawn::Dst)
    }
}

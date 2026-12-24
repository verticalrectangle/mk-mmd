//! Sheets: models in the same views at one scale, with their numbers under them.

use super::{Camera, Frame, Model, SIDED, measure, region_axis, region_mask, render, scene_colours, view_dirs, view_label, views};
use crate::picture::label;
use anyhow::{Result, bail};
use glam::{DVec2, DVec3};
use image::{GrayImage, Luma, Rgb, RgbImage, imageops};
use mk_base::text::draw::Type;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

/// The strip above each cell (px).
const LABEL_H: u32 = 20;

#[derive(Clone, Copy, Debug)]
pub struct SheetOptions<'a> {
    pub region: &'a str,
    pub side: char,
    /// Empty: the region's own.
    pub views: &'a [&'a str],
    /// Empty: at rest.
    pub poses: &'a [&'a str],
    /// A cell's side (px).
    pub size: u32,
    pub ss: u32,
}

impl Default for SheetOptions<'_> {
    fn default() -> Self {
        SheetOptions { region: "body", side: 'L', views: &[], poses: &[], size: 360, ss: 2 }
    }
}

pub struct Sheet {
    pub picture: RgbImage,
    /// Each cell's box and camera, the scale, and the numbers.
    pub layout: Value,
    /// White where a model covers the picture: what `trace` takes the outline from.
    pub cover: GrayImage,
}

/// A model in every pose, and what holds it.
struct Posed {
    shapes: Vec<(Vec<DVec3>, Vec<DVec3>)>,
    lo: DVec3,
    hi: DVec3,
    mask: Vec<bool>,
}

fn posed(m: &Model, o: &SheetOptions, poses: &[&str]) -> Result<Posed> {
    let mask = region_mask(m, o.region, o.side)?;
    let shapes = poses.iter().map(|p| m.deform(Some(p), &[])).collect::<Result<Vec<_>>>()?;
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for (v, _) in shapes.iter().flat_map(|s| s.0.iter().zip(&mask)).filter(|(_, on)| **on) {
        (lo, hi) = (lo.min(*v), hi.max(*v));
    }
    if lo.x > hi.x {
        bail!("{}: nothing to draw in the {} region", m.label, o.region);
    }
    Ok(Posed { shapes, lo, hi, mask })
}

/// `models` in the region's views, a row for every pose of every model, all at the largest one's scale; whole bodies stand on
/// one floor line.
pub fn sheet(models: &[Model], o: &SheetOptions) -> Result<Sheet> {
    let own = views(o.region);
    let names = if o.views.is_empty() { &own[..] } else { o.views };
    let poses = if o.poses.is_empty() { &["rest"][..] } else { o.poses };
    let size = o.size;
    let body = o.region == "body";
    let mut dirs = Vec::with_capacity(models.len());
    for m in models {
        let all = view_dirs(m, o.region, o.side)?;
        let mut mine = Vec::with_capacity(names.len());
        for v in names {
            let Some(d) = all.iter().find(|d| d.0 == *v) else {
                let known: Vec<_> = all.iter().map(|d| d.0).collect();
                bail!("no view '{v}' for the {} region; views: {}", o.region, known.join(", "));
            };
            mine.push(*d);
        }
        dirs.push(mine);
    }
    let frames: Vec<Posed> = models.par_iter().map(|m| posed(m, o, poses)).collect::<Result<_>>()?;
    let half = |f: &Posed| {
        let d = f.hi - f.lo;
        if body { (0.5 * f.hi.z + 0.02).max(0.5 * d.truncate().length()) } else { 0.5 * d.length() }
    };
    let half = 1.04 * frames.iter().map(half).fold(0.0, f64::max);

    let cells: Vec<(usize, usize, usize)> = (0..poses.len())
        .flat_map(|p| (0..models.len()).flat_map(move |m| (0..names.len()).map(move |v| (p, m, v))))
        .collect();
    let camera = |m: usize, v: usize| {
        let f = &frames[m];
        let mut centre = 0.5 * (f.lo + f.hi);
        if body {
            centre.z = half - 0.02;
        }
        Camera::new(centre, dirs[m][v].1, dirs[m][v].2, half)
    };
    let scenes: Vec<_> = models.iter().map(scene_colours).collect();
    let drawn: Vec<(RgbImage, Vec<bool>)> = cells
        .par_iter()
        .map(|&(p, m, v)| {
            let (cam, f, (verts, normals)) = (camera(m, v), &frames[m], &frames[m].shapes[p]);
            let depth = (!body).then(|| {
                let z = verts.iter().zip(&f.mask).filter(|(_, on)| **on).map(|(v, _)| (*v - cam.centre).dot(cam.towards));
                let (lo, hi) = z.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), z| (lo.min(z), hi.max(z)));
                [lo - 0.35 * half, hi + 0.35 * half]
            });
            render(verts, normals, &scenes[m].0, &scenes[m].1, &cam, Frame { size, ss: o.ss, outline: true, depth })
        })
        .collect();
    let numbers: Vec<Vec<(String, f64)>> =
        models.par_iter().map(|m| Ok(measure(m, o.region, o.side, None)?.0)).collect::<Result<_>>()?;
    let mut keys: Vec<&str> = Vec::new();
    for (k, _) in numbers.iter().flatten() {
        if !keys.contains(&k.as_str()) {
            keys.push(k);
        }
    }

    const NAME_W: u32 = 190;
    const VALUE_W: u32 = 96;
    const LINE_H: u32 = 17;
    let cols = names.len() as u32;
    let rows = (poses.len() * models.len()) as u32;
    let width = (cols * size).max(NAME_W + VALUE_W * models.len() as u32 + 16);
    let table = if keys.is_empty() { 0 } else { (keys.len() as u32 + 2) * LINE_H + 10 };
    let grid = rows * (size + LABEL_H);
    let mut picture = RgbImage::from_pixel(width, grid + table, Rgb([255; 3]));
    let mut cover = GrayImage::new(width, grid + table);
    let font = Type::label(13.0);
    let mut list = Vec::with_capacity(cells.len());
    for (i, (&(p, m, v), (im, mask))) in cells.iter().zip(&drawn).enumerate() {
        let (x, y) = (i as u32 % cols * size, i as u32 / cols * (size + LABEL_H));
        imageops::replace(&mut picture, im, x.into(), (y + LABEL_H).into());
        for (j, _) in mask.iter().enumerate().filter(|(_, on)| **on) {
            cover.put_pixel(x + j as u32 % size, y + LABEL_H + j as u32 / size, Luma([255]));
        }
        let mut words = Vec::with_capacity(3);
        words.extend((models.len() > 1).then_some(models[m].label.as_str()));
        words.extend((poses.len() > 1).then_some(poses[p]));
        words.push(view_label(names[v], o.side));
        let text = words.join(" · ");
        label(&mut picture, &font, [x + 5, y + 3], &text, [0; 3]);
        let cam = camera(m, v);
        let (origin, axis) = region_axis(&models[m], o.region, o.side)?;
        list.push(json!({
            "label": text, "model": models[m].label, "pose": poses[p], "view": names[v], "box": [x, y + LABEL_H, size, size],
            "centre": cam.centre.to_array(), "right": cam.right.to_array(), "up": cam.up.to_array(),
            "towards": cam.towards.to_array(), "origin": origin.to_array(), "axis": axis.to_array(),
        }));
    }
    if !keys.is_empty() {
        let top = grid + 8;
        let title = if SIDED.contains(&o.region) { format!("{} ({})", o.region, o.side) } else { o.region.to_owned() };
        label(&mut picture, &font, [8, top], &title, [0; 3]);
        for (m, x) in models.iter().zip((NAME_W..).step_by(VALUE_W as usize)) {
            label(&mut picture, &font, [x, top], &m.label.chars().take(14).collect::<String>(), [0; 3]);
        }
        for (k, y) in keys.iter().zip((top + LINE_H..).step_by(LINE_H as usize)) {
            label(&mut picture, &font, [8, y], &k.replace("_ratio", ""), [60; 3]);
            for (nums, x) in numbers.iter().zip((NAME_W..).step_by(VALUE_W as usize)) {
                if let Some((_, v)) = nums.iter().find(|n| n.0 == *k) {
                    let text = if k.ends_with("_ratio") { format!("{v:.2}") } else { format!("{v:.1} mm") };
                    label(&mut picture, &font, [x, y], &text, [0; 3]);
                }
            }
        }
    }
    let table: Map<String, Value> = (models.iter().zip(&numbers))
        .map(|(m, n)| (m.label.clone(), Value::Object(n.iter().map(|(k, v)| (k.clone(), json!(v))).collect())))
        .collect();
    let layout = json!({
        "version": 1, "region": o.region, "side": o.side.to_string(), "size": size, "label_h": LABEL_H, "bg": super::BG,
        "half": half, "px_per_m": f64::from(size) / (2.0 * half), "cells": list, "numbers": table,
    });
    Ok(Sheet { picture, layout, cover })
}

/// A place on a sheet and the cell it is in.
pub(super) fn in_box(cell: &Value, p: DVec2) -> bool {
    let b = |i: usize| cell["box"][i].as_f64().unwrap_or(0.0);
    p.x >= b(0) && p.x < b(0) + b(2) && p.y >= b(1) && p.y < b(1) + b(3)
}

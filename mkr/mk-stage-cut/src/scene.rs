//! scene: an empty scene with the project's fps, frame range (pre-roll included) and render size. The scene's custom
//! property `mk_frame0` is the frame of clip second 0 (what runs on clip time reads it). Grade A.

use anyhow::Result;
use mk_ctx::{Ctx, Report};
use serde_json::json;

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    ctx.sc.clear()?;
    let sc = &mut ctx.sc;
    let size = ctx.project.outputs.first().map(|o| o.size);
    let info = sc.edit_info();
    (info.fps, info.fps_base) = (ctx.fps.round_ties_even() as i32, 1.0);
    (info.frame_start, info.frame_end) = (ctx.start as i32, ctx.end as i32);
    info.markers.clear();
    let render = &mut info.render.0;
    render.set("fps", i64::from(info.fps));
    render.set("fps_base", 1.0);
    if let Some([w, h]) = size {
        render.set("resolution_x", i64::from(w));
        render.set("resolution_y", i64::from(h));
    }
    render.set("resolution_percentage", 100i64);
    render.set("engine", "BLENDER_EEVEE_NEXT");
    let units = &mut info.unit_settings.0;
    units.set("system", "METRIC");
    for (unit, of) in [("length_unit", "METERS"), ("mass_unit", "KILOGRAMS"), ("time_unit", "SECONDS"), ("temperature_unit", "KELVIN")] {
        units.set(unit, of);
    }
    sc.set_setting("[\"mk_frame0\"]", ctx.frame0)?;
    let report = json!({"frames": [ctx.start, ctx.end], "frame0": ctx.frame0, "fps": ctx.fps});
    Ok(report.as_object().cloned().unwrap_or_default())
}

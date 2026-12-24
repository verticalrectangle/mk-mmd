//! The page's own files, in the program: `web/` beside this crate's `src/`.

/// Each file's name in `web/` and what it holds.
pub const FILES: &[(&str, &[u8])] = &[
    ("export.css", include_bytes!("../../web/export.css")),
    ("export.html", include_bytes!("../../web/export.html")),
    ("index.html", include_bytes!("../../web/index.html")),
    ("js/api.js", include_bytes!("../../web/js/api.js")),
    ("js/api_static.js", include_bytes!("../../web/js/api_static.js")),
    ("js/app.js", include_bytes!("../../web/js/app.js")),
    ("js/brief.js", include_bytes!("../../web/js/brief.js")),
    ("js/checks.js", include_bytes!("../../web/js/checks.js")),
    ("js/draw.js", include_bytes!("../../web/js/draw.js")),
    ("js/export.js", include_bytes!("../../web/js/export.js")),
    ("js/md.js", include_bytes!("../../web/js/md.js")),
    ("js/music.js", include_bytes!("../../web/js/music.js")),
    ("js/project.js", include_bytes!("../../web/js/project.js")),
    ("js/review.js", include_bytes!("../../web/js/review.js")),
    ("js/scene/draft.js", include_bytes!("../../web/js/scene/draft.js")),
    ("js/scene/draw.js", include_bytes!("../../web/js/scene/draw.js")),
    ("js/scene/scene.js", include_bytes!("../../web/js/scene/scene.js")),
    ("js/scene/shotcam.js", include_bytes!("../../web/js/scene/shotcam.js")),
    ("js/ui.js", include_bytes!("../../web/js/ui.js")),
    ("js/viewer/camera.js", include_bytes!("../../web/js/viewer/camera.js")),
    ("js/viewer/glb.js", include_bytes!("../../web/js/viewer/glb.js")),
    ("js/viewer/math.js", include_bytes!("../../web/js/viewer/math.js")),
    ("js/viewer/render.js", include_bytes!("../../web/js/viewer/render.js")),
    ("js/viewer/viewer.js", include_bytes!("../../web/js/viewer/viewer.js")),
    ("site.css", include_bytes!("../../web/site.css")),
];

pub fn file(name: &str) -> Option<&'static [u8]> {
    FILES.iter().find(|f| f.0 == name).map(|f| f.1)
}

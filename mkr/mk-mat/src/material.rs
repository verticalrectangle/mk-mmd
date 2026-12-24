//! A material, a world and a light as the bake and the scene file hold them.
use std::cell::RefCell;
use std::ops::Deref;

use serde_json::{Map, Value, json};

use crate::defaults::{LIGHT_AREA, LIGHT_POINT, LIGHT_SPOT, LIGHT_SUN, MATERIAL, WORLD};
use crate::graph::{Driver, Tree, Val};

/// Settings over a table of defaults.
#[derive(Clone, Debug, Default)]
struct Over(Vec<(&'static str, Val)>);

impl Over {
    fn set(&mut self, table: &'static [(&'static str, Val)], what: &str, name: &str, v: Val) {
        let Some((key, old)) = table.iter().find(|p| p.0 == name) else { panic!("a {what} has no setting {name:?}") };
        let v = match (v, old) {
            (Val::I(i), Val::F(_)) => Val::F(i as f32),
            (v, _) => v,
        };
        match self.0.iter_mut().find(|p| p.0 == *key) {
            Some(p) => p.1 = v,
            None => self.0.push((key, v)),
        }
    }

    fn json(&self, table: &'static [(&'static str, Val)]) -> Map<String, Value> {
        let get = |k: &str, d: &Val| self.0.iter().find(|p| p.0 == k).map_or(d.json(), |p| p.1.json());
        table.iter().map(|(k, d)| (k.to_string(), get(k, d))).collect()
    }
}

/// A material being made. Its node tree's builder methods are its own.
pub struct Mat {
    pub name: String,
    settings: RefCell<Over>,
    tree: Tree,
}

impl Deref for Mat {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}

impl Mat {
    /// A material with an empty node tree.
    pub fn new(name: &str) -> Mat {
        Mat { name: name.to_owned(), settings: RefCell::default(), tree: Tree::new() }
    }

    /// A material as Blender hands it out with nodes on: a Principled BSDF on its output. Returns the shader node too
    /// by [`Tree::first`].
    pub fn with_default_nodes(name: &str) -> Mat {
        let m = Mat::new(name);
        let shader = m.node("ShaderNodeBsdfPrincipled");
        m.node("ShaderNodeOutputMaterial").set("Surface", shader);
        m
    }

    /// Set one of the material's own settings.
    pub fn setting(&self, name: &str, v: impl Into<Val>) -> &Mat {
        let mut s = self.settings.borrow_mut();
        let mut set = |n: &str, v: Val| s.set(MATERIAL, "material", n, v);
        let v = v.into();
        match (name, &v) {
            // two names of one setting each, as Blender keeps them
            ("surface_render_method", Val::S(m)) => {
                set("blend_method", if m == "BLENDED" { "BLEND" } else { "HASHED" }.into());
            }
            ("blend_method", Val::S(m)) => {
                set("surface_render_method", if m == "BLEND" { "BLENDED" } else { "DITHERED" }.into());
            }
            ("use_transparent_shadow", Val::B(on)) => {
                set("shadow_method", if *on { "HASHED" } else { "OPAQUE" }.into());
            }
            ("show_transparent_back", _) => set("use_transparency_overlap", v.clone()),
            ("use_transparency_overlap", _) => set("show_transparent_back", v.clone()),
            _ => {}
        }
        set(name, v);
        drop(s);
        self
    }

    /// The colour a viewport without materials draws it in.
    pub fn viewport(&self, [r, g, b]: [f64; 3]) -> &Mat {
        self.setting("diffuse_color", [r, g, b, 1.0])
    }

    pub fn done(self) -> Material {
        Material {
            settings: self.settings.into_inner().json(MATERIAL),
            images: self.tree.images(),
            drivers: self.tree.drivers(),
            tree: self.tree.json(),
            name: self.name,
        }
    }
}

/// A finished material.
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub settings: Map<String, Value>,
    pub tree: Value,
    /// The images its tree names.
    pub images: Vec<String>,
    /// The drivers on its tree.
    pub drivers: Vec<Driver>,
}

impl Material {
    /// The record of `materials` in the bake.
    pub fn json(&self) -> Value {
        json!({"settings": self.settings, "tree": self.tree, "anim": [], "keyed": [], "receives_shadow": true})
    }
}

/// A world being made: its settings and its node tree.
pub struct World {
    pub name: String,
    settings: RefCell<Over>,
    tree: Tree,
}

impl Deref for World {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}

impl World {
    /// A world with an empty node tree.
    pub fn new(name: &str) -> World {
        World { name: name.to_owned(), settings: RefCell::default(), tree: Tree::new() }
    }

    pub fn with_default_nodes(name: &str) -> World {
        let w = World::new(name);
        let shader = w.node("ShaderNodeBackground").set("Color", [0.05087608844041824; 3]);
        w.node("ShaderNodeOutputWorld").set("Surface", shader);
        w
    }

    pub fn setting(&self, name: &str, v: impl Into<Val>) -> &World {
        self.settings.borrow_mut().set(WORLD, "world", name, v.into());
        self
    }

    /// The scene file's record of the world, `custom` being its own properties (none here); `groups` are the node groups
    /// its tree shows, by name.
    pub fn json(&self, groups: &[&crate::graph::Group]) -> Value {
        let mut props = self.settings.borrow().json(WORLD);
        props.insert("name".into(), self.name.clone().into());
        let groups: Map<String, Value> = groups
            .iter()
            .map(|g| {
                let mut v = g.json();
                v.as_object_mut().unwrap().remove("keyed");
                (g.name.clone(), v)
            })
            .collect();
        json!({
            "name": self.name, "use_nodes": true, "color": props["color"], "props": props, "tree": self.tree.json(),
            "groups": groups, "images": self.tree.images(), "objects": [], "custom": {}, "custom_ranges": {},
            "custom_defaults": {},
        })
    }
}

/// A light's own values (its place and aim are its object's).
#[derive(Clone, Debug)]
pub struct Light {
    pub name: String,
    pub kind: &'static str,
    table: &'static [(&'static str, Val)],
    settings: Over,
}

impl Light {
    pub fn new(name: &str, kind: &str) -> Light {
        let (kind, table) = match kind {
            "POINT" => ("POINT", LIGHT_POINT),
            "SPOT" => ("SPOT", LIGHT_SPOT),
            "AREA" => ("AREA", LIGHT_AREA),
            "SUN" => ("SUN", LIGHT_SUN),
            other => panic!("no light of kind {other:?}"),
        };
        Light { name: name.to_owned(), kind, table, settings: Over::default() }
    }

    pub fn set(mut self, name: &str, v: impl Into<Val>) -> Light {
        self.settings.set(self.table, "light", name, v.into());
        self
    }

    pub fn json(&self) -> Value {
        let mut m = self.settings.json(self.table);
        m.insert("name".into(), self.name.clone().into());
        m.into()
    }
}

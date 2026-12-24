//! What Blender's importer gave for made-up models, down to the last bit where a build's choices hang on it.

use mk_model::part::{armature, mesh};
use mk_model::pmx::{Bone, Kind, Material, Model, Tail, Vertices};

/// An arm's bone turns its Z to the front by a third point laid beside its tail: far from the origin the rounding of
/// that point is most of the turn.
#[test]
fn an_arm_bone_rolls_as_recorded() {
    let recorded: [([f32; 3], [f32; 3], [f32; 9]); 3] = [
        (
            [-415.0142, 0.41799784, -0.35027],
            [-0.62479967, -0.5209386, 0.58159125],
            [-0.44669202, -0.6247998, 0.64038396, -0.81348115, 0.58159125, 0.0000038668513, -0.3724442, -0.5209387, -0.7680551],
        ),
        (
            [0.40018168, -601.36597, 0.2970368],
            [-0.38454977, 0.76586455, 0.51533777],
            [-0.23124191, -0.38455462, -0.8936695, -0.8569833, 0.5153444, -0.000008404255, 0.46055067, 0.76585805, -0.448726],
        ),
        (
            [-2.9144833, -8.005944, -0.82688326],
            [-0.9009528, -0.2989988, -0.31445777],
            [0.29845172, -0.900953, 0.3149769, -0.9492716, -0.3144579, 0.00000014901161, 0.099046886, -0.2989986, -0.9490994],
        ),
    ];
    let mut bones = vec![Bone { name: "root".into(), tail: Tail::Offset([0.0, 1.0, 0.0]), ..Bone::default() }];
    bones.extend(recorded.iter().enumerate().map(|(i, (pos, tail, _))| Bone {
        name: format!("左人指{i}"),
        pos: *pos,
        parent: 0,
        tail: Tail::Offset(*tail),
        ..Bone::default()
    }));
    let rig = armature::build(&Model { bones, ..Model::default() });
    for (i, (_, _, want)) in recorded.iter().enumerate() {
        let name = format!("人指{i}.L");
        let m = rig.bones.iter().find(|b| b.name == name).unwrap().matrix_local;
        assert_eq!([0, 1, 2, 4, 5, 6, 8, 9, 10].map(|k| m[k] as f32), *want, "{name}");
    }
}

/// Two triangles without width share the edge to a far point: there no face gives a normal, and the one the file asks
/// for is kept along that edge only.
#[test]
fn a_normal_of_triangles_without_width() {
    let model = Model {
        vertices: Vertices {
            pos: vec![[0.0; 3], [0.0; 3], [-24.0, -7.0, 0.0], [0.0; 3]],
            normal: vec![[0.0, 1.0, 0.0]; 4],
            uv: vec![[0.0; 2]; 4],
            kind: vec![Kind::Bdef1; 4],
            bones: vec![[0, -1, -1, -1]; 4],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 4],
            edge_scale: vec![1.0; 4],
            ..Vertices::default()
        },
        materials: vec![Material { index_count: 6, ..Material::default() }],
        faces: vec![2, 1, 0, 3, 2, 0],
        ..Model::default()
    };
    let extra = mesh::Extra { morph_names: &[], uv_groups: Vec::new() };
    let mesh = mesh::build(&model, "m", &[], extra, false).mesh;
    let far: Vec<[f32; 3]> =
        std::iter::zip(&mesh.corner_vert, &mesh.corner_normals).filter(|(v, _)| **v == 2).map(|(_, n)| *n).collect();
    assert_eq!(far.len(), 2);
    for n in far {
        assert!(std::iter::zip(n, [0.2688, 0.0, 0.0784]).all(|(a, b)| (a - b).abs() < 1e-3), "{n:?}");
    }
}

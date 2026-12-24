//! A modelled mesh as the scene keeps one: quads then triangles, smooth, its corner normals the vertices' own, a slot for
//! each material there is.

use anyhow::Result;
use mk_geo::mesh::Mesh;
use mk_scene::MeshData;

/// `mesh` for `Scene::make_mesh`, and the material roles its slots stand for, in order.
pub fn scene_mesh(mesh: &Mesh) -> Result<(MeshData, Vec<u16>)> {
    let corners: Vec<u32> = mesh.q.as_flattened().iter().chain(mesh.t.as_flattened()).copied().collect();
    let counts: Vec<u32> = std::iter::repeat_n(4, mesh.q.len()).chain(std::iter::repeat_n(3, mesh.t.len())).collect();
    let of_face: Vec<u16> = mesh.qm.iter().chain(&mesh.tm).copied().collect();
    let mut roles = of_face.clone();
    roles.sort_unstable();
    roles.dedup();
    let mut m = MeshData::from_faces(mesh.v.iter().map(|p| p.to_array().map(|x| x as f32)).collect(), &counts, corners)?;
    m.material_index = of_face.iter().map(|r| roles.partition_point(|x| x < r) as i32).collect();
    let normals = mesh.vertex_normals();
    m.corner_normals = m.corner_verts.iter().map(|&v| normals[v as usize].to_array().map(|x| x as f32)).collect();
    m.custom_normals = true;
    if let Some(uv) = &mesh.uv {
        let at = m.corner_verts.iter().map(|&v| uv[v as usize].to_array().map(|x| x as f32)).collect();
        m.uv.push(("UVMap".to_owned(), at));
    }
    Ok((m, roles))
}

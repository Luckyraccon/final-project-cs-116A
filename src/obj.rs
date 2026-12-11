// Minimal .obj loader: reads `v`, `vn`, `f` (fanned into triangles), and
// `mtllib`/`usemtl` for per-object Kd/Ks/Ns materials. `vt` and other
// directives are ignored.

use crate::film::Color;
use crate::material::Material;
use crate::polymesh::PolyMesh;
use crate::shape::Transform;
use glam::Vec3;
use std::collections::HashMap;
use std::path::Path;

fn parse_vec3<'a>(w: impl Iterator<Item = &'a str>) -> Vec3 {
    let p: Vec<f32> = w.map(|s| s.parse().unwrap()).collect();
    Vec3::new(p[0], p[1], p[2])
}

/// name -> material from a .mtl file
fn load_mtl(path: &Path) -> HashMap<String, Material> {
    let mut lib = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return lib;
    };
    let mut name = String::new();
    let mut m = Material::lambert(Color::new(0.7, 0.7, 0.7));
    for line in text.lines().chain(std::iter::once("newmtl")) {
        let mut w = line.split_whitespace();
        match w.next() {
            Some("newmtl") => {
                if !name.is_empty() {
                    lib.insert(name.clone(), m);
                }
                name = w.next().unwrap_or("").to_string();
                m = Material::lambert(Color::new(0.7, 0.7, 0.7));
            }
            Some("Kd") => {
                let v = parse_vec3(w);
                m.diffuse = Color::new(v.x, v.y, v.z)
            }
            Some("Ks") => {
                let v = parse_vec3(w);
                m.specular = Color::new(v.x, v.y, v.z)
            }
            Some("Ns") => m.shininess = w.next().unwrap().parse().unwrap(),
            _ => {}
        }
    }
    lib
}

pub fn load_obj(
    path: &Path,
    transform: Transform,
    default_material: Material,
) -> Result<PolyMesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path.parent().unwrap_or_else(|| Path::new("."));

    let mut mesh = PolyMesh::new(transform, default_material);
    mesh.materials.push(default_material); // slot 0
    let mut library = HashMap::new();
    let mut slots: HashMap<String, u32> = HashMap::new();
    let mut current = 0u32;
    let mut all_have_normals = true;

    for line in text.lines() {
        let mut w = line.split('#').next().unwrap_or("").split_whitespace();
        match w.next() {
            Some("v") => mesh.vertices.push(parse_vec3(w)),
            Some("vn") => mesh.normals.push(parse_vec3(w).normalize()),
            Some("mtllib") => {
                for f in w {
                    library.extend(load_mtl(&dir.join(f)));
                }
            }
            Some("usemtl") => {
                let name = w.next().unwrap_or("").to_string();
                current = *slots.entry(name.clone()).or_insert_with(|| {
                    mesh.materials
                        .push(library.get(&name).copied().unwrap_or(default_material));
                    (mesh.materials.len() - 1) as u32
                });
            }
            Some("f") => {
                // each corner "v", "v//vn" or "v/vt/vn": split on '/', 1-based -> 0-based
                let mut idx: Vec<u32> = Vec::new();
                let mut nrm: Vec<u32> = Vec::new();
                for corner in w {
                    let mut p = corner.split('/');
                    idx.push(p.next().unwrap().parse::<u32>().unwrap() - 1);
                    match p.nth(1).filter(|s| !s.is_empty()) {
                        Some(s) => nrm.push(s.parse::<u32>().unwrap() - 1),
                        None => all_have_normals = false,
                    }
                }
                for i in 1..idx.len() - 1 {
                    // fan: polygon -> triangles
                    mesh.triangles.push([idx[0], idx[i], idx[i + 1]]);
                    mesh.triangle_material.push(current);
                    if nrm.len() == idx.len() {
                        mesh.normal_indices.push([nrm[0], nrm[i], nrm[i + 1]]);
                    }
                }
            }
            _ => {} // vt, g, s ... ignored
        }
    }
    if !all_have_normals || mesh.normal_indices.len() != mesh.triangles.len() {
        mesh.normal_indices.clear();
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_str(name: &str, src: &str) -> PolyMesh {
        let p = std::env::temp_dir().join(name);
        std::fs::write(&p, src).unwrap();
        load_obj(
            &p,
            Transform::new(Vec3::ZERO, Vec3::ZERO, Vec3::ONE),
            Material::lambert(Color::black()),
        )
        .unwrap()
    }

    #[test]
    fn reads_vertices_triangles_and_normals() {
        let m = load_str(
            "t1.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 2\nf 1//1 2//1 3//1\n",
        );
        assert_eq!(
            (m.vertices.len(), m.triangles.len(), m.normals.len()),
            (3, 1, 1)
        );
        assert_eq!(m.corner_normals(0).unwrap()[0], Vec3::Z);
    }

    #[test]
    fn texture_indices_comments_and_quads() {
        let m = load_str("t2.obj", "# quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/1 2/1/1 3/1/1 4/1/1 # x\n");
        assert_eq!(m.triangles, vec![[0, 1, 2], [0, 2, 3]]);
        assert!(m.corner_normals(1).is_some());
    }

    #[test]
    fn no_vn_means_flat_shading() {
        let m = load_str("t3.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        assert!(m.corner_normals(0).is_none());
    }

    #[test]
    fn missing_file_is_an_error() {
        let r = load_obj(
            Path::new("/no/such.obj"),
            Transform::new(Vec3::ZERO, Vec3::ZERO, Vec3::ONE),
            Material::lambert(Color::black()),
        );
        assert!(r.is_err());
    }
}

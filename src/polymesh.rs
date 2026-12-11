// Indexed triangle mesh: `vertices` + `triangles` (index table), plus a
// separate normal table with per-corner indices for smooth shading.
// Empty `normal_indices` means flat shading. Lives in object space; the
// `Transform` places it in the world. Materials are optional per triangle.

use crate::film::Color;
use crate::material::Material;
use crate::ray::Ray;
use crate::shape::{Hit, Shape, Transform};
use glam::{Vec2, Vec3};

pub struct PolyMesh {
    transform: Transform,
    material: Material,
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub normals: Vec<Vec3>,
    pub normal_indices: Vec<[u32; 3]>,
    pub materials: Vec<Material>,
    pub triangle_material: Vec<u32>,
}

/// Shading data recovered from the triangle index and barycentrics.
pub struct MeshHit {
    pub t: f32,
    pub p: Vec3,
    pub beta: f32,
    pub gamma: f32,
    pub tri: usize,
}

impl PolyMesh {
    pub fn new(transform: Transform, material: Material) -> Self {
        PolyMesh {
            transform,
            material,
            vertices: Vec::new(),
            triangles: Vec::new(),
            normals: Vec::new(),
            normal_indices: Vec::new(),
            materials: Vec::new(),
            triangle_material: Vec::new(),
        }
    }

    /// triangle index -> three corner positions
    pub fn corners(&self, t: usize) -> [Vec3; 3] {
        let [a, b, c] = self.triangles[t];
        [
            self.vertices[a as usize],
            self.vertices[b as usize],
            self.vertices[c as usize],
        ]
    }

    /// triangle index -> three corner normals (None if flat shaded)
    pub fn corner_normals(&self, t: usize) -> Option<[Vec3; 3]> {
        let [i, j, k] = *self.normal_indices.get(t)?;
        Some([
            self.normals[i as usize],
            self.normals[j as usize],
            self.normals[k as usize],
        ])
    }

    /// (corner positions, corner normals) for each triangle
    pub fn iter(&self) -> impl Iterator<Item = ([Vec3; 3], Option<[Vec3; 3]>)> + '_ {
        (0..self.triangles.len()).map(move |t| (self.corners(t), self.corner_normals(t)))
    }

    /// CCW winding -> outward normal
    pub fn face_normal(&self, t: usize) -> Vec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a).normalize()
    }

    /// Smooth per-vertex normals (area-weighted sum of face normals),
    /// for meshes without `vn`.
    pub fn compute_vertex_normals(&mut self) {
        let mut n = vec![Vec3::ZERO; self.vertices.len()];
        for (t, tri) in self.triangles.iter().enumerate() {
            let [a, b, c] = self.corners(t);
            let fnorm = (b - a).cross(c - a); // length = 2 * area
            for &v in tri {
                n[v as usize] += fnorm;
            }
        }
        self.normals = n.iter().map(|v| v.normalize()).collect();
        self.normal_indices = self.triangles.clone();
    }

    /// Nearest hit: linear search over all triangles.
    pub fn hit(&self, e: Vec3, d: Vec3, t_min: f32, t_max: f32) -> Option<MeshHit> {
        let mut best: Option<MeshHit> = None;
        let mut closest = t_max;
        for t in 0..self.triangles.len() {
            let [a, b, c] = self.corners(t);
            if let Some((th, beta, gamma)) = hit_triangle(a, b, c, e, d, t_min, closest) {
                closest = th;
                best = Some(MeshHit {
                    t: th,
                    p: e + th * d,
                    beta,
                    gamma,
                    tri: t,
                });
            }
        }
        best
    }

    fn material_of(&self, t: usize) -> &Material {
        match self.triangle_material.get(t) {
            Some(&m) => &self.materials[m as usize],
            None => &self.material,
        }
    }
}

/// ray e + t d vs triangle (a, b, c) -> (t, beta, gamma), or None
pub fn hit_triangle(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    e: Vec3,
    d: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        return None; // ray parallel to plane
    }
    let inv = 1.0 / det;
    let s = e - a;
    let beta = s.dot(p) * inv;
    if beta < 0.0 || beta > 1.0 {
        return None;
    }
    let q = s.cross(e1);
    let gamma = d.dot(q) * inv;
    if gamma < 0.0 || beta + gamma > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t < t_min || t > t_max {
        return None;
    }
    Some((t, beta, gamma))
}

/// Barycentric blend of corner normals, or the face normal if flat shaded.
pub fn shading_normal(mesh: &PolyMesh, h: &MeshHit) -> Vec3 {
    let Some([na, nb, nc]) = mesh.corner_normals(h.tri) else {
        return mesh.face_normal(h.tri);
    };
    let alpha = 1.0 - h.beta - h.gamma;
    let n = alpha * na + h.beta * nb + h.gamma * nc;
    n.normalize()
}

impl Shape for PolyMesh {
    fn transform(&self) -> &Transform {
        &self.transform
    }
    fn material(&self) -> &Material {
        &self.material
    }

    /// World ray -> object space, hit, normal back to world, facing the ray.
    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit<'_>> {
        let local = self.transform.ray_to_object(ray);
        let h = PolyMesh::hit(self, *local.origin(), *local.direction(), t_min, t_max)?;
        let mut normal = self.transform.normal_to_world(shading_normal(self, &h));
        if normal.dot(*ray.direction()) > 0.0 {
            normal = -normal;
        }
        Some(Hit {
            t: h.t,
            point: ray.point_at(h.t),
            normal,
            material: self.material_of(h.tri),
            uv: Vec2::ZERO,
        })
    }
}

// ---------------------------------------------------------------------
// Hard-coded test meshes
// ---------------------------------------------------------------------

/// Square pyramid with hard edges: the apex has four distinct normals.
pub fn pyramid(transform: Transform, material: Material) -> PolyMesh {
    let mut m = PolyMesh::new(transform, material);
    m.vertices = vec![
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(0.0, 1.5, 0.0), // apex
    ];
    m.triangles = vec![
        [0, 3, 2],
        [0, 2, 1],
        [0, 1, 4],
        [1, 2, 4],
        [2, 3, 4],
        [3, 0, 4],
    ];
    for t in 0..m.triangles.len() {
        let n = m.face_normal(t);
        let k = m.normals.len() as u32;
        m.normals.push(n);
        m.normal_indices.push([k, k, k]);
    }
    m
}

/// Half-pipe of connected triangles with shared vertex normals (smooth).
pub fn curved_strip(transform: Transform, material: Material) -> PolyMesh {
    let mut m = PolyMesh::new(transform, material);
    let n = 8u32;
    for i in 0..=n {
        let a = std::f32::consts::PI * i as f32 / n as f32;
        let (x, y) = (-a.cos(), a.sin());
        m.vertices.push(Vec3::new(x, y, 1.0));
        m.vertices.push(Vec3::new(x, y, -1.0));
        let nrm = Vec3::new(-x, -y, 0.0);
        m.normals.push(nrm);
        m.normals.push(nrm);
    }
    for i in 0..n {
        let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
        m.triangles.push([a, c, b]);
        m.triangles.push([b, c, d]);
        m.normal_indices.push([a, c, b]); // normal table parallel to vertex table
        m.normal_indices.push([b, c, d]);
    }
    m
}

#[allow(dead_code)]
pub fn default_material() -> Material {
    Material::new(Color::new(0.7, 0.7, 0.7), Color::new(0.2, 0.2, 0.2), 32.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xf() -> Transform {
        Transform::new(Vec3::ZERO, Vec3::ZERO, Vec3::ONE)
    }
    fn mat() -> Material {
        Material::lambert(Color::new(0.5, 0.5, 0.5))
    }
    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }
    const INF: f32 = f32::INFINITY;

    #[test]
    fn hit_triangle_gives_barycentric_coordinates() {
        let (a, b, c) = (
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        );
        let (e, d) = (Vec3::new(0.5, 1.0, 5.0), -Vec3::Z); // hits (0.5, 1, 0): beta 0.25, gamma 0.5
        let (t, beta, gamma) = hit_triangle(a, b, c, e, d, 1e-4, INF).unwrap();
        assert!((t - 5.0).abs() < 1e-5 && (beta - 0.25).abs() < 1e-5 && (gamma - 0.5).abs() < 1e-5);
        assert!(hit_triangle(a, b, c, Vec3::new(1.5, 1.5, 5.0), d, 1e-4, INF).is_none()); // outside
        assert!(hit_triangle(a, b, c, Vec3::new(0.5, 1.0, -5.0), d, 1e-4, INF).is_none()); // behind
        assert!(hit_triangle(a, b, c, e, d, 1e-4, 4.0).is_none()); // beyond t_max
        assert!(hit_triangle(a, b, c, Vec3::new(0.0, 0.0, 1.0), Vec3::X, 1e-4, INF).is_none());
        // parallel
    }

    #[test]
    fn mesh_returns_nearest_of_several_triangles() {
        let mut m = PolyMesh::new(xf(), mat());
        m.vertices = vec![
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-1.0, -1.0, -2.0),
            Vec3::new(1.0, -1.0, -2.0),
            Vec3::new(0.0, 1.0, -2.0),
        ];
        m.triangles = vec![[3, 4, 5], [0, 1, 2]]; // far one listed first
        let h = Shape::hit(&m, &Ray::new(Vec3::new(0.0, 0.0, 5.0), -Vec3::Z), 1e-4, INF).unwrap();
        assert!((h.t - 5.0).abs() < 1e-4);
        assert!(close(h.normal, Vec3::Z));
    }

    #[test]
    fn pyramid_apex_has_four_different_normals() {
        let p = pyramid(xf(), mat());
        assert_eq!(p.vertices.len(), 5);
        let at_apex: Vec<Vec3> = (0..p.triangles.len())
            .filter(|&t| p.triangles[t].contains(&4))
            .map(|t| p.corner_normals(t).unwrap()[0])
            .collect();
        assert_eq!(at_apex.len(), 4);
        for i in 0..4 {
            for j in i + 1..4 {
                assert!(!close(at_apex[i], at_apex[j]));
            }
        }
    }

    #[test]
    fn pyramid_hard_edge_keeps_face_normal() {
        let p = pyramid(xf(), mat());
        let h = Shape::hit(&p, &Ray::new(Vec3::new(0.0, 0.3, 6.0), -Vec3::Z), 1e-4, INF).unwrap();
        assert!(close(h.normal, Vec3::new(0.0, 1.0, 1.5).normalize()));
    }

    #[test]
    fn vertex_normals_are_interpolated_with_barycentric_weights() {
        let mut m = PolyMesh::new(xf(), mat());
        m.vertices = vec![
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        m.triangles = vec![[0, 1, 2]];
        m.normals = vec![
            Vec3::new(1.0, 0.0, 1.0).normalize(),
            Vec3::new(-1.0, 0.0, 1.0).normalize(),
            Vec3::Z,
        ];
        m.normal_indices = vec![[0, 1, 2]];
        // hit at the centroid: alpha = beta = gamma = 1/3
        let h = Shape::hit(
            &m,
            &Ray::new(Vec3::new(2.0 / 3.0, 2.0 / 3.0, 3.0), -Vec3::Z),
            1e-4,
            INF,
        )
        .unwrap();
        assert!(close(
            h.normal,
            (m.normals[0] + m.normals[1] + m.normals[2]).normalize()
        ));
    }

    #[test]
    fn transform_moves_the_mesh() {
        let t = Transform::new(Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO, Vec3::splat(2.0));
        let mut m = PolyMesh::new(t, mat());
        m.vertices = vec![
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        m.triangles = vec![[0, 1, 2]];
        let h = Shape::hit(
            &m,
            &Ray::new(Vec3::new(10.0, 0.0, 5.0), -Vec3::Z),
            1e-4,
            INF,
        )
        .unwrap();
        assert!((h.t - 5.0).abs() < 1e-4 && close(h.point, Vec3::new(10.0, 0.0, 0.0)));
        assert!(Shape::hit(&m, &Ray::new(Vec3::new(0.0, 0.0, 5.0), -Vec3::Z), 1e-4, INF).is_none());
    }

    #[test]
    fn vertex_normals_for_files_without_vn() {
        let mut p = pyramid(xf(), mat());
        p.normals.clear();
        p.normal_indices.clear();
        p.compute_vertex_normals();
        assert_eq!(p.normals.len(), p.vertices.len());
        assert!(p.normals[4].y > 0.9);
    }
}

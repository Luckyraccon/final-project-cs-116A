use crate::material::Material;
use crate::ray::Ray;
use crate::shape::{make_hit, Hit, Shape, Transform};
use glam::{Vec2, Vec3};

/// Infinite plane: y = 0 with normal +Y in object space; the transform
/// moves / tilts it.
pub struct Plane {
    transform: Transform,
    material: Material,
}

impl Plane {
    /// Horizontal plane at height `y`.
    pub fn new(y: f32, material: Material) -> Self {
        Plane {
            transform: Transform::new(Vec3::new(0.0, y, 0.0), Vec3::ZERO, Vec3::ONE),
            material,
        }
    }
}

impl Shape for Plane {
    fn transform(&self) -> &Transform {
        &self.transform
    }
    fn material(&self) -> &Material {
        &self.material
    }

    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit<'_>> {
        let local = self.transform.ray_to_object(ray);
        let dy = local.direction().y;
        if dy.abs() < 1e-8 {
            return None; // parallel
        }
        let t = -local.origin().y / dy;
        if t <= t_min || t >= t_max {
            return None;
        }
        // uv = (x, z) / 2, so a texture repeats every 2 world units
        let p = local.point_at(t);
        Some(make_hit(self, ray, t, Vec3::Y, Vec2::new(p.x * 0.5, p.z * 0.5)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Color;

    fn plane() -> Plane {
        Plane::new(0.0, Material::new(Color::new(0.5, 0.5, 0.5), Color::black(), 1.0))
    }

    #[test]
    fn ray_hits_ground() {
        let r = Ray::new(Vec3::new(1.0, 3.0, 2.0), Vec3::new(0.0, -1.0, 0.0));
        let p = plane();
        let h = p.hit(&r, 1e-4, f32::INFINITY).unwrap();
        assert!((h.t - 3.0).abs() < 1e-5);
        assert!((h.point - Vec3::new(1.0, 0.0, 2.0)).length() < 1e-5);
        assert!((h.normal - Vec3::Y).length() < 1e-5);
    }

    #[test]
    fn parallel_and_behind_miss() {
        let p = plane();
        assert!(p.hit(&Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::X), 1e-4, f32::INFINITY).is_none());
        assert!(p.hit(&Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::Y), 1e-4, f32::INFINITY).is_none());
    }

    #[test]
    fn underside_normal_faces_ray() {
        let r = Ray::new(Vec3::new(0.0, -2.0, 0.0), Vec3::Y);
        let p = plane();
        let h = p.hit(&r, 1e-4, f32::INFINITY).unwrap();
        assert!((h.normal + Vec3::Y).length() < 1e-5);
    }
}

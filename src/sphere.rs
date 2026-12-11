use crate::material::Material;
use crate::ray::Ray;
use crate::shape::{make_hit, Hit, Shape, Transform};
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Spherical projection: n = unit vector from the center to the hit point.
/// longitude -> u, latitude -> v (v = 0 at the north pole).
pub fn spherical_uv(n: Vec3) -> Vec2 {
    let phi = (-n.z).atan2(n.x).rem_euclid(TAU);
    let theta = n.y.clamp(-1.0, 1.0).acos(); // 0 at the north pole
    Vec2::new(phi / TAU, theta / PI)
}

/// Unit sphere at the origin in object space; the transform places and sizes it.
pub struct Sphere {
    transform: Transform,
    material: Material,
}

impl Sphere {
    pub fn new(center: Vec3, radius: f32, material: Material) -> Self {
        Sphere {
            transform: Transform::new(center, Vec3::ZERO, Vec3::splat(radius)),
            material,
        }
    }
}

impl Shape for Sphere {
    fn transform(&self) -> &Transform {
        &self.transform
    }
    fn material(&self) -> &Material {
        &self.material
    }

    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit<'_>> {
        let local = self.transform.ray_to_object(ray);
        let oc = *local.origin();
        let d = *local.direction();
        let a = d.dot(d);
        let b = 2.0 * oc.dot(d);
        let c = oc.dot(oc) - 1.0;

        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return None;
        }
        let sqrt_d = discriminant.sqrt();
        let t0 = (-b - sqrt_d) / (2.0 * a);
        let t1 = (-b + sqrt_d) / (2.0 * a);

        let t = if t0 > t_min && t0 < t_max {
            t0
        } else if t1 > t_min && t1 < t_max {
            t1
        } else {
            return None;
        };
        let p = local.point_at(t);
        Some(make_hit(self, ray, t, p, spherical_uv(p)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Color;

    fn mat() -> Material {
        Material::new(Color::new(1.0, 0.0, 0.0), Color::black(), 1.0)
    }
    fn approx_eq(a: Vec3, b: Vec3, eps: f32) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps
    }

    #[test]
    fn ray_hits_sphere_head_on() {
        let sphere = Sphere::new(Vec3::ZERO, 1.0, mat());
        let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = sphere.hit(&ray, 1e-4, f32::INFINITY).expect("should hit");
        assert!((hit.t - 4.0).abs() < 1e-4);
        assert!(approx_eq(hit.point, Vec3::new(0.0, 0.0, 1.0), 1e-4));
        assert!(approx_eq(hit.normal, Vec3::new(0.0, 0.0, 1.0), 1e-4));
    }

    #[test]
    fn ray_misses_sphere() {
        let sphere = Sphere::new(Vec3::ZERO, 1.0, mat());
        let ray = Ray::new(Vec3::new(0.0, 5.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(sphere.hit(&ray, 1e-4, f32::INFINITY).is_none());
    }

    #[test]
    fn translated_and_scaled_sphere() {
        let sphere = Sphere::new(Vec3::new(2.0, 0.0, 0.0), 2.0, mat());
        let ray = Ray::new(Vec3::new(2.0, 0.0, 10.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = sphere.hit(&ray, 1e-4, f32::INFINITY).unwrap();
        assert!((hit.t - 8.0).abs() < 1e-4);
        assert!(approx_eq(hit.normal, Vec3::new(0.0, 0.0, 1.0), 1e-4));
    }

    #[test]
    fn uv_of_the_axis_points() {
        let near = |a: Vec2, u: f32, v: f32| (a.x - u).abs() < 1e-5 && (a.y - v).abs() < 1e-5;
        assert!(near(spherical_uv(-Vec3::X), 0.5, 0.5)); // middle of the map
        assert!(near(spherical_uv(Vec3::X), 0.0, 0.5));
        assert!(near(spherical_uv(-Vec3::Z), 0.25, 0.5));
        assert!(spherical_uv(Vec3::Y).y.abs() < 1e-5); // north pole = top row
        assert!((spherical_uv(-Vec3::Y).y - 1.0).abs() < 1e-5); // south pole = bottom row
    }

    #[test]
    fn hit_carries_uv() {
        let sphere = Sphere::new(Vec3::ZERO, 1.0, mat());
        let h = sphere
            .hit(&Ray::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X), 1e-4, f32::INFINITY)
            .unwrap();
        assert!((h.uv.x - 0.5).abs() < 1e-4 && (h.uv.y - 0.5).abs() < 1e-4);
    }

    #[test]
    fn t_max_limits_the_hit() {
        let sphere = Sphere::new(Vec3::ZERO, 1.0, mat());
        let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(sphere.hit(&ray, 1e-4, 3.0).is_none());
    }

    #[test]
    fn ray_originating_inside_sphere_hits_far_side() {
        let sphere = Sphere::new(Vec3::ZERO, 2.0, mat());
        let ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0));
        let hit = sphere.hit(&ray, 1e-4, f32::INFINITY).expect("should hit far wall");
        assert!((hit.t - 2.0).abs() < 1e-4);
    }
}

use glam::{Mat4, Vec3};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct Ray {
    origin: Vec3,
    direction: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Ray { origin, direction }
    }

    pub fn origin(&self) -> &Vec3 {
        &self.origin
    }
    pub fn direction(&self) -> &Vec3 {
        &self.direction
    }

    pub fn point_at(&self, t: f32) -> Vec3 {
        self.origin + t * self.direction
    }

    pub fn transform(&self, matrix: &Mat4) -> Self {
        let transformed_origin = matrix.transform_point3(self.origin);
        let transformed_direction = matrix.transform_vector3(self.direction);
        Ray::new(transformed_origin, transformed_direction)
    }
}

impl fmt::Display for Ray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Ray(origin: ({:.6}, {:.6}, {:.6}), direction: ({:.6}, {:.6}, {:.6}))",
            self.origin.x,
            self.origin.y,
            self.origin.z,
            self.direction.x,
            self.direction.y,
            self.direction.z
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ray_construction_and_accessors() {
        let origin = Vec3::new(1.0, 2.0, 3.0);
        let direction = Vec3::new(0.5, 0.0, 0.0);
        let ray = Ray::new(origin, direction);
        assert_eq!(*ray.origin(), origin);
        assert_eq!(*ray.direction(), direction);
    }

    #[test]
    fn test_point_at_various_t_values() {
        let ray = Ray::new(Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(ray.point_at(1.0), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(ray.point_at(0.0), Vec3::ZERO);
        assert_eq!(ray.point_at(-1.0), Vec3::new(-1.0, -2.0, -3.0));
        assert_eq!(ray.point_at(0.5), Vec3::new(0.5, 1.0, 1.5));
    }

    #[test]
    fn test_ray_translation_transform() {
        let ray = Ray::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 0.0, 0.0));
        let t = Mat4::from_translation(Vec3::new(10.0, 20.0, 30.0));
        let r = ray.transform(&t);
        assert_eq!(*r.origin(), Vec3::new(11.0, 22.0, 33.0));
        assert_eq!(*r.direction(), Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn test_ray_rotation_transform() {
        let ray = Ray::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let r = ray.transform(&rot);
        assert!((r.origin().x - 0.0).abs() < 1e-6);
        assert!((r.origin().y - 1.0).abs() < 1e-6);
        assert_eq!(r.origin().z, 0.0);
        assert!((r.direction().x - 0.0).abs() < 1e-6);
        assert!((r.direction().y - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_ray_scaling_transform() {
        let ray = Ray::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 0.0, 0.0));
        let s = Mat4::from_scale(Vec3::splat(2.0));
        let r = ray.transform(&s);
        assert_eq!(*r.origin(), Vec3::new(2.0, 4.0, 6.0));
        assert_eq!(*r.direction(), Vec3::new(2.0, 0.0, 0.0));
    }
}

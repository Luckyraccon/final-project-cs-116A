use crate::material::Material;
use crate::ray::Ray;
use glam::{Mat3, Mat4, Vec2, Vec3};

/// Stores translate / rotation (Euler XYZ, degrees) / scale and the cached
/// matrices built from them: M = T * R * S.
#[derive(Debug, Clone, PartialEq)]
pub struct Transform {
    pub translate: Vec3,
    pub rotation: Vec3,
    pub scale: Vec3,
    matrix: Mat4,
    inverse: Mat4,
    normal_matrix: Mat3, // inverse-transpose of the upper 3x3
}

impl Transform {
    pub fn new(translate: Vec3, rotation: Vec3, scale: Vec3) -> Self {
        let r = Mat4::from_euler(
            glam::EulerRot::XYZ,
            rotation.x.to_radians(),
            rotation.y.to_radians(),
            rotation.z.to_radians(),
        );
        let matrix = Mat4::from_translation(translate) * r * Mat4::from_scale(scale);
        let inverse = matrix.inverse();
        Transform {
            translate,
            rotation,
            scale,
            matrix,
            inverse,
            normal_matrix: Mat3::from_mat4(inverse).transpose(),
        }
    }

    /// World-space ray -> object-space ray (direction is NOT re-normalized,
    /// so t means the same thing in both spaces).
    pub fn ray_to_object(&self, ray: &Ray) -> Ray {
        ray.transform(&self.inverse)
    }

    /// Object-space normal -> unit world-space normal.
    pub fn normal_to_world(&self, n: Vec3) -> Vec3 {
        (self.normal_matrix * n).normalize()
    }
}

/// What the shader needs to know about an intersection.
#[derive(Debug, Clone, Copy)]
pub struct Hit<'a> {
    pub t: f32,
    pub point: Vec3,
    /// unit normal, flipped to face the ray (n . d < 0)
    pub normal: Vec3,
    pub material: &'a Material,
    /// Texture coordinates (u, v) at the hit point.
    pub uv: Vec2,
}

pub trait Shape: Sync {
    fn transform(&self) -> &Transform;
    fn material(&self) -> &Material;
    /// Nearest hit with t in (t_min, t_max), or None. `ray` is in world space.
    fn hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit<'_>>;
}

/// Shared last step of every shape's `hit`: build the world-space Hit from
/// the object-space result.
pub fn make_hit<'a>(
    shape: &'a dyn Shape,
    ray: &Ray,
    t: f32,
    local_normal: Vec3,
    uv: Vec2,
) -> Hit<'a> {
    let mut normal = shape.transform().normal_to_world(local_normal);
    if normal.dot(*ray.direction()) > 0.0 {
        normal = -normal;
    }
    Hit {
        t,
        point: ray.point_at(t),
        normal,
        material: shape.material(),
        uv,
    }
}

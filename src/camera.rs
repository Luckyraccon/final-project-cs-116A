use crate::ray::Ray;
use glam::Vec3;
use std::fmt;

/// Pinhole camera. Builds an orthonormal basis (u, v, w) from
/// eye/target/up and fires a Ray through a normalized viewplane
/// coordinate (s, t) in [-1, 1] x [-1, 1], where (0, 0) is the center
/// of the screen and (1, 1) is the top-right corner.
///
/// Basis convention (right-handed, camera looks down -w):
///   w = normalize(eye - target)   (points backwards, out of the screen)
///   u = normalize(up x w)         (points right)
///   v = w x u                     (points up, already unit length)
///
/// All fields are private; accessors below expose what's needed
/// read-only.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    eye: Vec3,
    target: Vec3,
    up: Vec3,
    fov_y_degrees: f32,
    aspect: f32,

    // computed orthonormal basis
    u: Vec3,
    v: Vec3,
    w: Vec3,

    // half-extents of the viewplane at distance 1 from the eye
    half_height: f32,
    half_width: f32,
}

impl Camera {
    /// eye: camera position, target: point it looks at, up: approximate
    /// up-direction hint (doesn't need to be orthogonal to view dir),
    /// fov_y_degrees: full vertical field of view, aspect: width/height.
    pub fn new(eye: Vec3, target: Vec3, up: Vec3, fov_y_degrees: f32, aspect: f32) -> Self {
        let w = (eye - target).normalize();
        let u = up.cross(w).normalize();
        let v = w.cross(u); // already unit length: w, u are orthonormal

        let theta = fov_y_degrees.to_radians();
        let half_height = (theta / 2.0).tan();
        let half_width = half_height * aspect;

        Camera {
            eye,
            target,
            up,
            fov_y_degrees,
            aspect,
            u,
            v,
            w,
            half_height,
            half_width,
        }
    }

    pub fn eye(&self) -> &Vec3 {
        &self.eye
    }

    pub fn target(&self) -> &Vec3 {
        &self.target
    }

    pub fn u(&self) -> &Vec3 {
        &self.u
    }

    pub fn v(&self) -> &Vec3 {
        &self.v
    }

    pub fn w(&self) -> &Vec3 {
        &self.w
    }

    /// fires a world-space ray through normalized viewplane coordinate
    /// (s, t), each expected to be in [-1, 1]
    pub fn get_ray(&self, s: f32, t: f32) -> Ray {
        let dir = self.u * (s * self.half_width) + self.v * (t * self.half_height) - self.w;
        Ray::new(self.eye, dir.normalize())
    }
}

impl Camera {
    /// Thin-lens ray: move the origin to a point on the lens disk and aim at the pinhole ray's
    /// point on the focal plane (`focus` units along the view axis).
    pub fn get_ray_thin_lens(&self, s: f32, t: f32, lens: (f32, f32), aperture: f32, focus: f32) -> Ray {
        let dir = self.u * (s * self.half_width) + self.v * (t * self.half_height) - self.w;
        let focal_point = self.eye + dir * focus;
        let (lx, ly) = crate::sampling::concentric_disk(lens.0, lens.1);
        let origin = self.eye + self.u * (lx * aperture) + self.v * (ly * aperture);
        Ray::new(origin, (focal_point - origin).normalize())
    }

    /// Distance from the eye to `p` along the view axis (for choosing a focus distance).
    pub fn depth_of(&self, p: Vec3) -> f32 {
        (p - self.eye).dot(-self.w)
    }
}

impl fmt::Display for Camera {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Camera(eye: ({:.3}, {:.3}, {:.3}), target: ({:.3}, {:.3}, {:.3}), fov_y: {:.1} deg, aspect: {:.3})",
            self.eye.x,
            self.eye.y,
            self.eye.z,
            self.target.x,
            self.target.y,
            self.target.z,
            self.fov_y_degrees,
            self.aspect
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: Vec3, b: Vec3, eps: f32) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps
    }

    #[test]
    fn basis_is_orthonormal() {
        let cam = Camera::new(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            60.0,
            16.0 / 9.0,
        );
        assert!((cam.u().length() - 1.0).abs() < 1e-5);
        assert!((cam.v().length() - 1.0).abs() < 1e-5);
        assert!((cam.w().length() - 1.0).abs() < 1e-5);
        assert!(cam.u().dot(*cam.v()).abs() < 1e-5);
        assert!(cam.u().dot(*cam.w()).abs() < 1e-5);
        assert!(cam.v().dot(*cam.w()).abs() < 1e-5);
    }

    #[test]
    fn ray_origin_is_eye() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let cam = Camera::new(
            eye,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            60.0,
            1.0,
        );
        let r = cam.get_ray(0.3, -0.4);
        assert_eq!(*r.origin(), eye);
    }

    #[test]
    fn center_ray_points_at_target() {
        // looking straight down -z: the center ray (s=0, t=0) should
        // point exactly from eye toward target
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let target = Vec3::new(0.0, 0.0, 0.0);
        let cam = Camera::new(eye, target, Vec3::new(0.0, 1.0, 0.0), 60.0, 1.0);
        let r = cam.get_ray(0.0, 0.0);
        let expected_dir = (target - eye).normalize();
        assert!(approx_eq(*r.direction(), expected_dir, 1e-5));
    }

    /// Assignment-required test: fire a ray at each of the four
    /// viewplane corners and compare against directions computed by
    /// hand from the basis vectors.
    #[test]
    fn corner_rays_match_manual_calculation() {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let target = Vec3::new(0.0, 0.0, 0.0);
        let aspect = 4.0 / 3.0;
        let fov_y = 90.0_f32;
        let cam = Camera::new(eye, target, Vec3::new(0.0, 1.0, 0.0), fov_y, aspect);

        let half_h = (fov_y.to_radians() / 2.0).tan();
        let half_w = half_h * aspect;

        let corners = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)];
        for (s, t) in corners.iter().copied() {
            let expected =
                (*cam.u() * (s * half_w) + *cam.v() * (t * half_h) - *cam.w()).normalize();
            let got = *cam.get_ray(s, t).direction();
            assert!(
                approx_eq(got, expected, 1e-5),
                "corner ({s},{t}) mismatch: got {got:?}, expected {expected:?}"
            );
        }
    }

    /// Thin lens: every lens sample sends its ray through the same focal-plane point,
    /// and aperture 0 reproduces the pinhole ray.
    #[test]
    fn thin_lens_rays_converge_on_the_focal_plane() {
        let eye = Vec3::new(0.0, 1.0, 6.0);
        let cam = Camera::new(eye, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), 50.0, 1.5);
        let (s, t, focus) = (0.3, -0.2, 6.0);
        let pin = cam.get_ray(s, t);
        // pinhole ray's point on the focal plane (plane is `focus` in front, along -w)
        let k = focus / pin.direction().dot(-*cam.w());
        let target = pin.point_at(k);
        for lens in [(0.1, 0.2), (0.9, 0.4), (0.5, 0.95), (0.0, 0.0)] {
            let r = cam.get_ray_thin_lens(s, t, lens, 0.4, focus);
            let k2 = focus / r.direction().dot(-*cam.w()) - (r.origin() - eye).dot(-*cam.w()) / r.direction().dot(-*cam.w());
            assert!(approx_eq(r.point_at(k2), target, 1e-3), "lens {lens:?}");
        }
        let r0 = cam.get_ray_thin_lens(s, t, (0.2, 0.7), 0.0, focus);
        assert!(approx_eq(*r0.direction(), *pin.direction(), 1e-5));
        assert_eq!(*r0.origin(), eye);
    }

    /// Increasing aspect ratio should push the left/right corner rays
    /// farther from center, while the basis / vertical fov don't change.
    #[test]
    fn wider_aspect_widens_horizontal_extent_only() {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let target = Vec3::new(0.0, 0.0, 0.0);
        let narrow = Camera::new(eye, target, Vec3::new(0.0, 1.0, 0.0), 60.0, 1.0);
        let wide = Camera::new(eye, target, Vec3::new(0.0, 1.0, 0.0), 60.0, 2.0);

        let right_narrow = *narrow.get_ray(1.0, 0.0).direction();
        let right_wide = *wide.get_ray(1.0, 0.0).direction();
        let straight = -*narrow.w();
        assert!(right_wide.dot(straight) < right_narrow.dot(straight));
    }
}

use crate::film::Color;
use crate::ray::Ray;
use crate::scene::Scene;
use crate::shape::Hit;
use glam::Vec3;

/// Offset for shadow rays so a surface does not shadow itself ("acne").
const SHADOW_EPSILON: f32 = 1e-3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    pub diffuse: Color,  // kd (also used as ka)
    pub specular: Color, // ks
    pub shininess: f32,  // p, the Phong exponent
    pub texture: Option<usize>, // texture id that replaces `diffuse`
    pub reflectivity: f32,      // kr: share of the color from the mirror ray
    pub roughness: f32,         // how far the mirror ray is perturbed (0 = perfect mirror)
}

impl Material {
    pub fn new(diffuse: Color, specular: Color, shininess: f32) -> Self {
        Material { diffuse, specular, shininess, texture: None, reflectivity: 0.0, roughness: 0.0 }
    }

    pub fn with_texture(mut self, id: usize) -> Self {
        self.texture = Some(id);
        self
    }

    /// Glossy reflection settings (used by `distributed.rs`).
    pub fn with_gloss(mut self, kr: f32, roughness: f32) -> Self {
        self.reflectivity = kr;
        self.roughness = roughness;
        self
    }

    /// Lambert = Blinn-Phong with no specular term.
    pub fn lambert(diffuse: Color) -> Self {
        Material::new(diffuse, Color::black(), 1.0)
    }
}

fn to_vec(c: Color) -> Vec3 {
    Vec3::new(c.r(), c.g(), c.b())
}

/// Blinn-Phong with hard shadows:
///   L = ka*Ia + sum_i [ kd*I_i*max(0, n.l_i) + ks*I_i*max(0, n.h_i)^p ]   (ka = kd)
/// `ray` is the viewing ray that produced `hit`.
pub fn shade_pixel(scene: &Scene, ray: &Ray, hit: &Hit) -> Color {
    let m = hit.material;
    // Diffuse color comes from the texture at the hit's (u, v) when there is one.
    let kd = match m.texture {
        Some(id) => scene.textures[id].sample_bilinear(hit.uv),
        None => to_vec(m.diffuse),
    };
    let ks = to_vec(m.specular);
    let n = hit.normal;
    let v = -ray.direction().normalize(); // toward the eye

    let mut l_out = kd * to_vec(scene.ambient); // ambient, added once

    for light in &scene.lights {
        let to_light = light.position - hit.point;
        let t_light = to_light.length();
        let l = to_light / t_light;

        let n_dot_l = n.dot(l);
        if n_dot_l <= 0.0 {
            continue; // light is behind the surface
        }
        // shadow ray: any blocker between the point and the light
        if scene.any_hit(&Ray::new(hit.point, l), SHADOW_EPSILON, t_light) {
            continue;
        }

        let i = to_vec(light.intensity);
        let h = (v + l).normalize();
        l_out += kd * i * n_dot_l + ks * i * n.dot(h).max(0.0).powf(m.shininess);
    }
    Color::new(l_out.x, l_out.y, l_out.z) // clamped to [0,1] by Color::to_rgb8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plane::Plane;
    use crate::sphere::Sphere;

    fn floor_scene(m: Material) -> Scene {
        let mut s = Scene::new(Color::black(), Color::black());
        s.add(Plane::new(0.0, m));
        s
    }

    fn shade_down(scene: &Scene, x: f32, height: f32) -> Color {
        let ray = Ray::new(Vec3::new(x, height, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = scene.closest_hit(&ray, 1e-4, f32::INFINITY).unwrap();
        shade_pixel(scene, &ray, &hit)
    }

    #[test]
    fn lambert_cosine_law() {
        let mut s = floor_scene(Material::lambert(white()));
        s.add_light(Vec3::new(4.0, 4.0, 0.0), white()); // 45 degrees
        let c = shade_down(&s, 0.0, 5.0);
        assert!((c.r() - 0.5_f32.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn specular_peak_and_exponent() {
        let mk = |p| {
            let mut s = floor_scene(Material::new(Color::black(), white(), p));
            s.add_light(Vec3::new(0.0, 4.0, 0.0), white());
            s
        };
        let tight = mk(200.0);
        let loose = mk(5.0);
        assert!((shade_down(&tight, 0.0, 5.0).r() - 1.0).abs() < 1e-4);
        assert!(shade_down(&tight, 1.5, 5.0).r() < shade_down(&loose, 1.5, 5.0).r());
    }

    #[test]
    fn sphere_casts_shadow_ambient_remains() {
        let mut s = floor_scene(Material::lambert(white()));
        s.ambient = Color::new(0.1, 0.1, 0.1);
        s.add(Sphere::new(Vec3::new(0.0, 2.0, 0.0), 0.5, Material::lambert(white())));
        s.add_light(Vec3::new(0.0, 6.0, 0.0), white());
        // view from below the sphere so the ray reaches the floor under it
        assert!((shade_down(&s, 0.0, 1.0).r() - 0.1).abs() < 1e-4);
        assert!(shade_down(&s, 3.0, 1.0).r() > 0.3);
    }

    #[test]
    fn occluder_beyond_light_casts_no_shadow() {
        let mut s = floor_scene(Material::lambert(white()));
        s.add(Sphere::new(Vec3::new(0.0, 9.0, 0.0), 0.5, Material::lambert(white())));
        s.add_light(Vec3::new(0.0, 4.0, 0.0), white());
        assert!(shade_down(&s, 0.0, 5.0).r() > 0.9);
    }

    fn white() -> Color {
        Color::new(1.0, 1.0, 1.0)
    }
}

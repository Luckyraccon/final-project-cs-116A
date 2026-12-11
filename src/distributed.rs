//! Distributed ray tracing (Cook, Porter & Carpenter 1984): many rays per pixel for
//! anti-aliasing, soft shadows, depth of field and glossy reflection.

use crate::camera::Camera;
use crate::film::{Color, Film};
use crate::ray::Ray;
use crate::sampling::{in_unit_sphere, shuffle, stratified, Rng};
use crate::scene::Scene;
use crate::shape::Hit;
use glam::Vec3;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct RenderConfig {
    /// Whole-image size; the film may be a crop of it.
    pub full_width: u32,
    pub full_height: u32,
    pub x0: u32,
    pub y0: u32,
    /// aa x aa samples per pixel.
    pub aa: u32,
    /// Jitter samples inside their cells (false = regular grid).
    pub jitter: bool,
    /// light_n x light_n shadow rays per hit.
    pub light_n: u32,
    /// Area-light scale; 0 = point light.
    pub light_scale: f32,
    /// Lens radius; 0 = pinhole.
    pub aperture: f32,
    /// Focal-plane distance along the view axis.
    pub focus: f32,
    /// Scales every material's roughness.
    pub gloss_scale: f32,
    /// Resample reflection rays that point into the surface.
    pub gloss_fix: bool,
    /// Shadow-ray t_min; 0 shows shadow acne.
    pub shadow_eps: f32,
    pub max_depth: u32,
    pub threads: usize,
    /// Seed for pixel and lens sample positions.
    pub seed: u64,
    /// Extra seed for shading randomness only.
    pub shade_seed: u64,
}

impl Default for RenderConfig {
    fn default() -> Self {
        RenderConfig {
            full_width: 1280,
            full_height: 720,
            x0: 0,
            y0: 0,
            aa: 4,
            jitter: true,
            light_n: 4,
            light_scale: 1.0,
            aperture: 0.0,
            focus: 8.0,
            gloss_scale: 1.0,
            gloss_fix: true,
            shadow_eps: 1e-3,
            max_depth: 3,
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            seed: 1,
            shade_seed: 0,
        }
    }
}

fn to_vec(c: Color) -> Vec3 {
    Vec3::new(c.r(), c.g(), c.b())
}

/// Mirror direction of incoming d about unit normal n: r = d - 2 (d.n) n
fn reflect(d: Vec3, n: Vec3) -> Vec3 {
    d - n * (2.0 * d.dot(n))
}

/// Perturb mirror direction `r` by `rough`; with `fix`, resample rays that point into the surface.
fn glossy_direction(r: Vec3, n: Vec3, rough: f32, fix: bool, rng: &mut Rng) -> Vec3 {
    if rough <= 0.0 {
        return r;
    }
    for _ in 0..16 {
        let cand = (r + in_unit_sphere(rng) * rough).normalize();
        if !fix || cand.dot(n) > 0.0 {
            return cand;
        }
    }
    r
}

/// Per-thread state: RNG plus a count of the rays traced (for the measurements).
struct Worker<'a> {
    scene: &'a Scene,
    cfg: &'a RenderConfig,
    rng: Rng,
    rays: u64,
}

impl<'a> Worker<'a> {
    fn trace(&mut self, ray: &Ray, depth: u32) -> Vec3 {
        self.rays += 1;
        match self.scene.closest_hit(ray, 1e-4, f32::INFINITY) {
            Some(hit) => self.shade(ray, &hit, depth),
            None => to_vec(self.scene.background),
        }
    }

    /// Blinn-Phong contribution of one light sample (zero if facing away or shadowed).
    fn light_sample(&mut self, hit: &Hit, v: Vec3, kd: Vec3, lp: Vec3, intensity: Vec3) -> Vec3 {
        let m = hit.material;
        let to = lp - hit.point;
        let dist = to.length();
        let l = to / dist;
        let n_dot_l = hit.normal.dot(l);
        if n_dot_l <= 0.0 {
            return Vec3::ZERO;
        }
        self.rays += 1;
        if self.scene.any_hit(&Ray::new(hit.point, l), self.cfg.shadow_eps, dist) {
            return Vec3::ZERO;
        }
        let h = (v + l).normalize();
        let spec = hit.normal.dot(h).max(0.0).powf(m.shininess);
        kd * intensity * n_dot_l + to_vec(m.specular) * intensity * spec
    }

    fn shade(&mut self, ray: &Ray, hit: &Hit, depth: u32) -> Vec3 {
        let (scene, cfg) = (self.scene, self.cfg);
        let m = hit.material;
        let kd = match m.texture {
            Some(id) => scene.textures[id].sample_bilinear(hit.uv),
            None => to_vec(m.diffuse),
        };
        let v = -ray.direction().normalize();
        let mut out = kd * to_vec(scene.ambient);

        for light in &scene.lights {
            out += self.light_sample(hit, v, kd, light.position, to_vec(light.intensity));
        }

        // soft shadows: average of m x m light samples
        for light in &scene.area_lights {
            let light = light.scaled(cfg.light_scale);
            let intensity = to_vec(light.intensity);
            if cfg.light_scale <= 0.0 {
                out += self.light_sample(hit, v, kd, light.center(), intensity);
                continue;
            }
            let n = cfg.light_n.max(1);
            let mut sum = Vec3::ZERO;
            for i in 0..n {
                for j in 0..n {
                    let (ju, jv) = if cfg.jitter { (self.rng.f32(), self.rng.f32()) } else { (0.5, 0.5) };
                    let (a, b) = ((i as f32 + ju) / n as f32, (j as f32 + jv) / n as f32);
                    sum += self.light_sample(hit, v, kd, light.point_at(a, b), intensity);
                }
            }
            out += sum / (n * n) as f32;
        }

        // glossy reflection
        let kr = m.reflectivity;
        if kr > 0.0 && depth < cfg.max_depth {
            let d = ray.direction().normalize();
            let dir = glossy_direction(reflect(d, hit.normal), hit.normal, m.roughness * cfg.gloss_scale, cfg.gloss_fix, &mut self.rng);
            let refl = self.trace(&Ray::new(hit.point, dir), depth + 1);
            out = out * (1.0 - kr) + refl * kr;
        }
        out
    }
}

/// Render into `film` (may be a crop). Each row has its own seed, so the result does not depend
/// on the thread count. Returns the number of rays traced.
pub fn render_distributed(camera: &Camera, scene: &Scene, film: &mut Film, cfg: &RenderConfig) -> u64 {
    let (w, h) = (film.width(), film.height());
    let next_row = AtomicU32::new(0);
    let total_rays = AtomicU64::new(0);
    let rows: Mutex<Vec<(u32, Vec<Color>)>> = Mutex::new(Vec::new());
    let n = cfg.aa.max(1);

    std::thread::scope(|scope| {
        for _ in 0..cfg.threads.max(1) {
            scope.spawn(|| {
                let mut pix = Vec::new();
                let mut lens = Vec::new();
                let seed_of = |y: u32| cfg.seed ^ ((y + cfg.y0) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                loop {
                    let y = next_row.fetch_add(1, Ordering::SeqCst);
                    if y >= h {
                        break;
                    }
                    // separate streams: sample positions vs shading
                    let mut pos_rng = Rng::new(seed_of(y));
                    let shade_rng = Rng::new(seed_of(y) ^ 0xD1B5_4A32_D192_ED03 ^ cfg.shade_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut wk = Worker { scene, cfg, rng: shade_rng, rays: 0 };
                    let mut row = Vec::with_capacity(w as usize);
                    for x in 0..w {
                        stratified(n, cfg.jitter, &mut pos_rng, &mut pix);
                        stratified(n, true, &mut pos_rng, &mut lens);
                        shuffle(&mut lens, &mut pos_rng);
                        let mut sum = Vec3::ZERO;
                        for k in 0..pix.len() {
                            let (px, py) = pix[k];
                            let s = ((x + cfg.x0) as f32 + px) / cfg.full_width as f32 * 2.0 - 1.0;
                            let t = 1.0 - ((y + cfg.y0) as f32 + py) / cfg.full_height as f32 * 2.0;
                            let ray = camera.get_ray_thin_lens(s, t, lens[k], cfg.aperture, cfg.focus);
                            sum += wk.trace(&ray, 0);
                        }
                        let c = sum / pix.len() as f32;
                        row.push(Color::new(c.x, c.y, c.z));
                    }
                    total_rays.fetch_add(wk.rays, Ordering::Relaxed);
                    rows.lock().unwrap().push((y, row));
                }
            });
        }
    });

    for (y, row) in rows.into_inner().unwrap() {
        for (x, c) in row.into_iter().enumerate() {
            film.set_pixel(x as u32, y, c);
        }
    }
    total_rays.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::plane::Plane;
    use crate::scene::AreaLight;
    use crate::sphere::Sphere;

    fn white() -> Color {
        Color::new(1.0, 1.0, 1.0)
    }

    /// Shade one floor point lit by an area light, with a sphere above it.
    fn shade_floor(cfg: &RenderConfig, x: f32) -> Vec3 {
        let mut s = Scene::new(Color::black(), Color::black());
        s.add(Plane::new(0.0, Material::lambert(white())));
        s.add(Sphere::new(Vec3::new(0.0, 2.0, 0.0), 0.5, Material::lambert(white())));
        s.add_area_light(AreaLight {
            corner: Vec3::new(-1.0, 6.0, -1.0),
            edge_u: Vec3::new(2.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 0.0, 2.0),
            intensity: white(),
        });
        let ray = Ray::new(Vec3::new(x, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = s.closest_hit(&ray, 1e-4, f32::INFINITY).unwrap();
        let mut w = Worker { scene: &s, cfg, rng: Rng::new(5), rays: 0 };
        w.shade(&ray, &hit, 0)
    }

    #[test]
    fn point_light_gives_a_hard_shadow_and_area_light_a_penumbra() {
        let hard = RenderConfig { light_scale: 0.0, ..RenderConfig::default() };
        let soft = RenderConfig { light_n: 8, ..RenderConfig::default() };
        let lit = shade_floor(&soft, 3.0).x; // far from the sphere's shadow: fully lit
        assert!(lit > 0.1);
        assert!(shade_floor(&hard, 0.0).x < 1e-4); // directly under the sphere: umbra
        // a point light jumps from dark to lit; an area light has a penumbra in between
        let (mut hard_mid, mut soft_mid) = (0, 0);
        for i in 0..60 {
            let x = 0.2 + i as f32 * 0.03;
            let (h, s) = (shade_floor(&hard, x).x, shade_floor(&soft, x).x);
            if h > 0.05 * lit && h < 0.95 * lit {
                hard_mid += 1;
            }
            if s > 0.05 * lit && s < 0.95 * lit {
                soft_mid += 1;
            }
        }
        assert_eq!(hard_mid, 0, "point light should have no penumbra");
        assert!(soft_mid >= 3, "area light should have a penumbra, got {soft_mid} samples");
    }

    #[test]
    fn zero_epsilon_causes_acne_and_the_fix_removes_it() {
        let cfg_fix = RenderConfig { light_scale: 0.0, shadow_eps: 1e-3, ..RenderConfig::default() };
        let cfg_bug = RenderConfig { shadow_eps: 0.0, ..cfg_fix.clone() };
        let mut s = Scene::new(Color::black(), Color::black());
        s.add(Plane::new(0.0, Material::lambert(white())));
        s.add(Sphere::new(Vec3::new(0.0, 1.0, 0.0), 1.0, Material::lambert(white())));
        s.add_area_light(AreaLight {
            corner: Vec3::new(3.0, 8.0, 3.0),
            edge_u: Vec3::new(1.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 0.0, 1.0),
            intensity: white(),
        });
        let count_dark = |cfg: &RenderConfig| {
            let mut dark = 0;
            for i in 0..400 {
                let a = i as f32 * 0.0157;
                let origin = Vec3::new(2.0 + a.cos() * 0.1, 1.5 + (a * 3.0).sin() * 0.2, 2.0 + a.sin() * 0.1);
                let ray = Ray::new(origin, (Vec3::new(0.7, 1.4, 0.7) - origin).normalize());
                if let Some(hit) = s.closest_hit(&ray, 1e-4, f32::INFINITY) {
                    let mut w = Worker { scene: &s, cfg, rng: Rng::new(1), rays: 0 };
                    let c = w.shade(&ray, &hit, 0);
                    let n_dot_l = hit.normal.dot((Vec3::new(3.5, 8.0, 3.5) - hit.point).normalize());
                    if n_dot_l > 0.3 && c.x < 0.05 {
                        dark += 1;
                    }
                }
            }
            dark
        };
        assert_eq!(count_dark(&cfg_fix), 0);
        assert!(count_dark(&cfg_bug) > 0, "eps = 0 should self-shadow somewhere");
    }

    #[test]
    fn glossy_fix_never_returns_a_ray_into_the_surface() {
        let mut rng = Rng::new(11);
        let n = Vec3::Y;
        let r = Vec3::new(1.0, 0.05, 0.0).normalize(); // grazing mirror direction
        let mut below_without_fix = 0;
        for _ in 0..500 {
            assert!(glossy_direction(r, n, 0.6, true, &mut rng).dot(n) > 0.0);
            if glossy_direction(r, n, 0.6, false, &mut rng).dot(n) <= 0.0 {
                below_without_fix += 1;
            }
        }
        assert!(below_without_fix > 50);
    }

    #[test]
    fn render_is_identical_for_any_thread_count() {
        let mut s = Scene::new(Color::new(0.5, 0.6, 0.8), Color::new(0.1, 0.1, 0.1));
        s.add(Plane::new(0.0, Material::lambert(white()).with_gloss(0.3, 0.1)));
        s.add(Sphere::new(Vec3::new(0.0, 1.0, 0.0), 1.0, Material::lambert(white())));
        s.add_area_light(AreaLight {
            corner: Vec3::new(-1.0, 6.0, 1.0),
            edge_u: Vec3::new(2.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 0.0, 2.0),
            intensity: white(),
        });
        let cam = Camera::new(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 0.8, 0.0), Vec3::Y, 40.0, 1.0);
        let run = |threads| {
            let cfg = RenderConfig { full_width: 24, full_height: 24, aa: 2, light_n: 2, aperture: 0.1, focus: 6.0, threads, ..RenderConfig::default() };
            let mut f = Film::new(24, 24);
            render_distributed(&cam, &s, &mut f, &cfg);
            (0..24).flat_map(|y| (0..24).map(move |x| (x, y))).map(|(x, y)| f.get_pixel(x, y)).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(3));
    }
}

//! Project D demo scene and command-line switches: `cargo run --release -- d --help`

use crate::camera::Camera;
use crate::distributed::{render_distributed, RenderConfig};
use crate::film::{Color, Film};
use crate::material::Material;
use crate::plane::Plane;
use crate::polymesh::PolyMesh;
use crate::scene::{AreaLight, Scene};
use crate::shape::Transform;
use crate::sphere::Sphere;
use crate::texture::Texture;
use glam::Vec3;

fn c(r: f32, g: f32, b: f32) -> Color {
    Color::new(r, g, b)
}

/// Icosahedron (20 flat triangles) with one face on y = 0. Returns (vertices, triangles, lowest y).
fn icosahedron_on_a_face() -> (Vec<Vec3>, Vec<[u32; 3]>, f32) {
    let t = (1.0 + 5.0_f32.sqrt()) / 2.0;
    let raw = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ];
    let tris: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let verts: Vec<Vec3> = raw.iter().map(|&(x, y, z)| Vec3::new(x, y, z).normalize()).collect();
    // rotate face 0 to the bottom
    let f = tris[0];
    let fnorm = ((verts[f[0] as usize] + verts[f[1] as usize] + verts[f[2] as usize]) / 3.0).normalize();
    let target = -Vec3::Y;
    let axis = fnorm.cross(target);
    let (s2, cosa) = (axis.dot(axis), fnorm.dot(target));
    let rot = |v: Vec3| v * cosa + axis.cross(v) + axis * (axis.dot(v) * (1.0 - cosa) / s2);
    let verts: Vec<Vec3> = verts.into_iter().map(rot).collect();
    let lowest = verts.iter().map(|v| v.y).fold(f32::INFINITY, f32::min);
    (verts, tris, lowest)
}

/// A flat-shaded `PolyMesh` gem resting on the floor at (x, z).
fn gem(center_xz: (f32, f32), radius: f32, yaw_deg: f32, material: Material) -> PolyMesh {
    let (vertices, triangles, lowest) = icosahedron_on_a_face();
    let xf = Transform::new(
        Vec3::new(center_xz.0, -lowest * radius, center_xz.1),
        Vec3::new(0.0, yaw_deg, 0.0),
        Vec3::splat(radius),
    );
    let mut m = PolyMesh::new(xf, material);
    m.vertices = vertices;
    m.triangles = triangles;
    m
}

/// 64x64 checker texture; each square is 1x1 world unit on the floor.
fn checker(light: Vec3, dark: Vec3) -> Texture {
    let mut texels = Vec::with_capacity(64 * 64);
    for y in 0..64 {
        for x in 0..64 {
            texels.push(if (x / 32 + y / 32) % 2 == 0 { light } else { dark });
        }
    }
    Texture::new(64, 64, texels)
}

/// The demo scene, its camera, and the focal distance that puts the blue sphere in focus.
pub fn hero_scene(aspect: f32) -> (Scene, Camera, f32) {
    let mut s = Scene::new(c(0.60, 0.70, 0.85), c(0.20, 0.20, 0.24));

    let tex = s.add_texture(checker(Vec3::new(0.90, 0.88, 0.82), Vec3::new(0.34, 0.37, 0.42)));
    s.add(Plane::new(
        0.0,
        Material::new(c(1.0, 1.0, 1.0), c(0.15, 0.15, 0.15), 30.0)
            .with_texture(tex)
            .with_gloss(0.14, 0.04),
    ));

    // Three big spheres with increasing roughness (sharp mirror-ish, glossy, blurry), spaced unevenly
    // in x and in depth. The blue one is the focal plane.
    let ks = c(0.7, 0.7, 0.7);
    s.add(Sphere::new(Vec3::new(-3.0, 1.0, -0.3), 1.0,
        Material::new(c(0.80, 0.12, 0.10), ks, 90.0).with_gloss(0.38, 0.02)));
    s.add(Sphere::new(Vec3::new(-0.6, 1.0, -0.5), 1.0,
        Material::new(c(0.12, 0.28, 0.82), ks, 90.0).with_gloss(0.48, 0.12)));
    s.add(Sphere::new(Vec3::new(3.2, 1.15, -1.0), 1.15,
        Material::new(c(0.92, 0.70, 0.22), ks, 60.0).with_gloss(0.55, 0.30)));

    // Smaller spheres at irregular positions and sizes, behind the focal plane (depth-of-field gradient) ...
    let small = [
        (Vec3::new(-6.8, 0.5, -4.2), 0.5, c(0.85, 0.35, 0.55)),
        (Vec3::new(0.9, 0.35, -2.6), 0.35, c(0.25, 0.60, 0.75)),
        (Vec3::new(7.5, 0.45, -6.5), 0.45, c(0.90, 0.55, 0.15)),
    ];
    for (p, r, col) in small {
        s.add(Sphere::new(p, r, Material::new(col, ks, 50.0).with_gloss(0.2, 0.05)));
    }
    // ... and two in front of the focal plane (foreground blur).
    s.add(Sphere::new(Vec3::new(-1.9, 0.5, 3.8), 0.5,
        Material::new(c(0.20, 0.70, 0.62), ks, 120.0).with_gloss(0.30, 0.02)));
    s.add(Sphere::new(Vec3::new(1.5, 0.35, 2.9), 0.35,
        Material::new(c(0.75, 0.75, 0.80), ks, 100.0).with_gloss(0.45, 0.03)));

    // One triangle mesh (20 flat facets) so the effects are shown on a PolyMesh as well as on spheres.
    s.add(gem((0.4, 1.8), 0.55, 20.0, Material::new(c(0.55, 0.30, 0.80), ks, 120.0).with_gloss(0.30, 0.02)));

    // One rectangular area light up and to the left, 2.6 x 2.6.
    let size = 2.6;
    let center = Vec3::new(-5.0, 4.8, 3.0);
    s.add_area_light(AreaLight {
        corner: center - Vec3::new(size / 2.0, 0.0, size / 2.0),
        edge_u: Vec3::new(size, 0.0, 0.0),
        edge_v: Vec3::new(0.0, 0.0, size),
        intensity: c(1.0, 0.96, 0.88),
    });

    let cam = Camera::new(Vec3::new(0.0, 2.2, 8.0), Vec3::new(0.0, 0.9, 0.0), Vec3::Y, 38.0, aspect);
    let focus = cam.depth_of(Vec3::new(-0.6, 1.0, -0.5));
    (s, cam, focus)
}

const HELP: &str = "\
cargo run --release -- d [options]
  --out PATH         output PNG (default images/out.png)
  --width N --height N   full image size (default 1280 x 720)
  --crop X,Y,W,H     render only this window of the full image
  --aa N             N x N jittered samples per pixel (default 4; 1 + --jitter off = plain Whitted)
  --jitter on|off    jitter pixel and light samples inside their cells (default on)
  --light-n N        N x N shadow rays per hit (default 4)
  --light-scale S    scale the area light about its centre; 0 = point light, hard shadows (default 1)
  --aperture R       thin-lens radius; 0 = pinhole (default 0.15)
  --focus D          focal-plane distance (default: the blue sphere)
  --gloss G          multiplies every roughness; 0 = sharp mirrors (default 1)
  --gloss-fix on|off resample reflection rays that point into the surface (default on)
  --shadow-eps E     shadow-ray t_min; 0 shows shadow acne (default 0.001)
  --depth N          reflection depth (default 3)
  --threads N        worker threads (default: all cores)
  --seed N           seed for pixel / lens sample positions (default 1)
  --shade-seed N     extra seed for light-sample and glossy randomness only (default 0)
";

fn flag(v: &str, name: &str) -> bool {
    match v {
        "on" | "true" | "1" => true,
        "off" | "false" | "0" => false,
        _ => panic!("--{name} expects on or off, got {v:?}"),
    }
}

pub fn run(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{HELP}");
        return;
    }
    let (mut out, mut width, mut height) = ("images/out.png".to_string(), 1280u32, 720u32);
    let mut crop: Option<(u32, u32, u32, u32)> = None;
    let mut cfg = RenderConfig { aperture: 0.15, ..RenderConfig::default() };
    let mut focus: Option<f32> = None;

    let mut it = args.iter();
    while let Some(k) = it.next() {
        let v = it.next().unwrap_or_else(|| panic!("{k} needs a value (try --help)"));
        let num = |name: &str| -> f32 { v.parse().unwrap_or_else(|_| panic!("{name}: bad number {v:?}")) };
        match k.as_str() {
            "--out" => out = v.clone(),
            "--width" => width = num("--width") as u32,
            "--height" => height = num("--height") as u32,
            "--crop" => {
                let p: Vec<u32> = v.split(',').map(|x| x.parse().expect("--crop X,Y,W,H")).collect();
                assert_eq!(p.len(), 4, "--crop X,Y,W,H");
                crop = Some((p[0], p[1], p[2], p[3]));
            }
            "--aa" => cfg.aa = num("--aa") as u32,
            "--jitter" => cfg.jitter = flag(v, "jitter"),
            "--light-n" => cfg.light_n = num("--light-n") as u32,
            "--light-scale" => cfg.light_scale = num("--light-scale"),
            "--aperture" => cfg.aperture = num("--aperture"),
            "--focus" => focus = Some(num("--focus")),
            "--gloss" => cfg.gloss_scale = num("--gloss"),
            "--gloss-fix" => cfg.gloss_fix = flag(v, "gloss-fix"),
            "--shadow-eps" => cfg.shadow_eps = num("--shadow-eps"),
            "--depth" => cfg.max_depth = num("--depth") as u32,
            "--threads" => cfg.threads = num("--threads") as usize,
            "--seed" => cfg.seed = num("--seed") as u64,
            "--shade-seed" => cfg.shade_seed = num("--shade-seed") as u64,
            _ => panic!("unknown option {k} (try --help)"),
        }
    }

    let (scene, cam, auto_focus) = hero_scene(width as f32 / height as f32);
    cfg.focus = focus.unwrap_or(auto_focus);
    cfg.full_width = width;
    cfg.full_height = height;
    let (cx, cy, cw, ch) = crop.unwrap_or((0, 0, width, height));
    assert!(cx + cw <= width && cy + ch <= height, "crop must fit inside {width}x{height}");
    cfg.x0 = cx;
    cfg.y0 = cy;

    if let Some(dir) = std::path::Path::new(&out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut film = Film::new(cw, ch);
    let t0 = std::time::Instant::now();
    let rays = render_distributed(&cam, &scene, &mut film, &cfg);
    let secs = t0.elapsed().as_secs_f64();
    film.save_png(&out).expect("failed to save png");
    println!(
        "RESULT out={out} size={cw}x{ch} full={width}x{height} aa={} jitter={} light_n={} light_scale={} aperture={} gloss={} eps={} threads={} seconds={:.2} rays={} Mrays_per_s={:.2}",
        cfg.aa, cfg.jitter, cfg.light_n, cfg.light_scale, cfg.aperture, cfg.gloss_scale, cfg.shadow_eps,
        cfg.threads, secs, rays, rays as f64 / secs / 1e6
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icosahedron_sits_flat_on_the_floor() {
        let (v, t, lowest) = icosahedron_on_a_face();
        assert_eq!((v.len(), t.len()), (12, 20));
        // the three vertices of the bottom face share the lowest y
        let bottom = v.iter().filter(|p| (p.y - lowest).abs() < 1e-4).count();
        assert_eq!(bottom, 3);
        for p in &v {
            assert!((p.length() - 1.0).abs() < 1e-4);
        }
    }
}

// Stage 3 driver: PolyMesh (indexed triangle mesh) + .obj loader.
//   cargo run --release            -> stage 3 images (mesh tests, .obj model, 3-camera scene)
//   cargo run --release -- stage2  -> the four stage 2 sphere images
//   cargo run --release            -> textured Earth globe (output/earth.png)
//   cargo run --release -- stage3  -> the stage 3 images
//   cargo run --release -- d ...   -> project D: distributed ray tracing (see demo_d.rs)
// Everything is written to ./output.

mod camera;
mod demo_d;
mod distributed;
mod film;
mod material;
mod obj;
mod plane;
mod polymesh;
mod ray;
mod render;
mod sampling;
mod scene;
mod shape;
mod sphere;
mod texture;

use camera::Camera;
use film::{Color, Film};
use glam::Vec3;
use material::Material;
use plane::Plane;
use render::render;
use scene::Scene;
use shape::Transform;
use sphere::Sphere;
use texture::Texture;

const WIDTH: u32 = 1024;
const HEIGHT: u32 = 768;

fn c(r: f32, g: f32, b: f32) -> Color {
    Color::new(r, g, b)
}

/// Four unit spheres resting on the ground plane (y = 0), staggered in depth.
fn add_four_spheres(scene: &mut Scene, mats: [Material; 4]) {
    let spots = [
        Vec3::new(-3.3, 1.0, 0.6),
        Vec3::new(-1.1, 1.0, -0.7),
        Vec3::new(1.1, 1.0, 0.5),
        Vec3::new(3.3, 1.0, -0.6),
    ];
    for (pos, m) in spots.iter().zip(mats.iter()) {
        scene.add(Sphere::new(*pos, 1.0, *m));
    }
}

fn camera(eye: Vec3, target: Vec3, fov: f32) -> Camera {
    Camera::new(
        eye,
        target,
        Vec3::new(0.0, 1.0, 0.0),
        fov,
        WIDTH as f32 / HEIGHT as f32,
    )
}

/// Image 1: Lambert only (no specular). Warm key light + cool fill light.
fn scene_lambert() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.55, 0.65, 0.80), c(0.15, 0.15, 0.18));
    s.add(Plane::new(0.0, Material::lambert(c(0.65, 0.65, 0.62))));
    add_four_spheres(
        &mut s,
        [
            Material::lambert(c(0.85, 0.12, 0.12)),
            Material::lambert(c(0.12, 0.65, 0.25)),
            Material::lambert(c(0.15, 0.30, 0.90)),
            Material::lambert(c(0.92, 0.72, 0.15)),
        ],
    );
    s.add_light(Vec3::new(5.0, 7.0, 5.0), c(0.95, 0.82, 0.65));
    s.add_light(Vec3::new(-7.0, 3.5, 4.0), c(0.30, 0.38, 0.55));
    (
        s,
        camera(Vec3::new(0.0, 3.2, 10.5), Vec3::new(0.0, 0.8, 0.0), 40.0),
    )
}

/// Image 2: Blinn-Phong, glossy colored spheres, white key + orange side light.
fn scene_blinn_phong() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.60, 0.60, 0.62), c(0.12, 0.12, 0.14));
    s.add(Plane::new(
        0.0,
        Material::new(c(0.55, 0.55, 0.58), c(0.15, 0.15, 0.15), 40.0),
    ));
    let ks = c(0.7, 0.7, 0.7);
    add_four_spheres(
        &mut s,
        [
            Material::new(c(0.05, 0.55, 0.60), ks, 90.0),
            Material::new(c(0.50, 0.15, 0.70), ks, 40.0),
            Material::new(c(0.90, 0.35, 0.08), ks, 150.0),
            Material::new(c(0.80, 0.80, 0.82), c(0.9, 0.9, 0.9), 300.0),
        ],
    );
    s.add_light(Vec3::new(-5.0, 8.0, 6.0), c(0.85, 0.85, 0.85));
    s.add_light(Vec3::new(7.0, 4.0, 1.0), c(0.65, 0.40, 0.18));
    (
        s,
        camera(Vec3::new(6.0, 4.5, 9.5), Vec3::new(0.0, 0.7, 0.0), 42.0),
    )
}

/// Image 3: dusk. Magenta + cyan lights; two Lambert and two Blinn-Phong spheres.
fn scene_dusk() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.05, 0.04, 0.10), c(0.06, 0.06, 0.09));
    s.add(Plane::new(
        0.0,
        Material::new(c(0.25, 0.25, 0.30), c(0.35, 0.35, 0.35), 60.0),
    ));
    let pale = c(0.85, 0.85, 0.85);
    add_four_spheres(
        &mut s,
        [
            Material::lambert(pale),
            Material::new(pale, c(0.9, 0.9, 0.9), 120.0),
            Material::lambert(pale),
            Material::new(pale, c(0.9, 0.9, 0.9), 40.0),
        ],
    );
    s.add_light(Vec3::new(-6.0, 3.5, 4.0), c(0.95, 0.20, 0.70));
    s.add_light(Vec3::new(6.0, 3.0, 3.5), c(0.15, 0.70, 0.95));
    (
        s,
        camera(Vec3::new(0.0, 1.8, 9.5), Vec3::new(0.0, 0.9, 0.0), 42.0),
    )
}

/// Image 4: four identical red spheres; only the shininess changes.
fn scene_shininess() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.55, 0.57, 0.60), c(0.12, 0.12, 0.12));
    s.add(Plane::new(0.0, Material::lambert(c(0.55, 0.55, 0.55))));
    let red = c(0.78, 0.10, 0.10);
    let ks = c(0.7, 0.7, 0.7);
    add_four_spheres(
        &mut s,
        [
            Material::new(red, ks, 4.0),
            Material::new(red, ks, 20.0),
            Material::new(red, ks, 80.0),
            Material::new(red, ks, 400.0),
        ],
    );
    s.add_light(Vec3::new(-4.0, 7.0, 6.0), c(0.75, 0.75, 0.75));
    s.add_light(Vec3::new(6.0, 5.0, 5.0), c(0.35, 0.35, 0.35));
    (
        s,
        camera(Vec3::new(0.0, 3.0, 10.5), Vec3::new(0.0, 0.8, 0.0), 40.0),
    )
}

///stage 3

fn identity() -> Transform {
    Transform::new(Vec3::ZERO, Vec3::ZERO, Vec3::ONE)
}

/// Step 3: hard-coded meshes. Left: pyramid (hard edges, 4 normals at the apex).
/// Middle: a curved strip of 16 triangles with shared vertex normals (smooth).
/// Right: the same strip with its normals removed (flat shaded) for comparison.
fn scene_mesh_test() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.55, 0.65, 0.80), c(0.15, 0.15, 0.18));
    s.add(Plane::new(0.0, Material::lambert(c(0.65, 0.65, 0.62))));
    let ks = c(0.5, 0.5, 0.5);
    s.add(polymesh::pyramid(
        Transform::new(
            Vec3::new(-3.6, 0.0, 0.0),
            Vec3::new(0.0, 25.0, 0.0),
            Vec3::splat(1.4),
        ),
        Material::new(c(0.85, 0.35, 0.15), ks, 40.0),
    ));
    let strip_mat = Material::new(c(0.20, 0.45, 0.85), ks, 60.0);
    let place = |x: f32| {
        Transform::new(
            Vec3::new(x, 0.0, 0.0),
            Vec3::new(0.0, -30.0, 0.0),
            Vec3::splat(1.3),
        )
    };
    s.add(polymesh::curved_strip(place(0.4), strip_mat));
    let mut flat = polymesh::curved_strip(place(3.6), strip_mat);
    flat.normal_indices.clear(); // no vertex normals -> face normals
    s.add(flat);
    s.add_light(Vec3::new(5.0, 7.0, 6.0), c(0.95, 0.82, 0.65));
    s.add_light(Vec3::new(-7.0, 3.5, 4.0), c(0.30, 0.38, 0.55));
    (
        s,
        camera(Vec3::new(0.0, 3.0, 11.0), Vec3::new(0.0, 0.9, 0.0), 40.0),
    )
}

/// Step 4: a model read from an .obj file: Spot the cow (Keenan Crane, public domain / CC0).
/// spot.obj has positions only (no vn), so smooth vertex normals are computed after loading.
fn scene_obj_model() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.55, 0.65, 0.80), c(0.15, 0.15, 0.18));
    s.add(Plane::new(0.0, Material::lambert(c(0.65, 0.65, 0.62))));
    let mat = Material::new(c(0.85, 0.80, 0.72), c(0.25, 0.25, 0.25), 30.0);
    // Spot is about 1.7 tall with its lowest point at y = -0.737: scale up and lift onto the floor
    let scale = 2.6;
    let xf = Transform::new(
        Vec3::new(0.0, 0.737 * scale, 0.0),
        Vec3::new(0.0, SPOT_YAW, 0.0),
        Vec3::splat(scale),
    );
    let mut mesh = obj::load_obj(&asset("spot.obj"), xf, mat).expect("failed to load spot.obj");
    if mesh.normal_indices.is_empty() {
        mesh.compute_vertex_normals(); // files without vn
    }
    println!(
        "spot.obj: {} vertices, {} triangles, {} normals",
        mesh.vertices.len(),
        mesh.triangles.len(),
        mesh.normals.len()
    );
    s.add(mesh);
    s.add_light(Vec3::new(5.0, 7.0, 5.0), c(0.95, 0.82, 0.65));
    s.add_light(Vec3::new(-7.0, 3.5, 4.0), c(0.30, 0.38, 0.55));
    (
        s,
        camera(Vec3::new(0.0, 3.5, 9.5), Vec3::new(0.0, 2.0, 0.0), 40.0),
    )
}

const SPOT_YAW: f32 = 215.0; // degrees: turn Spot so we see him three-quarter view

fn asset(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join(name)
}

/// Step 5: vase + table + backdrop exported from the modeler (vase.obj, your Blender export),
/// rendered from three cameras. .obj files carry no lights or cameras, so
/// those are defined here (copy the positions from your modeler; both use Y-up).
fn scene_vase(cam: usize) -> (Scene, Camera) {
    let mut s = Scene::new(c(0.02, 0.02, 0.03), c(0.14, 0.14, 0.16));
    let mesh = obj::load_obj(
        &asset("vase.obj"),
        identity(),
        Material::lambert(c(0.7, 0.7, 0.7)),
    )
    .expect("failed to load vase.obj");
    println!(
        "vase.obj: {} vertices, {} triangles, {} normals",
        mesh.vertices.len(),
        mesh.triangles.len(),
        mesh.normals.len()
    );
    s.add(mesh);
    s.add_light(Vec3::new(4.5, 6.0, 5.0), c(0.70, 0.62, 0.50)); // key (warm)
    s.add_light(Vec3::new(-5.0, 3.5, 4.0), c(0.28, 0.33, 0.45)); // fill (cool)
    s.add_light(Vec3::new(0.5, 4.5, -1.5), c(0.30, 0.28, 0.24)); // rim from behind
    let target = Vec3::new(0.0, 1.5, 0.0);
    let eye = [
        Vec3::new(0.0, 2.6, 7.0),
        Vec3::new(-5.5, 3.2, 4.8),
        Vec3::new(4.0, 5.5, 5.0),
    ][cam];
    (s, camera(eye, target, 38.0))
}

/// Earth texture on a sphere, lit by one point light.
fn scene_earth() -> (Scene, Camera) {
    let mut s = Scene::new(c(0.0, 0.0, 0.0), c(0.07, 0.07, 0.09));
    let earth = Texture::load(&asset("earth-map.jpg")).expect("failed to load earth-map.jpg");
    let tex = s.add_texture(earth);
    let mat = Material::new(c(1.0, 1.0, 1.0), c(0.35, 0.35, 0.35), 60.0).with_texture(tex);
    s.add(Sphere::new(Vec3::ZERO, 1.0, mat));
    s.add_light(Vec3::new(-5.0, 3.5, -6.0), c(1.0, 0.98, 0.94));
    // the map's center (longitude 0) faces -x, so look at the globe from the -x side
    (s, camera(Vec3::new(-3.45, 0.7, 0.9), Vec3::ZERO, 38.0))
}

fn run(out_dir: &std::path::Path, name: &str, scene: Scene, cam: Camera) {
    println!("{cam}");
    let mut film = Film::new(WIDTH, HEIGHT);
    let t0 = std::time::Instant::now();
    render(&cam, &scene, &mut film);
    let path = out_dir.join(name);
    film.save_png(path.to_str().expect("non-utf8 path"))
        .expect("failed to save png");
    println!(
        "wrote {} ({:.1}s)",
        path.display(),
        t0.elapsed().as_secs_f32()
    );
}

fn main() {
    // Project D (distributed ray tracing): `cargo run --release -- d --help`
    if std::env::args().nth(1).as_deref() == Some("d") {
        let rest: Vec<String> = std::env::args().skip(2).collect();
        demo_d::run(&rest);
        return;
    }

    let out_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("output");
    std::fs::create_dir_all(&out_dir).expect("could not create output directory");

    if std::env::args().nth(1).as_deref() == Some("stage2") {
        let jobs: [(&str, fn() -> (Scene, Camera)); 4] = [
            ("1.png", scene_lambert),
            ("2.png", scene_blinn_phong),
            ("3.png", scene_dusk),
            ("4.png", scene_shininess),
        ];
        for (name, build) in jobs.iter() {
            let (scene, cam) = build();
            run(&out_dir, name, scene, cam);
        }
        return;
    }

    if std::env::args().nth(1).as_deref() != Some("stage3") {
        let (s, cam) = scene_earth();
        run(&out_dir, "earth.png", s, cam);
        return;
    }

    let (s, cam) = scene_mesh_test();
    run(&out_dir, "mesh_test.png", s, cam);
    let (s, cam) = scene_obj_model();
    run(&out_dir, "obj_model.png", s, cam);
    for i in 0..3 {
        let (s, cam) = scene_vase(i);
        run(&out_dir, &format!("vase_cam{}.png", i + 1), s, cam);
    }
}

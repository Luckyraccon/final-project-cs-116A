# CS 116A Final Project: Distributed Ray Tracing (Project D)

Soft shadows, depth of field, glossy reflection and jittered anti-aliasing, added to my course
ray tracer (Rust, `glam`, `image`). Solo project.

**Builds on lectures:** Sampling and Distributed Ray Tracing, Mesh Rendering (one flat-shaded icosahedron
`PolyMesh` in the scene), Texture Mapping (the checker floor is an image texture). Video: _<link to Canvas upload>_

## Build and run

```
cargo build --release
cargo test --release                       # 51 tests 
./target/release/raytracer d --out images/hero.png            # default settings
./target/release/raytracer d --help                           # every switch
```
`cargo run --release` with no arguments still renders your earlier stages exactly as before
(`stage2`, `stage3`). Every effect is a switch, so the same scene and camera render with it off and on:

| switch | effect |
|---|---|
| `--aa N --jitter on/off` | N x N jittered sub-pixel samples (off = regular grid) |
| `--light-n N --light-scale S` | N x N shadow rays on a rectangular area light; `S = 0` is a point light (hard shadows) |
| `--aperture R --focus D` | thin-lens camera |
| `--gloss G --gloss-fix on/off` | scales every material's roughness; resample reflection rays that point into the surface |
| `--shadow-eps E` | shadow-ray `t_min`; `0` reproduces shadow acne |

## Where the technique lives

| file | what |
|---|---|
| `src/distributed.rs` | the renderer: per-pixel sample loop, area-light soft shadows, glossy reflection, threads |
| `src/sampling.rs` | RNG, `stratified` (jittered grid), `shuffle`, `concentric_disk`, `in_unit_sphere` |
| `src/camera.rs` | `get_ray_thin_lens` and `depth_of` (added to the existing camera) |
| `src/scene.rs` | `AreaLight` (rectangle; `scaled(0)` collapses to a point light) |
| `src/material.rs` | `reflectivity`, `roughness`, `with_gloss` (default 0, so old scenes are unchanged) |
| `src/demo_d.rs` | the demo scene (nine spheres of different sizes at uneven positions, plus one 20-triangle `PolyMesh` gem) and the command line |

`CHANGES_TO_EXISTING_FILES.diff` is the complete diff against my original files (3 lines removed, 98 added;
the rest is new code): `Shape` gained a `Sync` bound so threads can share the scene, and `Plane` now
returns uv = (x, z)/2 so it can carry a texture. `shade_pixel` and `render` are untouched.

### The math, in my words
* *Pixels.* Pixel (x, y) becomes an n x n grid of cells; sample k is a random point inside cell k. Averaging n² rays estimates the pixel's area integral; jitter turns aliasing into noise (Cook 1986).
* *Soft shadows.* An area light is the integral of point lights over a rectangle. I split the rectangle into m x m cells, take one random point `corner + a*edge_u + b*edge_v` per cell, cast a shadow ray to each, and average the Blinn-Phong terms. The penumbra is the fraction of the light that is visible.
* *Depth of field.* The pinhole ray through the pixel is extended to the focal plane (`eye + dir*focus`, `dir` scaled so its component along the view axis is 1). The origin moves to a random point on a lens disk of radius `aperture` (square -> disk with the concentric map), and the ray is re-aimed at the same focal-plane point. Points on that plane stay sharp; others blur.
* *Glossy reflection.* Mirror direction `r = d - 2(d.n)n`, perturbed to `normalize(r + roughness * p)` with `p` a random point in the unit ball. A perturbed ray can point into the surface; those are resampled (the fix).
* *Shading.* `out*(1-kr) + reflected*kr`, recursion depth 3. Light has no distance falloff (like the course `shade_pixel`).

## Reproducing the images

Every run writes one PNG and prints a `RESULT` line with its seconds and ray count. Run these from the
repository root after `cargo build --release`. `OFF` means the effect is off: hard shadows, pinhole camera, sharp mirrors.

```
R=./target/release/raytracer
OFF="--light-scale 0 --aperture 0 --gloss 0"

# Hero image (about 2-5 minutes)
$R d --width 1920 --height 1080 --aa 6 --light-n 5 --out images/hero.png

# Before / after, same camera and scene
$R d --aa 1 --jitter off $OFF                      --out images/aa_before.png       # anti-aliasing
$R d --aa 4 $OFF                                   --out images/aa_after.png        # also the "before" for the next three
$R d --aa 4 --light-n 6 --aperture 0 --gloss 0     --out images/shadow_after.png    # soft shadows
$R d --aa 4 --light-scale 0 --aperture 0.15 --gloss 0 --out images/dof_after.png    # depth of field
$R d --aa 4 --light-scale 0 --aperture 0 --gloss 1 --out images/gloss_after.png     # glossy reflection

# Bug images, each with its fix
$R d --aa 2 --light-n 4 --aperture 0 --gloss 0 --shadow-eps 0     --out images/bug_acne.png
$R d --aa 2 --light-n 4 --aperture 0 --gloss 0                    --out images/bug_acne_fixed.png
$R d --aa 4 --light-n 3 --aperture 0 --gloss 0 --jitter off       --out images/bug_banding.png
$R d --aa 4 --light-n 3 --aperture 0 --gloss 0                    --out images/bug_banding_fixed.png
```
Default size is 1280x720; `images/` is created if missing. Noise vs shadow rays: render the same
`--crop 560,400,480,260 --aa 1 $OFF` window with `--light-n 1`, `4` and `16` (and `--light-scale 1`).

## Measurement

Each run's `RESULT` line gives the time, rays traced and thread count. Numbers from my runs (release build, f32, 2 cores, Xeon @ 2.1 GHz),
measured on the scene before the mesh gem was added back, so re-run to refresh them:

* Hero: 1920x1080, 36 samples/pixel, 25 shadow rays/hit, 2 threads: 121 s, 1.96 billion rays (16 Mrays/s).
* 960x540, all effects on (`--width 960 --height 540 --aa 2 --light-n 4`): 4.58 s with `--threads 1` vs 2.36 s with `--threads 2` (median of 3 runs, 1.94x); the two images are byte-identical.
* Cost on the 16-sample base (3.5 s at 1280x720): area-light shadows with 36 rays/hit cost 33.0 s; depth of field and glossy reflection add under 0.2 s each.

## Limitations (honest notes)

* The glossy "below the horizon" fix is covered by a unit test (`glossy_fix_never_returns_a_ray_into_the_surface`), but its effect is too subtle in this scene to make a good bug image, so the bug images are acne and banding.
* Only 2 cores were available, so thread scaling beyond 2 was not measured. The one mesh has 20 triangles and uses the existing linear search (no BVH).
* The bounce light is Whitted-style (reflection only, no diffuse interreflection), and the sky is a constant color.

## Academic references

1. R. L. Cook, T. Porter, L. Carpenter. "Distributed ray tracing." SIGGRAPH 1984. doi:10.1145/964965.808590. *Basis of the whole project: distributing rays over the pixel, light, lens and reflection lobe (`distributed.rs`, `get_ray_thin_lens`).*
2. R. L. Cook. "Stochastic sampling in computer graphics." ACM TOG 5(1), 1986. doi:10.1145/7529.8927. *Why jittered samples replace aliasing/banding with noise (`stratified`; `bug_banding` images).*
3. D. P. Mitchell. "Generating antialiased images at low sampling densities." SIGGRAPH 1987. doi:10.1145/37401.37410. *Guides the low-sample-count behaviour and the noise-vs-samples measurement.*
4. M. Pharr, W. Jakob, G. Humphreys. *Physically Based Rendering: From Theory to Implementation*, 4th ed., MIT Press, 2023, chapters 5 and 8. https://pbr-book.org. *Area-light sampling, lens model, sampling the square and disk.*
5. P. Shirley, K. Chiu. "A low distortion map between disk and square." J. Graphics Tools 2(3), 1997. *The concentric disk map in `sampling.rs`.*
6. T. Whitted. "An improved illumination model for shaded display." CACM 23(6), 1980. *The base renderer this extends.*

No third-party assets: the floor texture, spheres and gem are all generated in code.

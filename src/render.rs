use crate::camera::Camera;
use crate::film::Film;
use crate::material::shade_pixel;
use crate::scene::Scene;

/// Fire one ray per pixel through the camera's viewplane and shade it.
/// s and t are normalized to [-1, 1]; we flip t so image row 0 is the
/// top of the screen.
pub fn render(camera: &Camera, scene: &Scene, film: &mut Film) {
    let w = film.width();
    let h = film.height();

    for y in 0..h {
        for x in 0..w {
            let s = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
            let t = 1.0 - (y as f32 + 0.5) / h as f32 * 2.0; // flip vertical

            let ray = camera.get_ray(s, t);
            let color = match scene.closest_hit(&ray, 1e-4, f32::INFINITY) {
                Some(hit) => shade_pixel(scene, &ray, &hit),
                None => scene.background,
            };
            film.set_pixel(x, y, color);
        }
    }
}

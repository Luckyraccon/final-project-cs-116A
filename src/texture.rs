// Image texture, simplified from the lecture's texture.rs.

use glam::{Vec2, Vec3};
use std::path::Path;

pub struct Texture {
    w: usize,
    h: usize,
    texels: Vec<Vec3>, // row 0 = top of the image
}

impl Texture {
    pub fn new(w: usize, h: usize, texels: Vec<Vec3>) -> Self {
        assert_eq!(texels.len(), w * h);
        Texture { w, h, texels }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let img = image::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut texels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x as u32, y as u32).0;
                texels.push(Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 255.0);
            }
        }
        Ok(Texture::new(w, h, texels))
    }

    fn texel(&self, x: i32, y: i32) -> Vec3 {
        // REPEAT wrap
        let x = x.rem_euclid(self.w as i32) as usize; // rem_euclid: never negative
        let y = y.rem_euclid(self.h as i32) as usize;
        self.texels[y * self.w + x]
    }

    #[allow(dead_code)]
    pub fn sample_nearest(&self, uv: Vec2) -> Vec3 {
        self.texel(
            (uv.x * self.w as f32).floor() as i32,
            (uv.y * self.h as f32).floor() as i32,
        )
    }

    pub fn sample_bilinear(&self, uv: Vec2) -> Vec3 {
        let (x, y) = (uv.x * self.w as f32 - 0.5, uv.y * self.h as f32 - 0.5); // from texel centers
        let (s, t) = (x - x.floor(), y - y.floor());
        let (i, j) = (x.floor() as i32, y.floor() as i32);
        let top = self.texel(i, j).lerp(self.texel(i + 1, j), s);
        let bot = self.texel(i, j + 1).lerp(self.texel(i + 1, j + 1), s);
        top.lerp(bot, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 2 x 2:  red green / blue white (top row first)
    fn tex() -> Texture {
        Texture::new(
            2,
            2,
            vec![
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
            ],
        )
    }

    #[test]
    fn nearest_picks_the_texel_under_uv() {
        let t = tex();
        assert_eq!(t.sample_nearest(Vec2::new(0.25, 0.25)), Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(t.sample_nearest(Vec2::new(0.75, 0.25)), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(t.sample_nearest(Vec2::new(0.25, 0.75)), Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn bilinear_is_exact_at_centers_and_blends_in_between() {
        let t = tex();
        assert_eq!(t.sample_bilinear(Vec2::new(0.25, 0.25)), Vec3::new(1.0, 0.0, 0.0));
        let m = t.sample_bilinear(Vec2::new(0.5, 0.5));
        assert!((m - Vec3::splat(0.5)).length() < 1e-5);
    }
}

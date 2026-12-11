use image::{ImageResult, Rgb, RgbImage};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    r: f32,
    g: f32,
    b: f32,
}

impl Color {
    pub fn new(r: f32, g: f32, b: f32) -> Self {
        Color { r, g, b }
    }

    pub fn black() -> Self {
        Color::new(0.0, 0.0, 0.0)
    }

    pub fn r(&self) -> f32 {
        self.r
    }
    pub fn g(&self) -> f32 {
        self.g
    }
    pub fn b(&self) -> f32 {
        self.b
    }

    pub fn to_rgb8(self) -> [u8; 3] {
        let clamp = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [clamp(self.r), clamp(self.g), clamp(self.b)]
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Color({:.3}, {:.3}, {:.3})", self.r, self.g, self.b)
    }
}

pub struct Film {
    width: u32,
    height: u32,
    pixels: Vec<Color>,
}

impl Film {
    pub fn new(width: u32, height: u32) -> Self {
        Film {
            width,
            height,
            pixels: vec![Color::black(); (width * height) as usize],
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }

    fn index(&self, x: u32, y: u32) -> usize {
        assert!(x < self.width && y < self.height, "pixel out of bounds");
        (y * self.width + x) as usize
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, color: Color) {
        let i = self.index(x, y);
        self.pixels[i] = color;
    }

    pub fn get_pixel(&self, x: u32, y: u32) -> Color {
        self.pixels[self.index(x, y)]
    }

    pub fn clear(&mut self, color: Color) {
        for p in self.pixels.iter_mut() {
            *p = color;
        }
    }

    pub fn save_png(&self, path: &str) -> ImageResult<()> {
        let mut img = RgbImage::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                img.put_pixel(x, y, Rgb(self.get_pixel(x, y).to_rgb8()));
            }
        }
        img.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_and_get_pixel_roundtrip() {
        let mut film = Film::new(4, 4);
        let red = Color::new(1.0, 0.0, 0.0);
        film.set_pixel(2, 1, red);
        assert_eq!(film.get_pixel(2, 1), red);
        assert_eq!(film.get_pixel(0, 0), Color::black());
    }

    #[test]
    fn clamps_out_of_range_colors() {
        let c = Color::new(-0.5, 2.0, 0.5);
        assert_eq!(c.to_rgb8(), [0, 255, 128]);
    }

    #[test]
    fn save_and_reload_png_matches_pixels() {
        let mut film = Film::new(3, 2);
        film.clear(Color::new(0.0, 0.0, 0.0));
        film.set_pixel(0, 0, Color::new(1.0, 0.0, 0.0));
        film.set_pixel(2, 1, Color::new(0.0, 1.0, 0.0));

        let path = std::env::temp_dir().join("film_test.png");
        let path_str = path.to_str().unwrap();
        film.save_png(path_str).expect("save should succeed");

        let loaded = image::open(path_str)
            .expect("reload should succeed")
            .to_rgb8();
        assert_eq!(loaded.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(loaded.get_pixel(2, 1).0, [0, 255, 0]);
        assert_eq!(loaded.get_pixel(1, 0).0, [0, 0, 0]);

        let _ = std::fs::remove_file(path);
    }
}

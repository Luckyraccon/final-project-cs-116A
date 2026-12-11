use crate::film::Color;
use crate::ray::Ray;
use crate::shape::{Hit, Shape};
use crate::texture::Texture;
use glam::Vec3;

/// Point light: position + RGB intensity I.
#[derive(Debug, Clone, Copy)]
pub struct PointLight {
    pub position: Vec3,
    pub intensity: Color,
}

/// Rectangular area light: corner + a*edge_u + b*edge_v for (a, b) in [0,1]^2.
#[derive(Debug, Clone, Copy)]
pub struct AreaLight {
    pub corner: Vec3,
    pub edge_u: Vec3,
    pub edge_v: Vec3,
    pub intensity: Color,
}

impl AreaLight {
    pub fn center(&self) -> Vec3 {
        self.corner + (self.edge_u + self.edge_v) * 0.5
    }

    /// Point on the rectangle at parameters (a, b) in [0,1]^2.
    pub fn point_at(&self, a: f32, b: f32) -> Vec3 {
        self.corner + self.edge_u * a + self.edge_v * b
    }

    /// Scaled about its centre by `s` (0 = point light).
    pub fn scaled(&self, s: f32) -> AreaLight {
        let c = self.center();
        let (u, v) = (self.edge_u * s, self.edge_v * s);
        AreaLight { corner: c - (u + v) * 0.5, edge_u: u, edge_v: v, intensity: self.intensity }
    }
}

/// Shapes of any type, lights, ambient light Ia and a background color.
pub struct Scene {
    pub shapes: Vec<Box<dyn Shape>>,
    pub lights: Vec<PointLight>,
    pub area_lights: Vec<AreaLight>,
    pub ambient: Color,
    pub background: Color,
    pub textures: Vec<Texture>,
}

impl Scene {
    pub fn new(background: Color, ambient: Color) -> Self {
        Scene {
            shapes: Vec::new(),
            lights: Vec::new(),
            area_lights: Vec::new(),
            ambient,
            background,
            textures: Vec::new(),
        }
    }

    pub fn add(&mut self, shape: impl Shape + 'static) {
        self.shapes.push(Box::new(shape));
    }

    pub fn add_texture(&mut self, t: Texture) -> usize {
        self.textures.push(t);
        self.textures.len() - 1
    }

    pub fn add_light(&mut self, position: Vec3, intensity: Color) {
        self.lights.push(PointLight { position, intensity });
    }

    pub fn add_area_light(&mut self, light: AreaLight) {
        self.area_lights.push(light);
    }

    /// Nearest hit across all shapes (this is the depth sort).
    pub fn closest_hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<Hit<'_>> {
        let mut best: Option<Hit> = None;
        let mut limit = t_max;
        for s in &self.shapes {
            if let Some(h) = s.hit(ray, t_min, limit) {
                limit = h.t;
                best = Some(h);
            }
        }
        best
    }

    /// Shadow query: is anything hit with t in (t_min, t_max)?
    pub fn any_hit(&self, ray: &Ray, t_min: f32, t_max: f32) -> bool {
        self.shapes.iter().any(|s| s.hit(ray, t_min, t_max).is_some())
    }
}

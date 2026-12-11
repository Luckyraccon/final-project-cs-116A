//! Sampling helpers for distributed ray tracing (Cook 1984, Cook 1986, Mitchell 1987).

use glam::Vec3;

/// Small deterministic RNG (xorshift64*).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Rng(if z == 0 { 1 } else { z })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1)
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform integer in [0, n)
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// n x n samples of the unit square: random inside each cell, or the cell centre if `jitter` is false.
pub fn stratified(n: u32, jitter: bool, rng: &mut Rng, out: &mut Vec<(f32, f32)>) {
    out.clear();
    for i in 0..n {
        for j in 0..n {
            let (ju, jv) = if jitter { (rng.f32(), rng.f32()) } else { (0.5, 0.5) };
            out.push(((i as f32 + ju) / n as f32, (j as f32 + jv) / n as f32));
        }
    }
}

/// Fisher-Yates shuffle (decorrelates lens samples from pixel samples).
pub fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
}

/// Shirley-Chiu concentric map from the unit square to the unit disk.
pub fn concentric_disk(u: f32, v: f32) -> (f32, f32) {
    let (a, b) = (2.0 * u - 1.0, 2.0 * v - 1.0);
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, theta) = if a.abs() > b.abs() {
        (a, std::f32::consts::FRAC_PI_4 * (b / a))
    } else {
        (b, std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_4 * (a / b))
    };
    (r * theta.cos(), r * theta.sin())
}

/// Rejection sampling of a point inside the unit sphere (perturbs reflection rays).
pub fn in_unit_sphere(rng: &mut Rng) -> Vec3 {
    loop {
        let p = Vec3::new(2.0 * rng.f32() - 1.0, 2.0 * rng.f32() - 1.0, 2.0 * rng.f32() - 1.0);
        if p.dot(p) <= 1.0 {
            return p;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_in_range_and_deterministic() {
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        for _ in 0..1000 {
            let x = a.f32();
            assert!((0.0..1.0).contains(&x));
            assert_eq!(x, b.f32());
        }
    }

    #[test]
    fn stratified_puts_exactly_one_sample_in_each_cell() {
        let mut rng = Rng::new(1);
        let mut pts = Vec::new();
        stratified(5, true, &mut rng, &mut pts);
        assert_eq!(pts.len(), 25);
        let mut seen = [false; 25];
        for (u, v) in pts {
            assert!((0.0..1.0).contains(&u) && (0.0..1.0).contains(&v));
            let cell = (u * 5.0) as usize * 5 + (v * 5.0) as usize;
            assert!(!seen[cell], "two samples in cell {cell}");
            seen[cell] = true;
        }
    }

    #[test]
    fn unjittered_samples_are_cell_centres() {
        let mut rng = Rng::new(1);
        let mut pts = Vec::new();
        stratified(1, false, &mut rng, &mut pts);
        assert_eq!(pts, vec![(0.5, 0.5)]);
    }

    #[test]
    fn concentric_map_stays_in_the_unit_disk_and_centre_maps_to_origin() {
        let mut rng = Rng::new(3);
        for _ in 0..2000 {
            let (x, y) = concentric_disk(rng.f32(), rng.f32());
            assert!(x * x + y * y <= 1.0 + 1e-5);
        }
        assert_eq!(concentric_disk(0.5, 0.5), (0.0, 0.0));
    }

    #[test]
    fn shuffle_keeps_the_same_elements() {
        let mut rng = Rng::new(9);
        let mut v: Vec<u32> = (0..50).collect();
        shuffle(&mut v, &mut rng);
        let mut w = v.clone();
        w.sort();
        assert_eq!(w, (0..50).collect::<Vec<u32>>());
    }
}

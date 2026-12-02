//! Native RGB paper estimates shared by stroke recovery and crop fitting.
use image::RgbImage;

fn paper(photo: &RgbImage, x: u32, y: u32, r: i32) -> [f32; 3] {
    let mut samples = Vec::with_capacity(49);
    for j in -3..=3 {
        for i in -3..=3 {
            let u = x.saturating_add_signed(i * r / 3).min(photo.width() - 1);
            let v = y.saturating_add_signed(j * r / 3).min(photo.height() - 1);
            samples.push(photo.get_pixel(u, v).0);
        }
    }
    std::array::from_fn(|c| {
        let mut values = [0u8; 49];
        for (v, p) in values.iter_mut().zip(&samples) {
            *v = p[c];
        }
        *values.select_nth_unstable(24).1 as f32
    })
}

pub(super) struct PaperGrid {
    cols: usize,
    step: usize,
    values: Vec<[f32; 3]>,
}

impl PaperGrid {
    pub(super) fn sample(
        photo: &RgbImage,
        origin: (u32, u32),
        w: usize,
        h: usize,
        step: usize,
        radius: i32,
    ) -> Self {
        let cols = w.div_ceil(step) + 1;
        let values = (0..cols * (h.div_ceil(step) + 1))
            .map(|j| {
                paper(
                    photo,
                    origin.0 + (j % cols * step) as u32,
                    origin.1 + (j / cols * step) as u32,
                    radius,
                )
            })
            .collect();
        Self { cols, step, values }
    }

    pub(super) fn at(&self, x: usize, y: usize) -> [f32; 3] {
        let (step, cols, grid) = (self.step, self.cols, &self.values);
        let j = x / step + y / step * cols;
        let fx = (x % step) as f32 / step as f32;
        let fy = (y % step) as f32 / step as f32;
        std::array::from_fn(|c| {
            (1. - fy) * ((1. - fx) * grid[j][c] + fx * grid[j + 1][c])
                + fy * ((1. - fx) * grid[j + cols][c] + fx * grid[j + cols + 1][c])
        })
    }
}

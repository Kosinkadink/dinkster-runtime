//! UniPC B(h) in the guider's unnormalized latent coordinates.

use anyhow::{ensure, Result};

pub(super) const TERMINAL_SIGMA: f32 = 0.001;

// ComfyUI's SigmaConvert computes these in float32. At the terminal 0.001
// the rounded standard deviation differs appreciably from sigma itself.
fn lambda(sigma: f32) -> f32 {
    let log_alpha = 0.5 * (1.0 / (1.0 + sigma * sigma)).ln();
    log_alpha - 0.5 * (1.0 - (2.0 * log_alpha).exp()).ln()
}

// Solve the moment equations in the Lagrange basis for at most three nodes.
fn weights(nodes: &[f32], b: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0; 3];
    for (i, &x) in nodes.iter().enumerate() {
        let y = nodes[(i + 1) % nodes.len()];
        out[i] = if nodes.len() == 2 {
            (b[1] - y * b[0]) / (x - y)
        } else {
            let z = nodes[(i + 2) % nodes.len()];
            (b[2] - (y + z) * b[1] + y * z * b[0]) / ((x - y) * (x - z))
        };
    }
    out
}

pub(super) struct Step {
    ratio: f32,
    denoised: f32,
    scale: f32,
    predictor: [f32; 2],
    corrector: [f32; 3],
}

impl Step {
    pub fn new(sigmas: &[f32], i: usize, bh2: bool) -> Result<Self> {
        let steps = sigmas.len() - 1;
        let next = if sigmas[i + 1] == 0.0 {
            TERMINAL_SIGMA
        } else {
            sigmas[i + 1]
        };
        // ComfyUI's one-step loop only initializes history. Its output is the
        // initial state converted between the two marginal alpha scales.
        if steps == 1 {
            return Ok(Self {
                ratio: ((1.0 + next * next) / (1.0 + sigmas[i] * sigmas[i])).sqrt(),
                denoised: 0.0,
                scale: 0.0,
                predictor: [0.0; 2],
                corrector: [0.0; 3],
            });
        }
        let order = 3.min(i + 1).min(steps - i);
        let start = lambda(sigmas[i]);
        let h = lambda(next) - start;
        ensure!(h.is_finite() && h != 0.0, "Invalid UniPC sigma interval");
        let mut r = [1.0; 3];
        for k in 1..order {
            r[k - 1] = (lambda(sigmas[i - k]) - start) / h;
        }
        let phi = (-h).exp_m1();
        let scale = if bh2 { phi } else { -h };
        let mut b = [0.0; 3];
        let mut term = phi / -h - 1.0;
        let mut factorial = 1.0;
        for (j, value) in b.iter_mut().enumerate() {
            *value = term * factorial / scale;
            factorial *= (j + 2) as f32;
            term = term / -h - 1.0 / factorial;
        }
        let mut predictor = match order {
            1 => [0.0; 3],
            2 => [0.5, 0.0, 0.0],
            _ => weights(&r[..2], b),
        };
        let mut corrector = if order == 1 {
            [0.5, 0.0, 0.0]
        } else {
            weights(&r[..order], b)
        };
        corrector[2] = corrector[order - 1];
        for k in 0..2 {
            if k < order - 1 {
                predictor[k] /= r[k];
                corrector[k] /= r[k];
            } else {
                corrector[k] = 0.0;
            }
        }
        Ok(Self {
            ratio: (-h).exp(),
            denoised: -phi,
            scale,
            predictor: [predictor[0], predictor[1]],
            corrector,
        })
    }
}

#[derive(Default)]
pub(super) struct Stream {
    // Only the endpoint prediction is missing when the interval starts. Fold
    // the known terms into one buffer until the next model evaluation.
    partial: Vec<f32>,
    endpoint: f32,
}

impl Stream {
    pub fn advance(
        &mut self,
        step: &Step,
        x: &mut [f32],
        den: &[f32],
        prev: Option<&[f32]>,
        older: Option<&[f32]>,
    ) {
        self.partial.resize(x.len(), 0.0);
        for (j, value) in x.iter_mut().enumerate() {
            let d = den[j];
            let a = prev.map_or(0.0, |p| p[j] - d);
            let b = older.map_or(0.0, |p| p[j] - d);
            let corrected = if prev.is_some() {
                self.partial[j] + self.endpoint * a
            } else {
                *value
            };
            let base = step.ratio * corrected + step.denoised * d;
            *value = base - step.scale * (step.predictor[0] * a + step.predictor[1] * b);
            self.partial[j] = base - step.scale * (step.corrector[0] * a + step.corrector[1] * b);
        }
        self.endpoint = step.scale * step.corrector[2];
    }
}

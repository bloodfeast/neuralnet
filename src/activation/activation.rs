use crate::tensor::Tensor;

#[derive(Debug, Clone, Copy)]
pub enum Activation {
    ReLU,
    Sigmoid,
    Tanh,
    LeakyReLU(f32),
    Linear,
}

impl Activation {
    #[inline]
    pub fn forward(&self, x: f32) -> f32 {
        match self {
            Activation::ReLU => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Tanh => x.tanh(),
            Activation::LeakyReLU(alpha) => if x > 0.0 { x } else { alpha * x },
            Activation::Linear => x,
        }
    }

    #[inline]
    pub fn derivative(&self, x: f32) -> f32 {
        match self {
            Activation::ReLU => if x > 0.0 { 1.0 } else { 0.0 },
            Activation::Sigmoid => {
                let s = self.forward(x);
                s * (1.0 - s)
            },
            Activation::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            },
            Activation::LeakyReLU(alpha) => if x > 0.0 { 1.0 } else { *alpha },
            Activation::Linear => 1.0,
        }
    }

    pub fn apply(&self, t: &mut Tensor) {
        match self {
            Activation::ReLU => {
                let slice = t.as_mut_slice();
                // Unrolled loop for auto-vectorization
                let len = slice.len();
                let chunks = len / 4;
                unsafe {
                    for i in 0..chunks {
                        let idx = i * 4;
                        *slice.get_unchecked_mut(idx) = slice.get_unchecked(idx).max(0.0);
                        *slice.get_unchecked_mut(idx + 1) = slice.get_unchecked(idx + 1).max(0.0);
                        *slice.get_unchecked_mut(idx + 2) = slice.get_unchecked(idx + 2).max(0.0);
                        *slice.get_unchecked_mut(idx + 3) = slice.get_unchecked(idx + 3).max(0.0);
                    }
                    for i in (chunks * 4)..len {
                        *slice.get_unchecked_mut(i) = slice.get_unchecked(i).max(0.0);
                    }
                }
            },
            Activation::LeakyReLU(alpha) => {
                let slice = t.as_mut_slice();
                let a = *alpha;
                unsafe {
                    for i in 0..slice.len() {
                        let x = *slice.get_unchecked(i);
                        *slice.get_unchecked_mut(i) = if x > 0.0 { x } else { a * x };
                    }
                }
            },
            Activation::Sigmoid => {
                // Fast sigmoid approximation for better performance
                let slice = t.as_mut_slice();
                unsafe {
                    for i in 0..slice.len() {
                        let x = *slice.get_unchecked(i);
                        // Fast approximation: sigmoid(x) ≈ 0.5 + x / (2 * (1 + |x|))
                        *slice.get_unchecked_mut(i) = 0.5 + x / (2.0 * (1.0 + x.abs()));
                    }
                }
            },
            _ => t.map(|x| self.forward(x))
        }
    }

    pub fn apply_derivative(&self, t: &mut Tensor) {
        match self {
            Activation::ReLU => {
                let slice = t.as_mut_slice();
                unsafe {
                    for i in 0..slice.len() {
                        *slice.get_unchecked_mut(i) = if *slice.get_unchecked(i) > 0.0 { 1.0 } else { 0.0 };
                    }
                }
            },
            Activation::LeakyReLU(alpha) => {
                let slice = t.as_mut_slice();
                let a = *alpha;
                unsafe {
                    for i in 0..slice.len() {
                        *slice.get_unchecked_mut(i) = if *slice.get_unchecked(i) > 0.0 { 1.0 } else { a };
                    }
                }
            },
            _ => t.map(|x| self.derivative(x))
        }
    }
}

// Softmax for classification
pub fn softmax(t: &mut Tensor) {
    for r in 0..t.rows {
        let mut max = f32::NEG_INFINITY;
        for c in 0..t.cols {
            max = max.max(t.get(r, c));
        }

        let mut sum = 0.0;
        for c in 0..t.cols {
            let exp_val = (t.get(r, c) - max).exp();
            t.set(r, c, exp_val);
            sum += exp_val;
        }

        let inv_sum = 1.0 / sum;
        for c in 0..t.cols {
            t.set(r, c, t.get(r, c) * inv_sum);
        }
    }
}

// Optimized loss functions
#[inline]
pub fn mse_loss(pred: &Tensor, target: &Tensor) -> f32 {
    let pred_slice = pred.as_slice();
    let target_slice = target.as_slice();
    let n = pred_slice.len();

    let mut loss = 0.0;
    // Unrolled loop for better performance
    let chunks = n / 4;
    unsafe {
        for i in 0..chunks {
            let idx = i * 4;
            let d0 = pred_slice.get_unchecked(idx) - target_slice.get_unchecked(idx);
            let d1 = pred_slice.get_unchecked(idx + 1) - target_slice.get_unchecked(idx + 1);
            let d2 = pred_slice.get_unchecked(idx + 2) - target_slice.get_unchecked(idx + 2);
            let d3 = pred_slice.get_unchecked(idx + 3) - target_slice.get_unchecked(idx + 3);
            loss += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        for i in (chunks * 4)..n {
            let diff = pred_slice.get_unchecked(i) - target_slice.get_unchecked(i);
            loss += diff * diff;
        }
    }

    loss / (2.0 * n as f32)
}

#[inline]
pub fn mse_loss_derivative(pred: &Tensor, target: &Tensor) -> Tensor {
    let mut grad = pred.clone();
    grad.sub_tensor(target);
    let n = (pred.rows * pred.cols) as f32;
    grad.mul_scalar(1.0 / n);
    grad
}

#[inline]
pub fn cross_entropy_loss(pred: &Tensor, target: &Tensor) -> f32 {
    let pred_slice = pred.as_slice();
    let target_slice = target.as_slice();
    let n = pred.rows;

    let mut loss = 0.0;
    unsafe {
        for i in 0..(n * pred.cols) {
            let p = pred_slice.get_unchecked(i).max(1e-7);
            let t = *target_slice.get_unchecked(i);
            loss -= t * p.ln();
        }
    }
    loss / n as f32
}

#[inline]
pub fn cross_entropy_derivative(pred: &Tensor, target: &Tensor) -> Tensor {
    let mut grad = pred.clone();
    grad.sub_tensor(target);
    grad
}
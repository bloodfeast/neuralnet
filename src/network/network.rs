use crate::tensor::Tensor;
use crate::activation::{Activation, softmax};

pub struct Layer {
    pub weights: Tensor,
    pub bias: Tensor,
    pub activation: Activation,
    // Cache for backprop
    pub input_cache: Option<Tensor>,
    pub output_cache: Option<Tensor>,
    pub pre_activation: Option<Tensor>,
}

impl Layer {
    pub fn new(input_size: usize, output_size: usize, activation: Activation) -> Self {
        let scale = (2.0 / input_size as f32).sqrt();
        Self {
            weights: Tensor::random(input_size, output_size, scale),
            bias: Tensor::zeros(1, output_size),
            activation,
            input_cache: None,
            output_cache: None,
            pre_activation: None,
        }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        // Cache input for backprop
        self.input_cache = Some(input.clone());

        // Linear transformation
        let mut output = input.matmul(&self.weights);

        // Add bias (broadcast)
        for r in 0..output.rows {
            for c in 0..output.cols {
                let b = self.bias.get(0, c);
                output.set(r, c, output.get(r, c) + b);
            }
        }

        // Cache pre-activation
        self.pre_activation = Some(output.clone());

        // Apply activation
        self.activation.apply(&mut output);
        self.output_cache = Some(output.clone());

        output
    }

    pub fn backward(&mut self, grad_output: &Tensor, learning_rate: f32) -> Tensor {
        let input = self.input_cache.as_ref().unwrap();
        let pre_act = self.pre_activation.as_ref().unwrap();

        // Apply activation derivative
        let mut grad = grad_output.clone();
        let mut act_deriv = pre_act.clone();
        self.activation.apply_derivative(&mut act_deriv);
        grad.hadamard(&act_deriv);

        // Compute weight gradients
        let input_t = input.transpose();
        let mut weight_grad = input_t.matmul(&grad);

        // Compute bias gradients (sum over batch)
        let mut bias_grad = Tensor::zeros(1, self.bias.cols);
        for r in 0..grad.rows {
            for c in 0..grad.cols {
                let current = bias_grad.get(0, c);
                bias_grad.set(0, c, current + grad.get(r, c));
            }
        }

        // Compute input gradients for next layer
        let weights_t = self.weights.transpose();
        let input_grad = grad.matmul(&weights_t);

        // Update weights and biases
        weight_grad.mul_scalar(learning_rate);
        self.weights.sub_tensor(&weight_grad);

        bias_grad.mul_scalar(learning_rate);
        self.bias.sub_tensor(&bias_grad);

        input_grad
    }
}

pub struct Network {
    pub layers: Vec<Layer>,
    pub use_softmax: bool,
}

impl Network {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            use_softmax: false,
        }
    }

    pub fn add_layer(&mut self, input_size: usize, output_size: usize, activation: Activation) {
        self.layers.push(Layer::new(input_size, output_size, activation));
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut output = input.clone();
        for layer in &mut self.layers {
            output = layer.forward(&output);
        }

        if self.use_softmax {
            softmax(&mut output);
        }

        output
    }

    pub fn backward(&mut self, grad_output: &Tensor, learning_rate: f32) {
        let mut grad = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad, learning_rate);
        }
    }

    /// Backward pass with gradient clipping
    pub fn backward_with_clipping(&mut self, grad_output: &Tensor, learning_rate: f32, clip_value: f32) {
        let mut grad = grad_output.clone();

        // Clip initial gradient
        Self::clip_gradient(&mut grad, clip_value);

        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad, learning_rate);
            // Clip gradient at each layer
            Self::clip_gradient(&mut grad, clip_value);
        }
    }

    /// Clip gradient values to prevent explosion
    fn clip_gradient(grad: &mut Tensor, clip_value: f32) {
        let slice = grad.as_mut_slice();
        for val in slice.iter_mut() {
            *val = val.clamp(-clip_value, clip_value);
        }
    }

    pub fn train_step(&mut self, input: &Tensor, target: &Tensor, learning_rate: f32) -> f32 {
        let output = self.forward(input);

        // Compute loss (MSE for simplicity)
        let loss = crate::activation::mse_loss(&output, target);

        // Compute gradients
        let grad = crate::activation::mse_loss_derivative(&output, target);

        // Backpropagate
        self.backward(&grad, learning_rate);

        loss
    }

    pub fn predict(&mut self, input: &Tensor) -> Tensor {
        self.forward(input)
    }
}

// Batch training utilities
pub fn create_batches(data: &Tensor, labels: &Tensor, batch_size: usize) -> Vec<(Tensor, Tensor)> {
    let n_samples = data.rows;
    let mut batches = Vec::new();

    for i in (0..n_samples).step_by(batch_size) {
        let end = (i + batch_size).min(n_samples);
        let batch_size_actual = end - i;

        let mut batch_data = Tensor::zeros(batch_size_actual, data.cols);
        let mut batch_labels = Tensor::zeros(batch_size_actual, labels.cols);

        unsafe {
            std::ptr::copy_nonoverlapping(
                data.data.add(i * data.cols),
                batch_data.data,
                batch_size_actual * data.cols
            );
            std::ptr::copy_nonoverlapping(
                labels.data.add(i * labels.cols),
                batch_labels.data,
                batch_size_actual * labels.cols
            );
        }

        batches.push((batch_data, batch_labels));
    }

    batches
}

// Adam optimizer state
pub struct AdamOptimizer {
    pub m_weights: Vec<Tensor>,
    pub v_weights: Vec<Tensor>,
    pub m_bias: Vec<Tensor>,
    pub v_bias: Vec<Tensor>,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub t: f32,
}

impl AdamOptimizer {
    pub fn new(network: &Network, beta1: f32, beta2: f32, epsilon: f32) -> Self {
        let mut m_weights = Vec::new();
        let mut v_weights = Vec::new();
        let mut m_bias = Vec::new();
        let mut v_bias = Vec::new();

        for layer in &network.layers {
            m_weights.push(Tensor::zeros(layer.weights.rows, layer.weights.cols));
            v_weights.push(Tensor::zeros(layer.weights.rows, layer.weights.cols));
            m_bias.push(Tensor::zeros(layer.bias.rows, layer.bias.cols));
            v_bias.push(Tensor::zeros(layer.bias.rows, layer.bias.cols));
        }

        Self {
            m_weights,
            v_weights,
            m_bias,
            v_bias,
            beta1,
            beta2,
            epsilon,
            t: 0.0,
        }
    }

    pub fn train_step(&mut self, network: &mut Network, input: &Tensor, target: &Tensor, lr: f32) -> f32 {
        self.t += 1.0;

        let output = network.forward(input);
        let loss = crate::activation::mse_loss(&output, target);
        let grad = crate::activation::mse_loss_derivative(&output, target);

        // Custom backward pass with Adam updates
        let mut grad_output = grad;
        for (i, layer) in network.layers.iter_mut().enumerate().rev() {
            let input = layer.input_cache.as_ref().unwrap();
            let pre_act = layer.pre_activation.as_ref().unwrap();

            // Apply activation derivative
            let mut grad_local = grad_output.clone();
            let mut act_deriv = pre_act.clone();
            layer.activation.apply_derivative(&mut act_deriv);
            grad_local.hadamard(&act_deriv);

            // Compute gradients
            let input_t = input.transpose();
            let mut weight_grad = input_t.matmul(&grad_local);

            // Clip weight gradients to prevent explosion
            Network::clip_gradient(&mut weight_grad, 1.0);

            let mut bias_grad = Tensor::zeros(1, layer.bias.cols);
            for r in 0..grad_local.rows {
                for c in 0..grad_local.cols {
                    let current = bias_grad.get(0, c);
                    bias_grad.set(0, c, current + grad_local.get(r, c));
                }
            }

            // Clip bias gradients
            Network::clip_gradient(&mut bias_grad, 1.0);

            // Adam update for weights
            self.m_weights[i].mul_scalar(self.beta1);
            weight_grad.mul_scalar(1.0 - self.beta1);
            self.m_weights[i].add_tensor(&weight_grad);

            let mut v_update = weight_grad.clone();
            v_update.hadamard(&weight_grad);
            self.v_weights[i].mul_scalar(self.beta2);
            v_update.mul_scalar(1.0 - self.beta2);
            self.v_weights[i].add_tensor(&v_update);

            // Bias correction and update
            let lr_t = lr * (1.0 - self.beta2.powf(self.t)).sqrt() / (1.0 - self.beta1.powf(self.t));

            for j in 0..(layer.weights.rows * layer.weights.cols) {
                unsafe {
                    let m = *self.m_weights[i].data.add(j);
                    let v = *self.v_weights[i].data.add(j);
                    *layer.weights.data.add(j) -= lr_t * m / (v.sqrt() + self.epsilon);
                }
            }

            // Adam update for bias
            self.m_bias[i].mul_scalar(self.beta1);
            bias_grad.mul_scalar(1.0 - self.beta1);
            self.m_bias[i].add_tensor(&bias_grad);

            let mut v_bias_update = bias_grad.clone();
            v_bias_update.hadamard(&bias_grad);
            self.v_bias[i].mul_scalar(self.beta2);
            v_bias_update.mul_scalar(1.0 - self.beta2);
            self.v_bias[i].add_tensor(&v_bias_update);

            for j in 0..layer.bias.cols {
                let m = self.m_bias[i].get(0, j);
                let v = self.v_bias[i].get(0, j);
                layer.bias.set(0, j, layer.bias.get(0, j) - lr_t * m / (v.sqrt() + self.epsilon));
            }

            // Compute input gradient
            let weights_t = layer.weights.transpose();
            grad_output = grad_local.matmul(&weights_t);
        }

        loss
    }
}
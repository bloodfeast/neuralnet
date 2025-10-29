//! Spiral dataset classification example
//!
//! Demonstrates training a deeper network with Adam optimizer on a synthetic spiral dataset.
//!
//! Run with:
//! ```bash
//! cargo run --example spiral_classifier
//! ```

use neuralnet::prelude::*;
use neuralnet::network::create_batches;

fn generate_spiral_dataset(n_points: usize, n_classes: usize) -> (Tensor, Tensor) {
    let mut data = Vec::new();
    let mut labels = Vec::new();

    for class in 0..n_classes {
        for i in 0..n_points {
            let r = (i as f32) / (n_points as f32) * 5.0;
            let t = class as f32 * 4.0 + (i as f32) * 4.0 / (n_points as f32) +
                (rand() - 0.5) * 0.2;

            data.push(r * t.sin());
            data.push(r * t.cos());

            let mut label_vec = vec![0.0; n_classes];
            label_vec[class] = 1.0;
            labels.extend(label_vec);
        }
    }

    let n_samples = n_points * n_classes;
    (Tensor::from_vec(data, n_samples, 2),
     Tensor::from_vec(labels, n_samples, n_classes))
}

#[inline]
fn rand() -> f32 {
    static mut SEED: u32 = 12345;
    unsafe {
        SEED = SEED.wrapping_mul(1664525).wrapping_add(1013904223);
        (SEED as f32) / (u32::MAX as f32)
    }
}

fn main() {
    println!("Training Spiral Classifier...");

    // Generate synthetic spiral dataset
    let (data, labels) = generate_spiral_dataset(100, 3);
    let batches = create_batches(&data, &labels, 32);

    // Create network: 2 -> 64 -> 64 -> 32 -> 3
    let mut net = Network::new();
    net.add_layer(2, 64, Activation::ReLU);
    net.add_layer(64, 64, Activation::ReLU);
    net.add_layer(64, 32, Activation::ReLU);
    net.add_layer(32, 3, Activation::Linear);
    net.use_softmax = true;

    // Initialize Adam optimizer
    let mut optimizer = AdamOptimizer::new(&net, 0.9, 0.999, 1e-8);
    let lr = 0.001;
    let epochs = 200;

    // Training loop
    for epoch in 0..epochs {
        let mut total_loss = 0.0;

        for (batch_data, batch_labels) in &batches {
            let loss = optimizer.train_step(&mut net, batch_data, batch_labels, lr);
            total_loss += loss;
        }

        if epoch % 20 == 0 {
            println!("Epoch {}: Avg Loss = {:.6}", epoch, total_loss / batches.len() as f32);
        }
    }

    // Calculate accuracy
    let predictions = net.predict(&data);
    let mut correct = 0;
    for i in 0..predictions.rows {
        let mut max_idx = 0;
        let mut max_val = predictions.get(i, 0);
        for j in 1..predictions.cols {
            if predictions.get(i, j) > max_val {
                max_val = predictions.get(i, j);
                max_idx = j;
            }
        }

        let mut target_idx = 0;
        for j in 0..labels.cols {
            if labels.get(i, j) == 1.0 {
                target_idx = j;
                break;
            }
        }

        if max_idx == target_idx {
            correct += 1;
        }
    }

    println!("Final accuracy: {:.2}%", (correct as f32 / predictions.rows as f32) * 100.0);
}

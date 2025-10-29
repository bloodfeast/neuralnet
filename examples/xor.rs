//! XOR problem training example
//!
//! Demonstrates training a simple neural network to learn the XOR function.
//!
//! Run with:
//! ```bash
//! cargo run --example xor
//! ```

use neuralnet::prelude::*;

fn generate_xor_dataset() -> (Tensor, Tensor) {
    let data = vec![
        0.0, 0.0,
        0.0, 1.0,
        1.0, 0.0,
        1.0, 1.0,
    ];
    let labels = vec![
        0.0,
        1.0,
        1.0,
        0.0,
    ];

    (Tensor::from_vec(data, 4, 2), Tensor::from_vec(labels, 4, 1))
}

fn main() {
    println!("Training XOR problem...");

    let (data, labels) = generate_xor_dataset();

    // Create network: 2 -> 8 -> 8 -> 1
    let mut net = Network::new();
    net.add_layer(2, 8, Activation::ReLU);
    net.add_layer(8, 8, Activation::ReLU);
    net.add_layer(8, 1, Activation::Sigmoid);

    let lr = 0.1;
    let epochs = 1000;

    // Training loop
    for epoch in 0..epochs {
        let loss = net.train_step(&data, &labels, lr);

        if epoch % 100 == 0 {
            println!("Epoch {}: Loss = {:.6}", epoch, loss);
        }
    }

    // Final predictions
    println!("\nFinal predictions:");
    let predictions = net.predict(&data);
    for i in 0..4 {
        println!("Input: [{:.0}, {:.0}] -> Output: {:.4} (Target: {:.0})",
                 data.get(i, 0), data.get(i, 1),
                 predictions.get(i, 0), labels.get(i, 0));
    }
}

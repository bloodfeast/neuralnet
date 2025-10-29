//! Model persistence example
//!
//! Demonstrates saving and loading trained models.
//!
//! Run with:
//! ```bash
//! cargo run --example save_load_model --features serialization
//! ```

use neuralnet::prelude::*;

#[cfg(feature = "serialization")]
use neuralnet::persistence::{save_network, load_network};

fn main() {
    #[cfg(not(feature = "serialization"))]
    {
        println!("This example requires the 'serialization' feature.");
        println!("Run with: cargo run --example save_load_model --features serialization");
        return;
    }

    #[cfg(feature = "serialization")]
    {
        println!("=== Model Persistence Example ===\n");

        // Create and train a simple network
        println!("Creating and training network...");
        let mut net = Network::new();
        net.add_layer(2, 8, Activation::ReLU);
        net.add_layer(8, 1, Activation::Sigmoid);

        // XOR training data
        let data = Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], 4, 2);
        let labels = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], 4, 1);

        // Train for 1000 epochs
        for _ in 0..1000 {
            net.train_step(&data, &labels, 0.1);
        }

        // Test predictions before saving
        println!("\nPredictions before saving:");
        let pred_before = net.predict(&data);
        for i in 0..4 {
            println!("  [{:.0}, {:.0}] -> {:.4}",
                     data.get(i, 0), data.get(i, 1), pred_before.get(i, 0));
        }

        // Save the model
        let model_path = "trained_xor_model.json";
        println!("\nSaving model to '{}'...", model_path);
        save_network(&net, model_path).expect("Failed to save model");
        println!("Model saved successfully!");

        // Load the model
        println!("\nLoading model from '{}'...", model_path);
        let mut loaded_net = load_network(model_path).expect("Failed to load model");
        println!("Model loaded successfully!");

        // Test predictions after loading
        println!("\nPredictions after loading:");
        let pred_after = loaded_net.predict(&data);
        for i in 0..4 {
            println!("  [{:.0}, {:.0}] -> {:.4}",
                     data.get(i, 0), data.get(i, 1), pred_after.get(i, 0));
        }

        // Verify predictions match
        let mut all_match = true;
        for i in 0..4 {
            if (pred_before.get(i, 0) - pred_after.get(i, 0)).abs() > 1e-6 {
                all_match = false;
                break;
            }
        }

        if all_match {
            println!("\n✓ Predictions match! Model saved and loaded correctly.");
        } else {
            println!("\n✗ Warning: Predictions differ after loading.");
        }

        // Clean up
        std::fs::remove_file(model_path).ok();
    }
}

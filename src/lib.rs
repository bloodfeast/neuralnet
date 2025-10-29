//! # Neuralnet
//!
//! A high-performance neural network library written in pure Rust.
//!
//! ## Features
//!
//! - Zero external dependencies (core library)
//! - Cache-optimized tensor operations
//! - Auto-vectorization friendly implementations
//! - Support for various activation functions (ReLU, Sigmoid, Tanh, LeakyReLU)
//! - Adam and SGD optimizers
//! - Optional model serialization with the `serialization` feature
//!
//! ## Quick Start
//!
//! ```rust
//! use neuralnet::prelude::*;
//!
//! // Create a simple network for XOR problem
//! let mut net = Network::new();
//! net.add_layer(2, 8, Activation::ReLU);
//! net.add_layer(8, 1, Activation::Sigmoid);
//!
//! // Training data
//! let data = Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], 4, 2);
//! let labels = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], 4, 1);
//!
//! // Train
//! for epoch in 0..1000 {
//!     let loss = net.train_step(&data, &labels, 0.1);
//!     if epoch % 100 == 0 {
//!         println!("Epoch {}: Loss = {:.6}", epoch, loss);
//!     }
//! }
//!
//! // Make predictions
//! let predictions = net.predict(&data);
//! ```
//!
//! ## Architecture
//!
//! The library is organized into several modules:
//!
//! - [`tensor`]: Core tensor operations (matrix multiplication, element-wise ops)
//! - [`activation`]: Activation functions and loss functions
//! - [`network`]: Neural network layers and training logic
//! - [`persistence`]: Model serialization (requires `serialization` feature)
//! - [`bench`]: Performance benchmarking utilities
//!
//! ## Performance
//!
//! This library is designed for maximum performance:
//!
//! - Cache-tiled matrix multiplication
//! - Manual loop unrolling for auto-vectorization
//! - Zero-copy operations where possible
//! - Optimized memory layouts
//!
//! Build with optimizations:
//! ```bash
//! RUSTFLAGS="-C target-cpu=native" cargo build --release
//! ```

// Core modules
pub mod tensor;
pub mod activation;
pub mod network;
pub mod bench;

// Optional serialization support
#[cfg(feature = "serialization")]
pub mod persistence;

// Re-export main types for convenience
pub use tensor::Tensor;
pub use activation::{Activation, softmax, mse_loss, mse_loss_derivative,
                      cross_entropy_loss};
pub use network::{Network, Layer, AdamOptimizer};

#[cfg(feature = "serialization")]
pub use persistence::{save_network, load_network, ModelCheckpoint, LayerCheckpoint};

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Prelude module for convenient imports
pub mod prelude {
    //! Convenient re-exports of commonly used types
    //!
    //! ```rust
    //! use neuralnet::prelude::*;
    //! ```

    pub use crate::tensor::Tensor;
    pub use crate::activation::{Activation, softmax, mse_loss, cross_entropy_loss};
    pub use crate::network::{Network, Layer, AdamOptimizer};

    #[cfg(feature = "serialization")]
    pub use crate::persistence::{save_network, load_network};
}

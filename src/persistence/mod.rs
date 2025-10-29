//! Model serialization and persistence
//!
//! This module provides functionality to save and load neural network models,
//! including weights, biases, and optimizer state.
//!
//! # Examples
//!
//! ```rust
//! use neuralnet::prelude::*;
//! use neuralnet::persistence::save_network;
//!
//! let mut net = Network::new();
//! net.add_layer(10, 20, Activation::ReLU);
//! net.add_layer(20, 5, Activation::Sigmoid);
//!
//! // Save the network
//! save_network(&net, "my_model.json").unwrap();
//!
//! // Load it back
//! let loaded_net = neuralnet::persistence::load_network("my_model.json").unwrap();
//! ```

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;

use crate::activation::Activation;
use crate::network::{AdamOptimizer, Layer, Network};
use crate::tensor::Tensor;

/// Serializable checkpoint for a complete model
#[derive(Serialize, Deserialize, Debug)]
pub struct ModelCheckpoint {
    /// Version string for backward compatibility
    pub version: String,
    /// Timestamp when model was saved
    pub timestamp: i64,
    /// Layer configurations and weights
    pub layers: Vec<LayerCheckpoint>,
    /// Whether the network uses softmax output
    pub use_softmax: bool,
    /// Optional optimizer state
    pub optimizer_state: Option<OptimizerCheckpoint>,
}

/// Serializable representation of a layer
#[derive(Serialize, Deserialize, Debug)]
pub struct LayerCheckpoint {
    /// Flattened weight matrix
    pub weights: Vec<f32>,
    /// Weight matrix shape (rows, cols)
    pub weights_shape: (usize, usize),
    /// Flattened bias vector
    pub bias: Vec<f32>,
    /// Bias shape (always (1, output_size))
    pub bias_shape: (usize, usize),
    /// Activation function as string
    pub activation: String,
    /// Optional parameter for parametric activations (e.g., LeakyReLU)
    pub activation_param: Option<f32>,
}

/// Serializable optimizer state (Adam)
#[derive(Serialize, Deserialize, Debug)]
pub struct OptimizerCheckpoint {
    /// First moment estimates for weights (per layer)
    pub m_weights: Vec<Vec<f32>>,
    /// Second moment estimates for weights (per layer)
    pub v_weights: Vec<Vec<f32>>,
    /// First moment estimates for biases (per layer)
    pub m_bias: Vec<Vec<f32>>,
    /// Second moment estimates for biases (per layer)
    pub v_bias: Vec<Vec<f32>>,
    /// Beta1 parameter
    pub beta1: f32,
    /// Beta2 parameter
    pub beta2: f32,
    /// Epsilon parameter
    pub epsilon: f32,
    /// Time step
    pub t: f32,
}

impl LayerCheckpoint {
    /// Create a checkpoint from a layer
    pub fn from_layer(layer: &Layer) -> Self {
        let weights = layer.weights.as_slice().to_vec();
        let bias = layer.bias.as_slice().to_vec();

        let (activation, activation_param) = match layer.activation {
            Activation::LeakyReLU(alpha) => ("LeakyReLU".to_string(), Some(alpha)),
            Activation::ReLU => ("ReLU".to_string(), None),
            Activation::Sigmoid => ("Sigmoid".to_string(), None),
            Activation::Tanh => ("Tanh".to_string(), None),
            Activation::Linear => ("Linear".to_string(), None),
        };

        Self {
            weights,
            weights_shape: (layer.weights.rows, layer.weights.cols),
            bias,
            bias_shape: (layer.bias.rows, layer.bias.cols),
            activation,
            activation_param,
        }
    }

    /// Restore a layer from checkpoint
    pub fn to_layer(&self) -> Layer {
        let weights = Tensor::from_vec(
            self.weights.clone(),
            self.weights_shape.0,
            self.weights_shape.1,
        );

        let bias = Tensor::from_vec(
            self.bias.clone(),
            self.bias_shape.0,
            self.bias_shape.1,
        );

        let activation = match self.activation.as_str() {
            "ReLU" => Activation::ReLU,
            "LeakyReLU" => Activation::LeakyReLU(self.activation_param.unwrap_or(0.01)),
            "Sigmoid" => Activation::Sigmoid,
            "Tanh" => Activation::Tanh,
            "Linear" => Activation::Linear,
            _ => Activation::ReLU, // Default fallback
        };

        Layer {
            weights,
            bias,
            activation,
            input_cache: None,
            output_cache: None,
            pre_activation: None,
        }
    }
}

impl OptimizerCheckpoint {
    /// Create checkpoint from Adam optimizer
    pub fn from_optimizer(optimizer: &AdamOptimizer) -> Self {
        let m_weights: Vec<Vec<f32>> = optimizer
            .m_weights
            .iter()
            .map(|t| t.as_slice().to_vec())
            .collect();

        let v_weights: Vec<Vec<f32>> = optimizer
            .v_weights
            .iter()
            .map(|t| t.as_slice().to_vec())
            .collect();

        let m_bias: Vec<Vec<f32>> = optimizer
            .m_bias
            .iter()
            .map(|t| t.as_slice().to_vec())
            .collect();

        let v_bias: Vec<Vec<f32>> = optimizer
            .v_bias
            .iter()
            .map(|t| t.as_slice().to_vec())
            .collect();

        Self {
            m_weights,
            v_weights,
            m_bias,
            v_bias,
            beta1: optimizer.beta1,
            beta2: optimizer.beta2,
            epsilon: optimizer.epsilon,
            t: optimizer.t,
        }
    }

    /// Restore Adam optimizer from checkpoint
    pub fn to_optimizer(&self, network: &Network) -> AdamOptimizer {
        let mut optimizer = AdamOptimizer::new(network, self.beta1, self.beta2, self.epsilon);

        // Restore moment estimates
        for (i, layer) in network.layers.iter().enumerate() {
            optimizer.m_weights[i] = Tensor::from_vec(
                self.m_weights[i].clone(),
                layer.weights.rows,
                layer.weights.cols,
            );

            optimizer.v_weights[i] = Tensor::from_vec(
                self.v_weights[i].clone(),
                layer.weights.rows,
                layer.weights.cols,
            );

            optimizer.m_bias[i] = Tensor::from_vec(
                self.m_bias[i].clone(),
                layer.bias.rows,
                layer.bias.cols,
            );

            optimizer.v_bias[i] = Tensor::from_vec(
                self.v_bias[i].clone(),
                layer.bias.rows,
                layer.bias.cols,
            );
        }

        optimizer.t = self.t;
        optimizer
    }
}

/// Save a network to a JSON file
pub fn save_network(network: &Network, path: &str) -> io::Result<()> {
    let checkpoint = ModelCheckpoint {
        version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64,
        layers: network
            .layers
            .iter()
            .map(LayerCheckpoint::from_layer)
            .collect(),
        use_softmax: network.use_softmax,
        optimizer_state: None,
    };

    let json = serde_json::to_string_pretty(&checkpoint)?;
    fs::write(path, json)?;
    Ok(())
}

/// Load a network from a JSON file
pub fn load_network(path: &str) -> io::Result<Network> {
    let json = fs::read_to_string(path)?;
    let checkpoint: ModelCheckpoint = serde_json::from_str(&json)?;

    let mut network = Network::new();
    network.use_softmax = checkpoint.use_softmax;

    for layer_checkpoint in checkpoint.layers {
        network.layers.push(layer_checkpoint.to_layer());
    }

    Ok(network)
}

/// Save network with optimizer state
pub fn save_network_with_optimizer(
    network: &Network,
    optimizer: &AdamOptimizer,
    path: &str,
) -> io::Result<()> {
    let checkpoint = ModelCheckpoint {
        version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64,
        layers: network
            .layers
            .iter()
            .map(LayerCheckpoint::from_layer)
            .collect(),
        use_softmax: network.use_softmax,
        optimizer_state: Some(OptimizerCheckpoint::from_optimizer(optimizer)),
    };

    let json = serde_json::to_string_pretty(&checkpoint)?;
    fs::write(path, json)?;
    Ok(())
}

/// Load network and optimizer from a JSON file
pub fn load_network_with_optimizer(path: &str) -> io::Result<(Network, Option<AdamOptimizer>)> {
    let json = fs::read_to_string(path)?;
    let checkpoint: ModelCheckpoint = serde_json::from_str(&json)?;

    let mut network = Network::new();
    network.use_softmax = checkpoint.use_softmax;

    for layer_checkpoint in checkpoint.layers {
        network.layers.push(layer_checkpoint.to_layer());
    }

    let optimizer = checkpoint
        .optimizer_state
        .map(|opt_checkpoint| opt_checkpoint.to_optimizer(&network));

    Ok((network, optimizer))
}

/// Save network in binary format (faster, smaller)
#[cfg(feature = "serialization")]
pub fn save_network_binary(network: &Network, path: &str) -> io::Result<()> {
    let checkpoint = ModelCheckpoint {
        version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64,
        layers: network
            .layers
            .iter()
            .map(LayerCheckpoint::from_layer)
            .collect(),
        use_softmax: network.use_softmax,
        optimizer_state: None,
    };

    let encoded = bincode::serialize(&checkpoint)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    fs::write(path, encoded)?;
    Ok(())
}

/// Load network from binary format
#[cfg(feature = "serialization")]
pub fn load_network_binary(path: &str) -> io::Result<Network> {
    let bytes = fs::read(path)?;
    let checkpoint: ModelCheckpoint = bincode::deserialize(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

    let mut network = Network::new();
    network.use_softmax = checkpoint.use_softmax;

    for layer_checkpoint in checkpoint.layers {
        network.layers.push(layer_checkpoint.to_layer());
    }

    Ok(network)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_save_and_load() {
        let mut net = Network::new();
        net.add_layer(5, 10, Activation::ReLU);
        net.add_layer(10, 3, Activation::Sigmoid);

        let temp_path = "test_model.json";

        save_network(&net, temp_path).unwrap();
        let loaded = load_network(temp_path).unwrap();

        assert_eq!(net.layers.len(), loaded.layers.len());
        assert_eq!(net.use_softmax, loaded.use_softmax);

        std::fs::remove_file(temp_path).ok();
    }
}

use std::time::{Duration, Instant};
use crate::tensor::Tensor;
use crate::activation::{Activation, mse_loss};
use crate::network::Network;

pub struct BenchmarkResult {
    pub name: String,
    pub iterations: u32,
    pub total_time: Duration,
    pub avg_time: Duration,
    pub ops_per_sec: f64,
}

impl BenchmarkResult {
    pub fn print(&self) {
        println!("{}:", self.name);
        println!("  Iterations: {}", self.iterations);
        println!("  Total time: {:.3}ms", self.total_time.as_secs_f64() * 1000.0);
        println!("  Avg time: {:.3}µs", self.avg_time.as_nanos() as f64 / 1000.0);
        println!("  Ops/sec: {:.0}", self.ops_per_sec);
    }
}

pub fn benchmark<F>(name: &str, iterations: u32, mut f: F) -> BenchmarkResult
where F: FnMut() {
    // Warmup
    for _ in 0..10 {
        f();
    }

    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let total_time = start.elapsed();

    let avg_time = total_time / iterations;
    let ops_per_sec = iterations as f64 / total_time.as_secs_f64();

    BenchmarkResult {
        name: name.to_string(),
        iterations,
        total_time,
        avg_time,
        ops_per_sec,
    }
}

pub fn run_simd_benchmarks() {
    println!("\n=== SIMD Performance Benchmarks ===\n");

    // Check CPU features
    #[cfg(target_arch = "x86_64")]
    {
        println!("CPU Features:");
        println!("  AVX2: {}", is_x86_feature_detected!("avx2"));
        println!("  FMA: {}", is_x86_feature_detected!("fma"));
        println!("  AVX: {}", is_x86_feature_detected!("avx"));
        println!("  SSE4.2: {}", is_x86_feature_detected!("sse4.2"));
        println!();
    }

    bench_matrix_multiply();
    bench_element_wise();
    bench_activations();
    bench_loss_functions();
    bench_neural_network();
}

fn bench_matrix_multiply() {
    println!("Matrix Multiplication Benchmarks:");
    println!("- * 40");

    let sizes = vec![(64, 64), (128, 128), (256, 256), (512, 512)];

    for (size, _) in sizes {
        let a = Tensor::random(size, size, 1.0);
        let b = Tensor::random(size, size, 1.0);

        let result = benchmark(
            &format!("  {}x{} matmul", size, size),
            100,
            || {
                let _ = a.matmul(&b);
            }
        );

        let flops = 2.0 * (size as f64).powi(3) * 100.0;
        let gflops = flops / (result.total_time.as_secs_f64() * 1e9);

        result.print();
        println!("  GFLOPS: {:.2}", gflops);
        println!();
    }
}

fn bench_element_wise() {
    println!("Element-wise Operations Benchmarks:");
    println!("- * 40");

    let size = 1024 * 1024;
    let mut a = Tensor::random(1, size, 1.0);
    let b = Tensor::random(1, size, 1.0);

    let result = benchmark(
        "  add_scalar",
        1000,
        || {
            a.add_scalar(0.5);
        }
    );
    result.print();

    let result = benchmark(
        "  mul_scalar",
        1000,
        || {
            a.mul_scalar(1.001);
        }
    );
    result.print();

    let mut c = a.clone();
    let result = benchmark(
        "  add_tensor",
        1000,
        || {
            c.add_tensor(&b);
        }
    );
    result.print();

    let mut d = a.clone();
    let result = benchmark(
        "  hadamard",
        1000,
        || {
            d.hadamard(&b);
        }
    );
    result.print();

    println!();
}

fn bench_activations() {
    println!("Activation Functions Benchmarks:");
    println!("- * 40");

    let size = 1024 * 1024;
    let activations = vec![
        ("ReLU", Activation::ReLU),
        ("LeakyReLU", Activation::LeakyReLU(0.01)),
        ("Sigmoid", Activation::Sigmoid),
    ];

    for (name, activation) in activations {
        let mut tensor = Tensor::random(1, size, 2.0);

        let result = benchmark(
            &format!("  {}", name),
            100,
            || {
                activation.apply(&mut tensor);
            }
        );
        result.print();
    }

    println!();
}

fn bench_loss_functions() {
    println!("Loss Functions Benchmarks:");
    println!("- * 40");

    let batch_sizes = vec![32, 64, 128, 256];
    let features = 1000;

    for batch_size in batch_sizes {
        let pred = Tensor::random(batch_size, features, 1.0);
        let target = Tensor::random(batch_size, features, 1.0);

        let result = benchmark(
            &format!("  MSE Loss (batch={})", batch_size),
            1000,
            || {
                let _ = mse_loss(&pred, &target);
            }
        );
        result.print();
    }

    println!();
}

fn bench_neural_network() {
    println!("Neural Network Forward Pass Benchmarks:");
    println!("- * 40");

    let mut net = Network::new();
    net.add_layer(784, 256, Activation::ReLU);
    net.add_layer(256, 128, Activation::ReLU);
    net.add_layer(128, 10, Activation::Linear);

    let batch_sizes = vec![1, 32, 64, 128];

    for batch_size in batch_sizes {
        let input = Tensor::random(batch_size, 784, 1.0);

        let result = benchmark(
            &format!("  Forward pass (batch={})", batch_size),
            100,
            || {
                let _ = net.forward(&input);
            }
        );
        result.print();
    }

    println!();
}

pub fn compare_simd_vs_scalar() {
    println!("\n=== SIMD vs Scalar Comparison ===\n");

    // Force scalar operations by creating a simple scalar version
    fn matmul_scalar(a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.cols, b.rows);
        let mut result = Tensor::zeros(a.rows, b.cols);

        unsafe {
            for i in 0..a.rows {
                for j in 0..b.cols {
                    let mut sum = 0.0;
                    for k in 0..a.cols {
                        sum += *a.data.add(i * a.cols + k)
                            * *b.data.add(k * b.cols + j);
                    }
                    *result.data.add(i * result.cols + j) = sum;
                }
            }
        }
        result
    }

    let size = 256;
    let a = Tensor::random(size, size, 1.0);
    let b = Tensor::random(size, size, 1.0);

    let scalar_result = benchmark(
        "Scalar matmul 256x256",
        10,
        || {
            let _ = matmul_scalar(&a, &b);
        }
    );

    let simd_result = benchmark(
        "SIMD matmul 256x256",
        10,
        || {
            let _ = a.matmul(&b);
        }
    );

    scalar_result.print();
    simd_result.print();

    let speedup = scalar_result.avg_time.as_nanos() as f64 / simd_result.avg_time.as_nanos() as f64;

    println!("\nSpeedup: {:.2}x", speedup);
}
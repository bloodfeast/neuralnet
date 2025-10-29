//! Performance benchmarking example
//!
//! Demonstrates the performance of various tensor operations.
//!
//! Run with:
//! ```bash
//! cargo run --example benchmarks --release
//! ```

use neuralnet::prelude::*;
use neuralnet::bench;

fn benchmark_matmul() {
    println!("\nBenchmarking matrix multiplication...");

    let sizes = vec![(128, 128), (256, 256), (512, 512)];

    for (size, _) in sizes {
        let a = Tensor::random(size, size, 1.0);
        let b = Tensor::random(size, size, 1.0);

        let start = std::time::Instant::now();
        let _ = a.matmul(&b);
        let duration = start.elapsed();

        let flops = 2.0 * (size as f64).powi(3);
        let gflops = flops / (duration.as_secs_f64() * 1e9);

        println!("{}x{} matmul: {:.2} ms ({:.2} GFLOPS)",
                 size, size, duration.as_millis(), gflops);
    }
}

fn main() {
    println!("=== Neural Network Performance Benchmarks ===\n");

    // Run comprehensive benchmarks
    bench::run_simd_benchmarks();
    bench::compare_simd_vs_scalar();

    // Run quick matmul benchmark
    benchmark_matmul();

    println!("\nBenchmarks complete!");
}

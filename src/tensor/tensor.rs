use std::alloc::{alloc, dealloc, Layout};
use std::ptr;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Debug)]
pub struct Tensor {
    pub data: *mut f32,
    pub rows: usize,
    pub cols: usize,
    layout: Layout,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        let size = self.rows * self.cols;
        let layout = Layout::array::<f32>(size).unwrap();
        unsafe {
            let new_data = alloc(layout) as *mut f32;
            ptr::copy_nonoverlapping(self.data, new_data, size);
            Self {
                data: new_data,
                rows: self.rows,
                cols: self.cols,
                layout,
            }
        }
    }
}

impl Tensor {
    #[inline]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let size = rows * cols;
        let layout = Layout::array::<f32>(size).unwrap();
        unsafe {
            let data = alloc(layout) as *mut f32;
            ptr::write_bytes(data, 0, size);
            Self { data, rows, cols, layout }
        }
    }

    #[inline]
    pub fn random(rows: usize, cols: usize, scale: f32) -> Self {
        let size = rows * cols;
        let layout = Layout::array::<f32>(size).unwrap();
        unsafe {
            let data = alloc(layout) as *mut f32;
            let mut seed = 12345u32;
            for i in 0..size {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let r = (seed as f32) / (u32::MAX as f32);
                *data.add(i) = (r - 0.5) * scale;
            }
            Self { data, rows, cols, layout }
        }
    }

    #[inline]
    pub fn from_vec(v: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(v.len(), rows * cols);
        let layout = Layout::array::<f32>(v.len()).unwrap();
        unsafe {
            let data = alloc(layout) as *mut f32;
            ptr::copy_nonoverlapping(v.as_ptr(), data, v.len());
            Self { data, rows, cols, layout }
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        debug_assert!(r < self.rows && c < self.cols);
        unsafe { *self.data.add(r * self.cols + c) }
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f32) {
        debug_assert!(r < self.rows && c < self.cols);
        unsafe { *self.data.add(r * self.cols + c) = val; }
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.data, self.rows * self.cols) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.data, self.rows * self.cols) }
    }

    // Optimized matrix multiplication with cache tiling
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.cols, other.rows);
        let mut result = Tensor::zeros(self.rows, other.cols);

        // Use cache-friendly tiled algorithm
        const TILE: usize = 64;
        unsafe {
            // Zero the result first
            ptr::write_bytes(result.data, 0, result.rows * result.cols);

            // Tiled multiplication for cache efficiency
            for i_tile in (0..self.rows).step_by(TILE) {
                let i_end = (i_tile + TILE).min(self.rows);

                for k_tile in (0..self.cols).step_by(TILE) {
                    let k_end = (k_tile + TILE).min(self.cols);

                    for j_tile in (0..other.cols).step_by(TILE) {
                        let j_end = (j_tile + TILE).min(other.cols);

                        // Inner loops with better memory access patterns
                        for i in i_tile..i_end {
                            let result_row = result.data.add(i * result.cols);
                            let a_row = self.data.add(i * self.cols);

                            for k in k_tile..k_end {
                                let a_val = *a_row.add(k);
                                let b_row = other.data.add(k * other.cols);

                                // Unroll inner loop for better performance
                                let mut j = j_tile;
                                while j + 4 <= j_end {
                                    *result_row.add(j) += a_val * *b_row.add(j);
                                    *result_row.add(j + 1) += a_val * *b_row.add(j + 1);
                                    *result_row.add(j + 2) += a_val * *b_row.add(j + 2);
                                    *result_row.add(j + 3) += a_val * *b_row.add(j + 3);
                                    j += 4;
                                }
                                while j < j_end {
                                    *result_row.add(j) += a_val * *b_row.add(j);
                                    j += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        result
    }

    // Optimized element-wise operations using auto-vectorization
    #[inline]
    pub fn add_scalar(&mut self, s: f32) {
        let slice = self.as_mut_slice();
        // Compiler will auto-vectorize this simple loop
        for i in 0..slice.len() {
            unsafe {
                *slice.get_unchecked_mut(i) += s;
            }
        }
    }

    #[inline]
    pub fn mul_scalar(&mut self, s: f32) {
        let slice = self.as_mut_slice();
        for i in 0..slice.len() {
            unsafe {
                *slice.get_unchecked_mut(i) *= s;
            }
        }
    }

    #[inline]
    pub fn add_tensor(&mut self, other: &Tensor) {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);

        let s1 = self.as_mut_slice();
        let s2 = other.as_slice();

        // Process in chunks for better vectorization
        let chunks = s1.len() / 8;
        let remainder = s1.len() % 8;

        unsafe {
            for i in 0..chunks {
                let idx = i * 8;
                *s1.get_unchecked_mut(idx) += *s2.get_unchecked(idx);
                *s1.get_unchecked_mut(idx + 1) += *s2.get_unchecked(idx + 1);
                *s1.get_unchecked_mut(idx + 2) += *s2.get_unchecked(idx + 2);
                *s1.get_unchecked_mut(idx + 3) += *s2.get_unchecked(idx + 3);
                *s1.get_unchecked_mut(idx + 4) += *s2.get_unchecked(idx + 4);
                *s1.get_unchecked_mut(idx + 5) += *s2.get_unchecked(idx + 5);
                *s1.get_unchecked_mut(idx + 6) += *s2.get_unchecked(idx + 6);
                *s1.get_unchecked_mut(idx + 7) += *s2.get_unchecked(idx + 7);
            }

            let start = chunks * 8;
            for i in 0..remainder {
                *s1.get_unchecked_mut(start + i) += *s2.get_unchecked(start + i);
            }
        }
    }

    #[inline]
    pub fn sub_tensor(&mut self, other: &Tensor) {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);

        let s1 = self.as_mut_slice();
        let s2 = other.as_slice();
        for i in 0..s1.len() {
            unsafe {
                *s1.get_unchecked_mut(i) -= *s2.get_unchecked(i);
            }
        }
    }

    #[inline]
    pub fn hadamard(&mut self, other: &Tensor) {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);

        let s1 = self.as_mut_slice();
        let s2 = other.as_slice();
        for i in 0..s1.len() {
            unsafe {
                *s1.get_unchecked_mut(i) *= *s2.get_unchecked(i);
            }
        }
    }

    pub fn transpose(&self) -> Tensor {
        let mut result = Tensor::zeros(self.cols, self.rows);
        unsafe {
            // Cache-friendly transpose with tiling
            const BLOCK: usize = 32;
            for i0 in (0..self.rows).step_by(BLOCK) {
                for j0 in (0..self.cols).step_by(BLOCK) {
                    for i in i0..((i0 + BLOCK).min(self.rows)) {
                        for j in j0..((j0 + BLOCK).min(self.cols)) {
                            *result.data.add(j * result.cols + i) =
                                *self.data.add(i * self.cols + j);
                        }
                    }
                }
            }
        }
        result
    }

    #[inline]
    pub fn map<F>(&mut self, f: F) where F: Fn(f32) -> f32 {
        let slice = self.as_mut_slice();
        for val in slice.iter_mut() {
            *val = f(*val);
        }
    }

    #[inline]
    pub fn sum(&self) -> f32 {
        let slice = self.as_slice();
        let mut sum = 0.0;
        // Unroll for better vectorization
        let chunks = slice.len() / 8;
        let remainder = slice.len() % 8;

        unsafe {
            for i in 0..chunks {
                let idx = i * 8;
                sum += slice.get_unchecked(idx)
                    + slice.get_unchecked(idx + 1)
                    + slice.get_unchecked(idx + 2)
                    + slice.get_unchecked(idx + 3)
                    + slice.get_unchecked(idx + 4)
                    + slice.get_unchecked(idx + 5)
                    + slice.get_unchecked(idx + 6)
                    + slice.get_unchecked(idx + 7);
            }

            let start = chunks * 8;
            for i in 0..remainder {
                sum += slice.get_unchecked(start + i);
            }
        }
        sum
    }

    #[inline]
    pub fn mean(&self) -> f32 {
        self.sum() / (self.rows * self.cols) as f32
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if !self.data.is_null() {
            unsafe {
                dealloc(self.data as *mut u8, self.layout);
            }
        }
    }
}

unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}
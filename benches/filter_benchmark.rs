use filter_in_place::{filter_scalar, filter_avx512, filter_avx2, filter_in_place};

// Different mask patterns to test various scenarios
const MASK_ALL: u16 = 0xFFFF;           // All elements pass (no filtering)
const MASK_NONE: u16 = 0x0000;          // No elements pass (all filtered out)
const MASK_HALF_EVEN: u16 = 0x5555;     // Even positions (0,2,4,6,8,10,12,14)
const MASK_HALF_ODD: u16 = 0xAAAA;      // Odd positions (1,3,5,7,9,11,13,15)
const MASK_SPARSE: u16 = 0x1111;        // Sparse: positions 0,4,8,12
const MASK_DENSE: u16 = 0xFFF0;         // Dense: last 12 elements
const MASK_RANDOM: u16 = 0b1010110110101011; // Random pattern

fn main() {
    // Main benchmark runner
    divan::main();
}

// Helper function to create test data
fn create_test_data() -> [i32; 16] {
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
}

// Benchmark group for scalar implementation
#[divan::bench_group]
mod scalar {
    use super::*;

    #[divan::bench(name = "all_pass")]
    fn bench_scalar_all(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_ALL))
    }

    #[divan::bench(name = "none_pass")]
    fn bench_scalar_none(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_NONE))
    }

    #[divan::bench(name = "half_even")]
    fn bench_scalar_half_even(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_HALF_EVEN))
    }

    #[divan::bench(name = "half_odd")]
    fn bench_scalar_half_odd(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_HALF_ODD))
    }

    #[divan::bench(name = "sparse")]
    fn bench_scalar_sparse(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_SPARSE))
    }

    #[divan::bench(name = "dense")]
    fn bench_scalar_dense(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_DENSE))
    }

    #[divan::bench(name = "random")]
    fn bench_scalar_random(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_scalar(&mut data, MASK_RANDOM))
    }
}

// Benchmark group for AVX-512 implementation
#[divan::bench_group]
mod avx512 {
    use super::*;

    #[divan::bench(name = "all_pass")]
    fn bench_avx512_all(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_ALL) })
    }

    #[divan::bench(name = "none_pass")]
    fn bench_avx512_none(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_NONE) })
    }

    #[divan::bench(name = "half_even")]
    fn bench_avx512_half_even(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_HALF_EVEN) })
    }

    #[divan::bench(name = "half_odd")]
    fn bench_avx512_half_odd(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_HALF_ODD) })
    }

    #[divan::bench(name = "sparse")]
    fn bench_avx512_sparse(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_SPARSE) })
    }

    #[divan::bench(name = "dense")]
    fn bench_avx512_dense(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_DENSE) })
    }

    #[divan::bench(name = "random")]
    fn bench_avx512_random(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, MASK_RANDOM) })
    }
}

// Benchmark group for AVX2 implementation
#[divan::bench_group]
mod avx2 {
    use super::*;

    #[divan::bench(name = "all_pass")]
    fn bench_avx2_all(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_ALL) })
    }

    #[divan::bench(name = "none_pass")]
    fn bench_avx2_none(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_NONE) })
    }

    #[divan::bench(name = "half_even")]
    fn bench_avx2_half_even(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_HALF_EVEN) })
    }

    #[divan::bench(name = "half_odd")]
    fn bench_avx2_half_odd(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_HALF_ODD) })
    }

    #[divan::bench(name = "sparse")]
    fn bench_avx2_sparse(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_SPARSE) })
    }

    #[divan::bench(name = "dense")]
    fn bench_avx2_dense(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_DENSE) })
    }

    #[divan::bench(name = "random")]
    fn bench_avx2_random(bencher: divan::Bencher) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("bmi2") {
            return;
        }
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| unsafe { filter_avx2(&mut data, MASK_RANDOM) })
    }
}

// Benchmark group for runtime dispatch
#[divan::bench_group]
mod dispatch {
    use super::*;

    #[divan::bench(name = "all_pass")]
    fn bench_dispatch_all(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_ALL))
    }

    #[divan::bench(name = "none_pass")]
    fn bench_dispatch_none(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_NONE))
    }

    #[divan::bench(name = "half_even")]
    fn bench_dispatch_half_even(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_HALF_EVEN))
    }

    #[divan::bench(name = "half_odd")]
    fn bench_dispatch_half_odd(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_HALF_ODD))
    }

    #[divan::bench(name = "sparse")]
    fn bench_dispatch_sparse(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_SPARSE))
    }

    #[divan::bench(name = "dense")]
    fn bench_dispatch_dense(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_DENSE))
    }

    #[divan::bench(name = "random")]
    fn bench_dispatch_random(bencher: divan::Bencher) {
        bencher
            .with_inputs(create_test_data)
            .bench_values(|mut data| filter_in_place(&mut data, MASK_RANDOM))
    }
}
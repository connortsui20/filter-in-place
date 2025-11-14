use filter_in_place::filter_scalar;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use filter_in_place::filter_avx512;

fn main() {
    divan::main();
}

// Create masks with different patterns
fn create_all_pass_mask(size: usize) -> Vec<u8> {
    vec![0xFF; size.div_ceil(8)]
}

fn create_none_pass_mask(size: usize) -> Vec<u8> {
    vec![0x00; size.div_ceil(8)]
}

fn create_alternating_even_mask(size: usize) -> Vec<u8> {
    vec![0x55; size.div_ceil(8)] // 01010101
}

// fn create_sparse_mask(size: usize) -> Vec<u8> {
//     vec![0x11; size.div_ceil(8)] // 00010001
// }

// fn create_dense_mask(size: usize) -> Vec<u8> {
//     vec![0xF0; size.div_ceil(8)] // 11110000
// }

// Benchmark different data sizes
const SIZES: &[usize] = &[1 << 6, 1 << 10, 1 << 14, 1 << 20, 1 << 24];

#[divan::bench_group]
mod filter_scalar_i32 {
    use super::*;

    #[divan::bench(args = SIZES)]
    fn all_pass(bencher: divan::Bencher, size: usize) {
        let mask = create_all_pass_mask(size);
        bencher
            .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
            .bench_values(|mut data| filter_scalar(&mut data, &mask))
    }

    #[divan::bench(args = SIZES)]
    fn none_pass(bencher: divan::Bencher, size: usize) {
        let mask = create_none_pass_mask(size);
        bencher
            .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
            .bench_values(|mut data| filter_scalar(&mut data, &mask))
    }

    #[divan::bench(args = SIZES)]
    fn alternating(bencher: divan::Bencher, size: usize) {
        let mask = create_alternating_even_mask(size);
        bencher
            .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
            .bench_values(|mut data| filter_scalar(&mut data, &mask))
    }

    // #[divan::bench(args = SIZES)]
    // fn sparse(bencher: divan::Bencher, size: usize) {
    //     let mask = create_sparse_mask(size);
    //     bencher
    //         .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
    //         .bench_values(|mut data| filter_scalar(&mut data, &mask))
    // }

    // #[divan::bench(args = SIZES)]
    // fn dense(bencher: divan::Bencher, size: usize) {
    //     let mask = create_dense_mask(size);
    //     bencher
    //         .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
    //         .bench_values(|mut data| filter_scalar(&mut data, &mask))
    // }
}

#[divan::bench_group]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod filter_avx512_i32 {
    use super::*;

    #[divan::bench(args = SIZES)]
    fn all_pass(bencher: divan::Bencher, size: usize) {
        let mask = create_all_pass_mask(size);
        bencher
            .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, &mask) })
    }

    #[divan::bench(args = SIZES)]
    fn none_pass(bencher: divan::Bencher, size: usize) {
        let mask = create_none_pass_mask(size);
        bencher
            .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, &mask) })
    }

    #[divan::bench(args = SIZES)]
    fn alternating(bencher: divan::Bencher, size: usize) {
        let mask = create_alternating_even_mask(size);
        bencher
            .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, &mask) })
    }

    // #[divan::bench(args = SIZES)]
    // fn sparse(bencher: divan::Bencher, size: usize) {
    //     let mask = create_sparse_mask(size);
    //     bencher
    //         .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
    //         .bench_values(|mut data| unsafe { filter_avx512(&mut data, &mask) })
    // }

    // #[divan::bench(args = SIZES)]
    // fn dense(bencher: divan::Bencher, size: usize) {
    //     let mask = create_dense_mask(size);
    //     bencher
    //         .with_inputs(|| (0..size as i32).collect::<Vec<_>>())
    //         .bench_values(|mut data| unsafe { filter_avx512(&mut data, &mask) })
    // }
}

// Throughput benchmark - measure GB/s
#[divan::bench_group]
mod throughput {
    use super::*;

    const LARGE_SIZE: usize = 1024 * 1024; // 1M elements = 4MB

    #[divan::bench(name = "scalar")]
    fn scalar_throughput(bencher: divan::Bencher) {
        let mask = create_alternating_even_mask(LARGE_SIZE);
        bencher
            .counter(divan::counter::BytesCount::new(LARGE_SIZE * 4))
            .with_inputs(|| (0..LARGE_SIZE as i32).collect::<Vec<_>>())
            .bench_values(|mut data| filter_scalar(&mut data, &mask))
    }

    #[divan::bench(name = "avx512")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn avx512_throughput(bencher: divan::Bencher) {
        let mask = create_alternating_even_mask(LARGE_SIZE);
        bencher
            .counter(divan::counter::BytesCount::new(LARGE_SIZE * 4))
            .with_inputs(|| (0..LARGE_SIZE as i32).collect::<Vec<_>>())
            .bench_values(|mut data| unsafe { filter_avx512(&mut data, &mask) })
    }
}

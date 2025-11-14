use super::*;

fn create_mask(bits: &[bool]) -> Vec<u8> {
    let mut mask = vec![0u8; bits.len().div_ceil(8)];
    for (i, &bit) in bits.iter().enumerate() {
        if bit {
            mask[i / 8] |= 1 << (i % 8);
        }
    }
    mask
}

fn test_implementation<F>(filter_fn: F)
where
    F: Fn(&mut [i32], &[u8]) -> usize,
{
    // Test 1: Small array - all elements pass
    let mut data = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let mask = vec![0xFF]; // All 1s
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 8);
    assert_eq!(&data[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);

    // Test 2: Small array - no elements pass
    let mut data = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let mask = vec![0x00]; // All 0s
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 0);

    // Test 3: Small array - every other element
    let mut data = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let mask = vec![0x55]; // 01010101
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 4);
    assert_eq!(&data[..4], &[0, 2, 4, 6]);

    // Test 4: 16 elements - all pass
    let mut data: Vec<i32> = (0..16).collect();
    let mask = vec![0xFF, 0xFF];
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 16);
    assert_eq!(
        &data[..16],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );

    // Test 5: 16 elements - alternating pattern
    let mut data: Vec<i32> = (0..16).collect();
    let mask = vec![0xAA, 0xAA]; // 10101010 10101010
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 8);
    assert_eq!(&data[..8], &[1, 3, 5, 7, 9, 11, 13, 15]);

    // Test 6: Larger array (32 elements)
    let mut data: Vec<i32> = (0..32).collect();
    let mask = vec![0xFF, 0x00, 0xFF, 0x00]; // First and third bytes
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 16);
    assert_eq!(
        &data[..16],
        &[0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]
    );

    // Test 7: Non-aligned size (23 elements)
    let mut data: Vec<i32> = (0..23).collect();
    let mask = create_mask(&[
        true, false, true, false, true, false, true, false, // byte 0
        false, true, false, true, false, true, false, true, // byte 1
        true, true, false, false, true, true, false, // byte 2 (partial)
    ]);
    let count = filter_fn(&mut data, &mask);
    assert_eq!(count, 12);
    assert_eq!(&data[..12], &[0, 2, 4, 6, 9, 11, 13, 15, 16, 17, 20, 21]);
}

#[test]
fn test_scalar() {
    test_implementation(filter_scalar);
}

#[test]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn test_avx512() {
    test_implementation(|data, mask| unsafe { filter_avx512(data, mask) });
}

#[test]
fn test_runtime_dispatch() {
    test_implementation(filter_in_place);
}

#[test]
fn test_all_implementations_match() {
    // Test that all available implementations produce the same results

    // Test various sizes and patterns
    let test_cases = vec![
        (8, vec![0xAA]),                    // 8 elements, alternating
        (16, vec![0xFF, 0xFF]),             // 16 elements, all pass
        (16, vec![0x00, 0x00]),             // 16 elements, none pass
        (32, vec![0x55, 0x55, 0x55, 0x55]), // 32 elements, alternating
        (24, vec![0xFF, 0x00, 0xFF]),       // 24 elements, mixed
        (100, vec![0xFF; 13]),              // 100 elements (needs 13 bytes)
    ];

    for (size, mask) in test_cases {
        let mut data_scalar: Vec<i32> = (0..size).collect();

        let count_scalar = filter_scalar(&mut data_scalar, &mask);

        // Test AVX-512 on x86/x86_64
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let mut data_avx512: Vec<i32> = (0..size).collect();
            let count_avx512 = unsafe { filter_avx512(&mut data_avx512, &mask) };
            assert_eq!(
                count_scalar, count_avx512,
                "Count mismatch for size {}",
                size
            );
            assert_eq!(
                &data_scalar[..count_scalar],
                &data_avx512[..count_avx512],
                "Data mismatch for size {}",
                size
            );
        }

        // Prevent unused variable warnings when not on x86/x86_64
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = count_scalar;
        }
    }
}

#[test]
fn test_large_arrays() {
    // Test with very large arrays to ensure chunking works correctly
    let sizes: Vec<usize> = vec![1024, 1000, 2048, 4096, 10000];

    for size in sizes {
        let mut data: Vec<i32> = (0..size as i32).collect();
        // Create alternating mask
        let mut mask = vec![0u8; size.div_ceil(8)];
        mask.fill(0x55); // 01010101

        let count = filter_in_place(&mut data, &mask);
        assert_eq!(count, size / 2);

        // Verify first few and last few elements
        (0..10.min(count)).for_each(|i| {
            assert_eq!(data[i], (i * 2) as i32);
        });
    }
}

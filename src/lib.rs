use std::arch::x86_64::*;

/// Filter 16 i32 elements in-place using a scalar implementation.
/// Returns the number of elements that passed the filter.
pub fn filter_scalar(data: &mut [i32; 16], mask: u16) -> usize {
    let mut write_pos = 0;

    for read_pos in 0..16 {
        if (mask >> read_pos) & 1 == 1 {
            // Only write if the positions are different
            if write_pos != read_pos {
                data[write_pos] = data[read_pos];
            }
            write_pos += 1;
        }
    }

    write_pos
}

/// Filter 16 i32 elements in-place using AVX-512 compress instruction.
/// Returns the number of elements that passed the filter.
///
/// # Safety
///
/// This function requires the AVX-512F instruction set to be available.
/// The caller must ensure the CPU supports AVX-512F before calling this function.
#[target_feature(enable = "avx512f")]
pub unsafe fn filter_avx512(data: &mut [i32; 16], mask: u16) -> usize {
    unsafe {
        // Load all 16 elements into a 512-bit register
        let src = _mm512_loadu_si512(data.as_ptr() as *const __m512i);

        // Use the mask directly - AVX-512 uses mask registers
        let compressed = _mm512_maskz_compress_epi32(mask, src);

        // Store the compressed result back to the array
        _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, compressed);
    }

    // Return the population count (number of 1s in the mask)
    mask.count_ones() as usize
}

/// Filter 16 i32 elements in-place using AVX2.
/// Returns the number of elements that passed the filter.
///
/// # Safety
///
/// This function requires the AVX2 and BMI2 instruction sets to be available.
/// The caller must ensure the CPU supports both AVX2 and BMI2 before calling this function.
#[target_feature(enable = "avx2", enable = "bmi2")]
pub unsafe fn filter_avx2(data: &mut [i32; 16], mask: u16) -> usize {
    unsafe {
        use std::arch::x86_64::{_mm256_permutevar8x32_epi32, _mm256_storeu_si256};

        // Process in two halves of 8 elements each
        let mask_low = (mask & 0xFF) as u8;
        let mask_high = ((mask >> 8) & 0xFF) as u8;

        let mut write_pos = 0;

        // Process first 8 elements
        if mask_low != 0 {
            let src_low = _mm256_loadu_si256(data.as_ptr() as *const __m256i);

            // Build the shuffle mask by iterating through mask bits
            let mut shuffle_mask = [0u8; 8];
            let mut out_idx = 0;

            for i in 0..8 {
                if (mask_low >> i) & 1 == 1 {
                    shuffle_mask[out_idx] = i;
                    out_idx += 1;
                }
            }

            // Fill remaining positions with 0 (to avoid undefined behavior)
            shuffle_mask[out_idx..8].fill(0);

            // Convert u8 indices to i32 for the permute instruction
            let shuffle_indices = _mm256_set_epi32(
                shuffle_mask[7] as i32,
                shuffle_mask[6] as i32,
                shuffle_mask[5] as i32,
                shuffle_mask[4] as i32,
                shuffle_mask[3] as i32,
                shuffle_mask[2] as i32,
                shuffle_mask[1] as i32,
                shuffle_mask[0] as i32,
            );

            let compressed_low = _mm256_permutevar8x32_epi32(src_low, shuffle_indices);

            // Store the compressed result to a temporary buffer
            let mut temp = [0i32; 8];
            _mm256_storeu_si256(temp.as_mut_ptr() as *mut __m256i, compressed_low);

            // Copy only the valid elements
            let count_low = mask_low.count_ones() as usize;
            for &val in temp.iter().take(count_low) {
                data[write_pos] = val;
                write_pos += 1;
            }
        }

        // Process second 8 elements
        if mask_high != 0 {
            let src_high = _mm256_loadu_si256(data.as_ptr().add(8) as *const __m256i);

            // Build the shuffle mask by iterating through mask bits
            let mut shuffle_mask = [0u8; 8];
            let mut out_idx = 0;

            for i in 0..8 {
                if (mask_high >> i) & 1 == 1 {
                    shuffle_mask[out_idx] = i;
                    out_idx += 1;
                }
            }

            // Fill remaining positions with 0
            shuffle_mask[out_idx..8].fill(0);

            // Convert u8 indices to i32 for the permute instruction
            let shuffle_indices = _mm256_set_epi32(
                shuffle_mask[7] as i32,
                shuffle_mask[6] as i32,
                shuffle_mask[5] as i32,
                shuffle_mask[4] as i32,
                shuffle_mask[3] as i32,
                shuffle_mask[2] as i32,
                shuffle_mask[1] as i32,
                shuffle_mask[0] as i32,
            );

            let compressed_high = _mm256_permutevar8x32_epi32(src_high, shuffle_indices);

            // Store the compressed result to a temporary buffer
            let mut temp = [0i32; 8];
            _mm256_storeu_si256(temp.as_mut_ptr() as *mut __m256i, compressed_high);

            // Copy only the valid elements
            let count_high = mask_high.count_ones() as usize;
            for &val in temp.iter().take(count_high) {
                data[write_pos] = val;
                write_pos += 1;
            }
        }

        write_pos
    }
}

/// Runtime dispatch function that selects the best available implementation
pub fn filter_in_place(data: &mut [i32; 16], mask: u16) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { filter_avx512(data, mask) };
        }

        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2") {
            return unsafe { filter_avx2(data, mask) };
        }
    }

    filter_scalar(data, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_implementation<F>(filter_fn: F)
    where
        F: Fn(&mut [i32; 16], u16) -> usize,
    {
        // Test 1: All elements pass (mask = all 1s)
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0xFFFF;
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 16);
        assert_eq!(data, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);

        // Test 2: No elements pass (mask = 0)
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0x0000;
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 0);

        // Test 3: Every other element (mask = 0xAAAA = 1010101010101010)
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0xAAAA;
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 8);
        assert_eq!(&data[..8], &[1, 3, 5, 7, 9, 11, 13, 15]);

        // Test 4: Every other element starting with first (mask = 0x5555 = 0101010101010101)
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0x5555;
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 8);
        assert_eq!(&data[..8], &[0, 2, 4, 6, 8, 10, 12, 14]);

        // Test 5: Only first 4 elements (mask = 0x000F)
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0x000F;
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 4);
        assert_eq!(&data[..4], &[0, 1, 2, 3]);

        // Test 6: Only last 4 elements (mask = 0xF000)
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0xF000;
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 4);
        assert_eq!(&data[..4], &[12, 13, 14, 15]);

        // Test 7: Random pattern
        let mut data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mask = 0b1100110011001100; // Elements at positions 2,3,6,7,10,11,14,15
        let count = filter_fn(&mut data, mask);
        assert_eq!(count, 8);
        assert_eq!(&data[..8], &[2, 3, 6, 7, 10, 11, 14, 15]);
    }

    #[test]
    fn test_scalar() {
        test_implementation(filter_scalar);
    }

    #[test]
    fn test_avx512() {
        if is_x86_feature_detected!("avx512f") {
            test_implementation(|data, mask| unsafe { filter_avx512(data, mask) });
        } else {
            println!("Skipping AVX-512 test - not supported on this CPU");
        }
    }

    #[test]
    fn test_avx2() {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2") {
            test_implementation(|data, mask| unsafe { filter_avx2(data, mask) });
        } else {
            println!("Skipping AVX2 test - not supported on this CPU");
        }
    }

    #[test]
    fn test_runtime_dispatch() {
        test_implementation(filter_in_place);
    }

    #[test]
    fn test_all_implementations_match() {
        // Test that all available implementations produce the same results
        let test_masks = [
            0x0000, 0xFFFF, 0xAAAA, 0x5555, 0x000F, 0xF000,
            0b1100110011001100, 0b1111000011110000, 0b0001001000010010,
        ];

        for mask in test_masks {
            let mut data_scalar = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
            let count_scalar = filter_scalar(&mut data_scalar, mask);

            // Test AVX-512 if available
            if is_x86_feature_detected!("avx512f") {
                let mut data_avx512 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                let count_avx512 = unsafe { filter_avx512(&mut data_avx512, mask) };
                assert_eq!(count_scalar, count_avx512, "Count mismatch for mask {:#06x}", mask);
                assert_eq!(&data_scalar[..count_scalar], &data_avx512[..count_avx512],
                          "Data mismatch for mask {:#06x}", mask);
            }

            // Test AVX2 if available
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2") {
                let mut data_avx2 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                let count_avx2 = unsafe { filter_avx2(&mut data_avx2, mask) };
                assert_eq!(count_scalar, count_avx2, "Count mismatch for mask {:#06x}", mask);
                assert_eq!(&data_scalar[..count_scalar], &data_avx2[..count_avx2],
                          "Data mismatch for mask {:#06x}", mask);
            }
        }
    }
}
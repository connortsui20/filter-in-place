#![cfg(any(target_arch = "x86", target_arch = "x86_64"))]

use std::arch::x86_64::*;

mod simd_compress;
pub use simd_compress::SimdCompress;

/// Filter a mutable slice of elements in-place depending on the given mask.
///
/// The mask is represented as a slice of bytes (LSB is the first element).
///
/// Returns the true count of the mask.
///
/// # Panics
///
/// Panics if `mask.len() != data.len().div_ceil(8)`.
pub fn filter_in_place(data: &mut [i32], mask: &[u8]) -> usize {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx512f"
    ))]
    return unsafe { filter_avx512(data, mask) };

    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx512f"
    )))]
    return filter_scalar(data, mask);
}

/// Filter a mutable slice of elements in-place depending on the given mask.
///
/// The mask is represented as a slice of bytes (LSB is the first element).
///
/// Returns the true count of the mask.
///
/// This function uses a scalar implementation that simply uses a read and write pointer to write
/// values to the correct places in memory.
///
/// # Panics
///
/// Panics if `mask.len() != data.len().div_ceil(8)`.
pub fn filter_scalar(data: &mut [i32], mask: &[u8]) -> usize {
    assert_eq!(
        mask.len(),
        data.len().div_ceil(8),
        "Mask length must be data.len().div_ceil(8)"
    );

    let mut write_pos = 0;
    let data_len = data.len();

    for read_pos in 0..data_len {
        let byte_idx = read_pos / 8;
        let bit_idx = read_pos % 8;

        if (mask[byte_idx] >> bit_idx) & 1 == 1 {
            data[write_pos] = data[read_pos];
            write_pos += 1;
        }
    }

    write_pos
}

/// Filter a mutable slice of elements in-place depending on the given mask.
///
/// The mask is represented as a slice of bytes (LSB is the first element).
///
/// Returns the true count of the mask.
///
/// This function uses a scalar implementation that simply uses a read and write pointer to write
/// values to the correct places in memory.
///
/// # Panics
///
/// Panics if `mask.len() != data.len().div_ceil(8)`.
///
/// # Safety
///
/// This function requires the AVX-512F instruction set to be available.
/// The caller must ensure the CPU supports AVX-512F before calling this function.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,popcnt")]
pub unsafe fn filter_avx512(data: &mut [i32], mask: &[u8]) -> usize {
    assert_eq!(
        mask.len(),
        data.len().div_ceil(8),
        "Mask length must be data.len().div_ceil(8)"
    );

    let data_len = data.len();
    let mut write_pos = 0;

    // Pre-calculate loop bounds to eliminate branch misprediction in the hot loop.
    // This tells us exactly how many full 16-element chunks we can process.
    let full_chunks = data_len / 16;
    let remainder = data_len % 16;

    // Process full 16-element chunks with no branches in the loop.
    for chunk_idx in 0..full_chunks {
        let read_pos = chunk_idx * 16;
        let mask_pos = chunk_idx * 2;

        // For all full chunks, we can safely read 2 bytes from `mask`.
        // SAFETY: `mask_pos + 2 <= mask.len()` for all full chunks by construction.
        let mask16 =
            unsafe { core::ptr::read_unaligned(mask.as_ptr().add(mask_pos) as *const u16) };

        // Skip SIMD operations if there are no elements to keep.
        // This branch is predictable since mask patterns often have runs of 0s or 1s.
        if mask16 != 0 {
            // Load 16 `i32` elements (512 bits) into the SIMD register.
            // SAFETY: `read_pos + 16 <= data.len()` for all full chunks.
            let src = unsafe { _mm512_loadu_si512(data.as_ptr().add(read_pos) as *const __m512i) };

            // This AVX-512 SIMD instruction pushes all elements to the left where the mask bit = 1.
            let filtered = _mm512_maskz_compress_epi32(mask16, src);

            // Write the filtered result back to memory.
            // SAFETY: `write_pos + popcnt(mask16) <= data.len()` since we're compacting.
            unsafe {
                _mm512_storeu_si512(data.as_mut_ptr().add(write_pos) as *mut __m512i, filtered)
            };

            // Uses the hardware `popcount` instruction if available.
            write_pos += mask16.count_ones() as usize;
        }
    }

    // Handle the final partial chunk (0-15 elements).
    if remainder > 0 {
        let read_pos = full_chunks * 16;
        let mask_pos = full_chunks * 2;

        // We need to be careful here as we might not have 2 full bytes.
        let mask16 = if mask_pos + 1 < mask.len() {
            // We have 2 bytes (common case when remainder > 8).
            // Safety: mask_pos + 2 <= mask.len() verified by condition.
            unsafe { std::ptr::read_unaligned(mask.as_ptr().add(mask_pos) as *const u16) }
        } else {
            // Only 1 byte left (remainder <= 8).
            mask[mask_pos] as u16
        };

        // Mask out bits beyond the remainder to avoid reading past data bounds.
        let valid_mask = mask16 & ((1u16 << remainder) - 1);

        if valid_mask != 0 {
            // For the remainder, we need to be careful about reading and writing.
            // We can't safely read or write a full 512-bit register at the boundary.

            // Fall back to scalar processing for the remainder.
            // This is simpler and safer than trying to do partial SIMD operations.
            for i in 0..remainder {
                let read_idx = read_pos + i;
                let bit_idx = read_idx % 8;
                let byte_idx = read_idx / 8;

                if (mask[byte_idx] >> bit_idx) & 1 == 1 {
                    data[write_pos] = data[read_idx];
                    write_pos += 1;
                }
            }
        }
    }

    write_pos
}

#[cfg(test)]
mod tests;

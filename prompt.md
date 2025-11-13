I'm implementing an in-place filter operation for buffers using SIMD instructions. I want to filter elements based on a bitmask, compacting matching elements to the front of the buffer.

## Context & Key Insights

**How vcompressd works (AVX-512):**
- Takes a source vector and a mask register
- Packs elements where mask bit = 1 into contiguous positions starting from lane 0
- Example: `[A,B,C,D]` with mask `1010` → `[A,C,0,0]`

**In-place safety:**
- Writing all elements after compression is SAFE because:
  - We've already copied source data into registers before writing
  - `dst_idx ≤ src_idx` invariant holds (dst advances by popcount, src by element count)
  - We never overwrite unread future data

**Mask representation:**
- Using `&[u8]` for the mask is cleanest
- Bit N controls element N (LSB of byte 0 = bit 0)
- No endianness concerns on x86-64 (always little-endian)

## Current Goal

Start with a working i32 implementation to test and benchmark, supporting multiple SIMD instruction sets with runtime dispatch. Then generalize to all integer and float types (i8, i16, i32, i64, f32, f64).

**SIMD backend support needed:**
- AVX-512F: Has native compress instructions (`vcompressd`, etc.) - 512-bit vectors
- AVX2: No native compress, will need shuffle-based approach - 256-bit vectors
- Scalar fallback: For CPUs without SIMD or as baseline for benchmarking
- (Future: SSE, NEON for ARM?)

**Feature requirements by type:**
- i32, i64, f32, f64 with AVX-512: AVX-512F (baseline, Ice Lake+, Zen 4+)
- i8, i16 with AVX-512: AVX-512VBMI2 (newer CPUs only, Ice Lake+)
- AVX2: Widely available (Haswell 2013+)

## Code Structure Needed

1. Runtime feature detection and dispatch
2. AVX-512F implementation for i32 (native compress)
3. AVX2 implementation for i32 (shuffle-based or other technique)
4. Scalar fallback for comparison/benchmarking
5. Eventually: generic trait-based approach supporting all types and SIMD backends

## Questions to Address

- How should I structure the trait/dispatch system to support multiple SIMD backends?
- What's the best approach for AVX2 without native compress? (lookup tables, shuffle masks?)
- Should I use runtime dispatch or compile-time feature flags?
- How should I structure benchmarks to compare scalar vs AVX2 vs AVX-512?
- Any optimizations for the tail handling?

Please help me implement and benchmark this, starting with the i32 version supporting AVX-512, AVX2, and scalar.
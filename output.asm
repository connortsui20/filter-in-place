filter_in_place::filter_avx512_i32:
	; === FUNCTION PROLOGUE & PARAMETER VALIDATION ===
	; Parameters: rdi = data ptr, rsi = data.len(), rdx = mask ptr, rcx = mask.len()
	push rbp                        ; Save callee-saved registers
	push r14
	push rbx
	sub rsp, 64                     ; Allocate 64 bytes of stack space

	; --- Validate: assert_eq!(mask.len(), data.len().div_ceil(8)) ---
	mov qword ptr [rsp], rcx        ; Save mask.len() to stack
	mov rax, rsi                    ; rax = data.len()
	shr rax, 3                      ; rax = data.len() / 8
	mov r8d, esi                    ; r8 = data.len() (lower 32 bits)
	and r8d, 7                      ; r8 = data.len() % 8
	cmp r8, 1                       ; Check if remainder != 0
	sbb rax, -1                     ; rax = div_ceil(data.len(), 8) = (len/8) + (rem!=0 ? 1 : 0)
	mov qword ptr [rsp + 8], rax    ; Save expected mask length
	cmp rcx, rax                    ; Compare actual vs expected mask length
	jne .LBB0_18                    ; Jump to panic if not equal
	; === LOOP SETUP & BOUNDS CALCULATION ===
	mov r10d, esi                  ; r10 = data.len()
	and r10d, 15                   ; r10 = remainder = data.len() % 16 (last 0-15 elements)
	cmp rsi, 16                    ; Check if we have at least 16 elements
	jae .LBB0_3                    ; If yes, go to main processing
	xor eax, eax                   ; Otherwise: write_pos = 0
	jmp .LBB0_9                    ; Skip to remainder handling (< 16 elements total)

.LBB0_3:                               ; --- Setup for chunks of 16 ---
	mov r9, rsi                    ; r9 = data.len()
	shr r9, 4                      ; r9 = full_chunks = data.len() / 16
	cmp r9, 1                      ; Check if only 1 chunk
	jne .LBB0_5                    ; If multiple chunks, go to unrolled loop setup
	xor eax, eax                   ; Single chunk: write_pos = 0
	xor r8d, r8d                   ; chunk_idx = 0
	jmp .LBB0_7                    ; Handle single chunk case

.LBB0_5:                               ; --- Setup for 2x unrolled loop ---
	and r9, -2                     ; r9 = chunks rounded down to even (for 2x unrolling)
	lea r11, [rdi + 64]            ; r11 = data_ptr + 64 bytes (for second iteration)
	xor eax, eax                   ; write_pos = 0
	xor r8d, r8d                   ; chunk_idx = 0
	; === MAIN LOOP - 2x UNROLLED (processes 32 elements per iteration) ===
	; Register usage: r8=chunk_idx, r9=chunk_count, r11=read_ptr, rax=write_pos
.LBB0_6:
	; --- FIRST ITERATION: Process chunk at index r8 ---
	movzx ebx, word ptr [rdx + 2*r8]       ; Load 16-bit mask (2 bytes) for this chunk
	vmovdqu64 zmm0, zmmword ptr [r11 - 64] ; Load 16 i32s (64 bytes) from data
	popcnt r14d, ebx                       ; Count set bits in mask (hardware popcount)
	kmovw k1, ebx                          ; Move mask to AVX-512 mask register k1
	vpcompressd zmm0 {k1} {z}, zmm0        ; COMPRESS: keep elements where mask=1, zero rest
	vmovdqu64 zmmword ptr [rdi + 4*rax], zmm0 ; Store compressed result at write_pos
	add r14, rax                           ; r14 = write_pos + popcount (next write position)

	; --- SECOND ITERATION: Process chunk at index r8+1 ---
	movzx ebx, word ptr [rdx + 2*r8 + 2]   ; Load next 16-bit mask
	popcnt eax, ebx                        ; Count set bits
	kmovw k1, ebx                          ; Move mask to k1
	add r8, 2                              ; chunk_idx += 2 (processed 2 chunks)
	vmovdqu64 zmm0, zmmword ptr [r11]      ; Load next 16 i32s
	vpcompressd zmm0 {k1} {z}, zmm0        ; COMPRESS operation
	vmovdqu64 zmmword ptr [rdi + 4*r14], zmm0 ; Store at position from first iteration
	add rax, r14                           ; write_pos += (first_popcount + second_popcount)
	sub r11, -128                          ; r11 += 128 (advance read ptr by 2 chunks)
	cmp r9, r8                             ; Check if processed all even chunks
	jne .LBB0_6                            ; Loop back if more chunks to process
	; === HANDLE ODD CHUNK (if total chunks is odd) ===
.LBB0_7:
	test sil, 16                           ; Check bit 4 of data.len() (is there an odd chunk?)
	je .LBB0_9                             ; Skip if no odd chunk
	movzx r9d, word ptr [rdx + 2*r8]       ; Load mask for odd chunk
	shl r8, 6                              ; r8 = chunk_idx * 64 (byte offset)
	vmovdqu64 zmm0, zmmword ptr [rdi + r8] ; Load 16 i32s for odd chunk
	popcnt r8d, r9d                        ; Count set bits in mask
	kmovw k1, r9d                          ; Move mask to k1
	vpcompressd zmm0 {k1} {z}, zmm0        ; COMPRESS operation
	vmovdqu64 zmmword ptr [rdi + 4*rax], zmm0 ; Store compressed result
	add rax, r8                            ; write_pos += popcount

	; === REMAINDER HANDLING (last 0-15 elements) ===
.LBB0_9:
	test r10, r10                          ; Check if remainder == 0
	je .LBB0_17                            ; If no remainder, jump to epilogue
	mov r11, rsi                           ; r11 = data.len()
	and r11, -16                           ; r11 = (data.len() / 16) * 16 = base read position
	lea rbx, [rdi + 4*r11]                 ; rbx = data_ptr + base_read_pos * 4 (byte offset)
	xor r14d, r14d                         ; i = 0 (loop counter for remainder)
	jmp .LBB0_11                           ; Start remainder loop
	; --- Scalar loop increment ---
.LBB0_16:
	inc r14                                ; i++
	cmp r10, r14                           ; Check if i == remainder
	je .LBB0_17                            ; If done with remainder, jump to epilogue

	; --- Scalar loop body (processes one element at a time) ---
.LBB0_11:
	lea r8, [r11 + r14]                    ; r8 = read_idx = base_read_pos + i
	mov r9, r8                             ; r9 = read_idx
	shr r9, 3                              ; r9 = byte_idx = read_idx / 8
	cmp r9, rcx                            ; Bounds check: byte_idx < mask.len()
	jae .LBB0_19                           ; Panic if out of bounds
	movzx r9d, byte ptr [rdx + r9]         ; Load mask byte at byte_idx
	mov ebp, r14d                          ; ebp = i
	and ebp, 7                             ; ebp = bit_idx = i % 8
	bt r9d, ebp                            ; Test bit at position bit_idx in mask byte
	jae .LBB0_16                           ; If bit is 0, skip to next iteration

	; --- Copy element if mask bit is set ---
	cmp r8, rsi                            ; Bounds check: read_idx < data.len()
	jae .LBB0_20                           ; Panic if out of bounds
	cmp rax, rsi                           ; Bounds check: write_pos < data.len()
	jae .LBB0_21                           ; Panic if out of bounds
	mov r8d, dword ptr [rbx + 4*r14]       ; Load data[read_idx] (i32 = 4 bytes)
	mov dword ptr [rdi + 4*rax], r8d       ; Store at data[write_pos]
	inc rax                                ; write_pos++
	jmp .LBB0_16                           ; Continue loop

	; === FUNCTION EPILOGUE ===
.LBB0_17:
	add rsp, 64                            ; Deallocate stack space
	pop rbx                                ; Restore callee-saved registers
	pop r14
	pop rbp
	vzeroupper                             ; Clear upper YMM/ZMM bits (avoid SSE/AVX transition penalty)
	ret                                    ; Return write_pos in rax
	; === PANIC HANDLERS ===
	; These are called when assertions or bounds checks fail

	; --- Panic: mask.len() != data.len().div_ceil(8) ---
.LBB0_18:
	lea rax, [rip + .Lanon.efe09b72dd29278608ad858fdf566b1d.2]
	mov qword ptr [rsp + 16], rax
	mov qword ptr [rsp + 24], 1
	mov qword ptr [rsp + 32], 8
	vxorps xmm0, xmm0, xmm0
	vmovups xmmword ptr [rsp + 40], xmm0
	lea r8, [rip + .Lanon.efe09b72dd29278608ad858fdf566b1d.3]
	mov rsi, rsp
	lea rdx, [rsp + 8]
	lea rcx, [rsp + 16]
	xor edi, edi
	call qword ptr [rip + core::panicking::assert_failed@GOTPCREL]

	; --- Panic: mask byte index out of bounds ---
.LBB0_19:
	lea rdx, [rip + .Lanon.efe09b72dd29278608ad858fdf566b1d.4]
	mov rdi, r9                           ; Index that failed
	mov rsi, rcx                           ; Bound (mask.len())
	vzeroupper
	call qword ptr [rip + core::panicking::panic_bounds_check@GOTPCREL]

	; --- Panic: read index out of bounds ---
.LBB0_20:
	lea rdx, [rip + .Lanon.efe09b72dd29278608ad858fdf566b1d.5]
	mov rdi, r8                           ; Index that failed
	vzeroupper
	call qword ptr [rip + core::panicking::panic_bounds_check@GOTPCREL]

	; --- Panic: write position out of bounds ---
.LBB0_21:
	lea rdx, [rip + .Lanon.efe09b72dd29278608ad858fdf566b1d.6]
	mov rdi, rax                          ; Index that failed (write_pos)
	vzeroupper
	call qword ptr [rip + core::panicking::panic_bounds_check@GOTPCREL]

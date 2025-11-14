filter_in_place::filter_avx512:
	push rbp
	push r14
	push rbx
	sub rsp, 64
	mov qword ptr [rsp], rcx
	mov rax, rsi
	shr rax, 3
	mov r8d, esi
	and r8d, 7
	cmp r8, 1
	sbb rax, -1
	mov qword ptr [rsp + 8], rax
	cmp rcx, rax
	jne .LBB0_19
	mov r10d, esi
	and r10d, 15
	cmp rsi, 16
	jae .LBB0_12
	xor eax, eax
.LBB0_3:
	test r10, r10
	je .LBB0_11
	mov r11, rsi
	and r11, -16
	lea rbx, [rdi + 4*r11]
	xor r14d, r14d
	jmp .LBB0_5
.LBB0_10:
	inc r14
	cmp r10, r14
	je .LBB0_11
.LBB0_5:
	lea r8, [r11 + r14]
	mov r9, r8
	shr r9, 3
	cmp r9, rcx
	jae .LBB0_16
	movzx r9d, byte ptr [rdx + r9]
	mov ebp, r14d
	and ebp, 7
	bt r9d, ebp
	jae .LBB0_10
	cmp r8, rsi
	jae .LBB0_17
	cmp rax, rsi
	jae .LBB0_18
	mov r8d, dword ptr [rbx + 4*r14]
	mov dword ptr [rdi + 4*rax], r8d
	inc rax
	jmp .LBB0_10
.LBB0_11:
	add rsp, 64
	pop rbx
	pop r14
	pop rbp
	vzeroupper
	ret
.LBB0_12:
	mov r8, rsi
	shr r8, 4
	xor eax, eax
	mov r9, rdi
	xor r11d, r11d
	jmp .LBB0_13
.LBB0_15:
	inc r11
	add r9, 64
	cmp r8, r11
	je .LBB0_3
.LBB0_13:
	movzx ebx, word ptr [rdx + 2*r11]
	test bx, bx
	je .LBB0_15
	vmovdqu64 zmm0, zmmword ptr [r9]
	kmovw k1, ebx
	vpcompressd zmm0 {k1} {z}, zmm0
	vmovdqu64 zmmword ptr [rdi + 4*rax], zmm0
	movzx ebx, bx
	popcnt ebx, ebx
	add rax, rbx
	jmp .LBB0_15
.LBB0_19:
	lea rax, [rip + .Lanon.2936352d8ffb93a9d43a8a70500822b7.2]
	mov qword ptr [rsp + 16], rax
	mov qword ptr [rsp + 24], 1
	mov qword ptr [rsp + 32], 8
	vxorps xmm0, xmm0, xmm0
	vmovups xmmword ptr [rsp + 40], xmm0
	lea r8, [rip + .Lanon.2936352d8ffb93a9d43a8a70500822b7.3]
	mov rsi, rsp
	lea rdx, [rsp + 8]
	lea rcx, [rsp + 16]
	xor edi, edi
	call qword ptr [rip + core::panicking::assert_failed@GOTPCREL]
.LBB0_16:
	lea rdx, [rip + .Lanon.2936352d8ffb93a9d43a8a70500822b7.4]
	mov rdi, r9
	mov rsi, rcx
	vzeroupper
	call qword ptr [rip + core::panicking::panic_bounds_check@GOTPCREL]
.LBB0_17:
	lea rdx, [rip + .Lanon.2936352d8ffb93a9d43a8a70500822b7.5]
	mov rdi, r8
	vzeroupper
	call qword ptr [rip + core::panicking::panic_bounds_check@GOTPCREL]
.LBB0_18:
	lea rdx, [rip + .Lanon.2936352d8ffb93a9d43a8a70500822b7.6]
	mov rdi, rax
	vzeroupper
	call qword ptr [rip + core::panicking::panic_bounds_check@GOTPCREL]

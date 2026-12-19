package linalg

import "os"

// Micro-kernel in Go assembly for AVX2 + FMA, without cgo. Go 1.27's
// experimental SIMD generates a correct kernel but spills accumulators
// to the stack and multiplies register copies; the assembly keeps the
// whole tile in the 16 YMM registers.

//go:noescape
func microKernelAVX2(kb int, ap, bp, tile *float32)

func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)
func xgetbv() (eax, edx uint32)

// avx2 reports whether the assembly kernel can be used: AVX2 and FMA
// present, YMM state enabled by the OS. INDECIS_NOASM=1 disables it, for
// comparison or as a workaround.
var avx2 = detectAVX2()

func detectAVX2() bool {
	if os.Getenv("INDECIS_NOASM") == "1" {
		return false
	}
	return cpuAVX2()
}

// cpuAVX2 reports whether the CPU and the OS support AVX2 and FMA.
func cpuAVX2() bool {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return false
	}
	_, _, ecx1, _ := cpuid(1, 0)
	const fma, osxsave, avx = 1 << 12, 1 << 27, 1 << 28
	if ecx1&fma == 0 || ecx1&osxsave == 0 || ecx1&avx == 0 {
		return false
	}
	if xcr0, _ := xgetbv(); xcr0&6 != 6 { // XMM and YMM state saved
		return false
	}
	_, ebx7, _, _ := cpuid(7, 0)
	return ebx7&(1<<5) != 0
}

// Assembly reports whether the assembly kernel is active.
func Assembly() bool { return avx2 }

func nr() int {
	if avx2 {
		return 16
	}
	return nrGo()
}

func microKernel(kb int, ap, bp, tile []float32, nr int) {
	if avx2 && nr == 16 {
		if kb == 0 {
			clear(tile[:mr*16])
			return
		}
		_ = ap[kb*mr-1]
		_ = bp[kb*16-1]
		_ = tile[mr*16-1]
		microKernelAVX2(kb, &ap[0], &bp[0], &tile[0])
		return
	}
	microKernelGo(kb, ap, bp, tile, nr)
}

//go:noescape
func microKernelAVX2C(kb int, ap, bp, c *float32, ldc int, accumulate int)

// microKernelC computes a full mr×nr tile straight into C, whose rows are
// ldc elements apart, added to what is there if accumulate. It reports
// false, having done nothing, without a kernel that can. The kernel is
// the AVX2 one, 16 columns wide: nr() is 16 whenever avx2 is set.
func microKernelC(kb int, ap, bp, c []float32, ldc int, accumulate bool) bool {
	if !avx2 || kb == 0 {
		return false
	}
	_ = ap[kb*mr-1]
	_ = bp[kb*16-1]
	_ = c[(mr-1)*ldc+15]
	acc := 0
	if accumulate {
		acc = 1
	}
	microKernelAVX2C(kb, &ap[0], &bp[0], &c[0], ldc, acc)
	return true
}

//go:noescape
func microKernelAVX2CL(kb int, ap *float32, lda int, bp, c *float32, ldc int, accumulate int)

// microKernelCL is microKernelC reading A in place: the mr rows of the
// tile are lda elements apart in a, each with its kb values contiguous.
func microKernelCL(kb int, a []float32, lda int, bp, c []float32, ldc int, accumulate bool) bool {
	if !avx2 || kb == 0 {
		return false
	}
	_ = a[(mr-1)*lda+kb-1]
	_ = bp[kb*16-1]
	_ = c[(mr-1)*ldc+15]
	acc := 0
	if accumulate {
		acc = 1
	}
	microKernelAVX2CL(kb, &a[0], lda, &bp[0], &c[0], ldc, acc)
	return true
}

// directA reports whether the kernels can read an A that is not
// transposed where it is (microKernelCL).
func directA() bool { return avx2 }

//go:noescape
func microKernelVNNI(kq int, ap *uint8, lda int, bp *int8, tile *int32)

// vnni reports whether the int8 AVX-VNNI micro-kernel (VEX form) can be
// used. INDECIS_NOASM=1 disables it too.
var vnni = avx2 && !forceAVX2I8 && detectVNNI()

// forceAVX2I8 (INDECIS_INT8=avx2) turns the VNNI kernels off, to measure
// the AVX2 int8 kernels on a processor that has VNNI.
var forceAVX2I8 = os.Getenv("INDECIS_INT8") == "avx2"

//go:noescape
func microKernelAVX2I8(kq int, ap *uint8, lda int, bp *int8, tile *int32)

//go:noescape
func microKernelAVX2I8Deq(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

//go:noescape
func microKernelAVX2I8DeqC(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

// avx2i8 reports whether the int8 products go through the AVX2 kernels,
// on a processor without VNNI. They need the bytes of B in [-127, 127],
// which the quantization guarantees, and give the same integers.
// INDECIS_INT8=float turns them off.
var avx2i8 = avx2 && !vnni && !vnni512 && os.Getenv("INDECIS_INT8") != "float"

func detectVNNI() bool {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return false
	}
	eax71, _, _, _ := cpuid(7, 1)
	return eax71&(1<<4) != 0 // AVX-VNNI
}

// CPU reports what the processor supports, whether or not INDECIS_NOASM
// turned the assembly kernels off.
func CPU() (avx2FMA, avxVNNI bool) {
	avx2FMA = cpuAVX2()
	return avx2FMA, avx2FMA && detectVNNI()
}

//go:noescape
func microKernelVNNI512(kq int, ap *uint8, lda int, bp *int8, tile *int32)

//go:noescape
func microKernelVNNI512Deq(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

//go:noescape
func microKernelVNNI512Deq2(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

// vnni512 reports whether the int8 AVX-512 VNNI micro-kernels (EVEX
// form, 512-bit registers) can be used. Server processors often have
// this form without the VEX one (Xeon from Cascade Lake, Zen 4).
// INDECIS_NOASM=1 disables them, and INDECIS_NOAVX512=1 disables them
// alone, to compare with the AVX-VNNI kernels on a processor that has
// both.
var vnni512 = avx2 && !forceAVX2I8 && os.Getenv("INDECIS_NOAVX512") != "1" && detectVNNI512()

func detectVNNI512() bool {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return false
	}
	if _, _, ecx1, _ := cpuid(1, 0); ecx1&(1<<27) == 0 { // OSXSAVE
		return false
	}
	// XMM, YMM, opmask and both halves of the ZMM state saved by the OS.
	if xcr0, _ := xgetbv(); xcr0&0xE6 != 0xE6 {
		return false
	}
	_, ebx7, ecx7, _ := cpuid(7, 0)
	const avx512f, avx512vnni = 1 << 16, 1 << 11
	return ebx7&avx512f != 0 && ecx7&avx512vnni != 0
}

// CPU512 reports whether the processor and the OS support AVX-512 VNNI,
// whether or not the environment turned the kernels off.
func CPU512() bool { return cpuAVX2() && detectVNNI512() }

// Int8Fast reports whether MatMul8 has a hardware kernel. Without it,
// the portable kernel is exact but much slower than MatMul.
func Int8Fast() bool { return vnni || vnni512 || avx2i8 }

// Int8Kernel names the int8 kernel in use, "" without one. The AVX2
// kernel is the slowest of the three: three instructions where VNNI has
// one.
func Int8Kernel() string {
	switch {
	case vnni512:
		return "avx-512 vnni"
	case vnni:
		return "avx-vnni"
	case avx2i8:
		return "avx2"
	}
	return ""
}

func microKernel8(kq int, ap []uint8, lda int, bp []int8, tile *[mr8 * nr8]int32) {
	if vnni || vnni512 {
		if kq == 0 {
			*tile = [mr8 * nr8]int32{}
			return
		}
		_ = ap[(mr8-1)*lda+kq*4-1]
		_ = bp[kq*nr8*4-1]
		if vnni512 {
			microKernelVNNI512(kq, &ap[0], lda, &bp[0], &tile[0])
		} else {
			microKernelVNNI(kq, &ap[0], lda, &bp[0], &tile[0])
		}
		return
	}
	if avx2i8 && kq > 0 {
		_ = ap[(mr8-1)*lda+kq*4-1]
		_ = bp[kq*nr8*4-1]
		microKernelAVX2I8(kq, &ap[0], lda, &bp[0], &tile[0])
		return
	}
	microKernel8Go(kq, ap, lda, bp, tile)
}

//go:noescape
func microKernelVNNIDeq(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

// microKernel8Deq computes a whole 6×16 tile of C, rows ldc apart:
// c[r][j] (+)= sa[r]·sb[j]·(Σ a·b − zc[j]), the rescaling done in the
// kernel's registers. It reports false, doing nothing, without the
// AVX-VNNI or AVX-512 VNNI kernel: the caller then goes through
// microKernel8.
func microKernel8Deq(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) bool {
	if !Int8Fast() || kq == 0 {
		return false
	}
	_ = ap[(mr8-1)*lda+kq*4-1]
	_ = bp[kq*nr8*4-1]
	_ = c[(mr8-1)*ldc+nr8-1]
	_ = sb[nr8-1]
	_ = zc[nr8-1]
	_ = sa[mr8-1]
	acc := 0
	if accumulate {
		acc = 1
	}
	if avx2i8 {
		microKernelAVX2I8Deq(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
		return true
	}
	if vnni512 {
		microKernelVNNI512Deq(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
	} else {
		microKernelVNNIDeq(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
	}
	return true
}

// microKernel8DeqCentered is microKernel8Deq for a zc that is exactly
// 128·Σb of each column of the panel, as PackB8 computes it: the AVX2
// kernel then skips summing the panel.
func microKernel8DeqCentered(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) bool {
	if !avx2i8 || kq == 0 {
		return microKernel8Deq(kq, ap, lda, bp, c, ldc, sb, zc, sa, accumulate)
	}
	_ = ap[(mr8-1)*lda+kq*4-1]
	_ = bp[kq*nr8*4-1]
	_ = c[(mr8-1)*ldc+nr8-1]
	_ = sb[nr8-1]
	_ = sa[mr8-1]
	acc := 0
	if accumulate {
		acc = 1
	}
	microKernelAVX2I8DeqC(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
	return true
}

//go:noescape
func microKernelVNNIDeq3(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

//go:noescape
func microKernelVNNI512Deq3(kq int, ap *uint8, lda int, bp *int8, c *float32, ldc int, sb, zc, sa *float32, accumulate int)

// edge8Panels is the number of adjacent panels of B microKernel8Deq3
// handles at once: 4 with AVX-512 VNNI, 2 with AVX-VNNI, 0 without a
// kernel.
func edge8Panels() int {
	switch {
	case vnni512:
		return 4
	case vnni:
		return 2
	}
	return 0
}

// microKernel8Deq3 is microKernel8Deq for the last rows of A: the first
// edge8Rows rows of ap over edge8Panels() adjacent panels of B, a whole
// tile of C rescaled in the kernel's registers. It does half the work of
// a 6-row tile. bp holds the panels, sb and zc their columns.
func microKernel8Deq3(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) {
	w := edge8Panels() * nr8
	_ = ap[(edge8Rows-1)*lda+kq*4-1]
	_ = bp[w*kq*4-1]
	_ = c[(edge8Rows-1)*ldc+w-1]
	_ = sb[w-1]
	_ = zc[w-1]
	_ = sa[edge8Rows-1]
	acc := 0
	if accumulate {
		acc = 1
	}
	if vnni512 {
		microKernelVNNI512Deq3(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
	} else {
		microKernelVNNIDeq3(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
	}
}

// int8Wide reports whether microKernel8Deq2 has a kernel.
func int8Wide() bool { return vnni512 }

// microKernel8Deq2 is microKernel8Deq on two adjacent panels of B: a
// whole 6×32 tile of C, bp holding both panels, sb and zc 32 columns. It
// reports false, doing nothing, without the AVX-512 VNNI kernel.
func microKernel8Deq2(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) bool {
	if !vnni512 || kq == 0 {
		return false
	}
	_ = ap[(mr8-1)*lda+kq*4-1]
	_ = bp[2*kq*nr8*4-1]
	_ = c[(mr8-1)*ldc+2*nr8-1]
	_ = sb[2*nr8-1]
	_ = zc[2*nr8-1]
	_ = sa[mr8-1]
	acc := 0
	if accumulate {
		acc = 1
	}
	microKernelVNNI512Deq2(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
	return true
}

//go:noescape
func quantRowAVX2(dst *int8, x, mean *float32, n int, flip int) (scale float32, sum int32)

//go:noescape
func quantColsAVX2(dst *int8, x, inv *float32, n int)

//go:noescape
func interleave4AVX2(dst, src *int8, n, stride int)

//go:noescape
func geluMulAVX2(o, a, b *float32, n int)

// geluMulFast computes GeluMul on the longest prefix of o that the AVX2
// kernel handles (a multiple of 16 values) and returns its length.
func geluMulFast(o, a, b []float32) int {
	n := len(o) &^ 15
	if !avx2 || n == 0 {
		return 0
	}
	_ = a[n-1]
	_ = b[n-1]
	geluMulAVX2(&o[0], &a[0], &b[0], n)
	return n
}

// quantFast reports whether the AVX2 quantization of the attention
// operands applies to heads of D values.
func quantFast(D int) bool { return avx2 && D%32 == 0 }

// quantRow quantizes c = x − mean to int8, scale = max|c|/127 (see
// quantRowAVX2); flip gives uint8 with the 128 offset. len(x) = D,
// quantFast(D).
func quantRow(dst []int8, x, mean []float32, flip bool) (float32, int32) {
	n := len(x)
	_ = dst[n-1]
	_ = mean[n-1]
	f := 0
	if flip {
		f = 1
	}
	return quantRowAVX2(&dst[0], &x[0], &mean[0], n, f)
}

// quantCols writes dst[i] = round(x[i]·inv[i]), quantFast(len(x)).
func quantCols(dst []int8, x, inv []float32) {
	n := len(x)
	_ = dst[n-1]
	_ = inv[n-1]
	quantColsAVX2(&dst[0], &x[0], &inv[0], n)
}

// interleave4 writes the 4 rows of n bytes of src column by column, 16
// columns at dst[c·stride:] for each chunk c.
func interleave4(dst, src []int8, n, stride int) {
	_ = src[4*n-1]
	_ = dst[(n/16-1)*stride+63]
	interleave4AVX2(&dst[0], &src[0], n, stride)
}

func zeroUpper()

// ymm reports whether the CPU and the OS support AVX, whatever
// INDECIS_NOASM says: Go's portable SIMD code runs either way.
var ymm = cpuAVX2()

// ZeroUpper clears the upper halves of the AVX registers (VZEROUPPER).
// Go's portable SIMD code leaves them dirty, and every scalar float
// instruction (SSE, as Go compiles math.Exp) then pays a transition
// penalty: call it before a scalar-heavy loop that follows vector code.
// It clears the registers of the current OS thread only: a goroutine
// moved to another thread in between finds them as that thread left them.
// In a long scalar loop, call it once per row rather than once before the
// loop: the registers were measured dirty again in the middle of the
// training's GELU loops, the goroutine having been descheduled in between.
func ZeroUpper() {
	if ymm {
		zeroUpper()
	}
}

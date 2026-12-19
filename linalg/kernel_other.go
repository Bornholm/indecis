//go:build !amd64 && !arm64

package linalg

// Assembly reports whether the assembly kernel is active.
func Assembly() bool { return false }

func nr() int { return nrGo() }

func microKernel(kb int, ap, bp, tile []float32, nr int) {
	microKernelGo(kb, ap, bp, tile, nr)
}

// microKernelC computes a full tile straight into C; no kernel does here.
func microKernelC(kb int, ap, bp, c []float32, ldc int, accumulate bool) bool { return false }

// microKernelCL computes a full tile from an A read in place; no kernel
// does here.
func microKernelCL(kb int, a []float32, lda int, bp, c []float32, ldc int, accumulate bool) bool {
	return false
}

func directA() bool { return false }

// Int8Fast reports whether MatMul8 has a hardware kernel.
func Int8Fast() bool { return false }

// Int8Kernel names the int8 kernel in use, "" without one.
func Int8Kernel() string { return "" }

func microKernel8(kq int, ap []uint8, lda int, bp []int8, tile *[mr8 * nr8]int32) {
	microKernel8Go(kq, ap, lda, bp, tile)
}

// CPU reports what the processor supports: the assembly kernels exist on
// amd64 and arm64 only.
func CPU() (avx2FMA, avxVNNI bool) { return false, false }

func microKernel8Deq(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) bool {
	return false
}

func quantFast(D int) bool { return false }

func geluMulFast(o, a, b []float32) int { return 0 }

func quantRow(dst []int8, x, mean []float32, flip bool) (float32, int32) {
	panic("linalg: no AVX2 quantization")
}

func quantCols(dst []int8, x, inv []float32) { panic("linalg: no AVX2 quantization") }

func interleave4(dst, src []int8, n, stride int) { panic("linalg: no AVX2 quantization") }

// ZeroUpper does nothing outside amd64 (see the amd64 version).
func ZeroUpper() {}

// CPU512 reports whether the processor supports AVX-512 VNNI: an x86
// feature.
func CPU512() bool { return false }

func int8Wide() bool { return false }

func microKernel8Deq2(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) bool {
	return false
}

func edge8Panels() int { return 0 }

func microKernel8Deq3(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) {
	panic("linalg: no edge int8 kernel")
}

// microKernel8DeqCentered is microKernel8Deq for a zc that is exactly
// 128·Σb of each column of the panel.
func microKernel8DeqCentered(kq int, ap []uint8, lda int, bp []int8, c []float32, ldc int, sb, zc, sa []float32, accumulate bool) bool {
	return microKernel8Deq(kq, ap, lda, bp, c, ldc, sb, zc, sa, accumulate)
}

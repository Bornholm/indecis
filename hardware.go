package indecis

import (
	"runtime"

	"github.com/bornholm/indecis/linalg"
)

// Hardware describes what speeds up computation on the current machine.
type Hardware struct {
	// Arch is the processor architecture (runtime.GOARCH).
	Arch string
	// SIMD reports whether the binary was built with Go's portable SIMD
	// (GOEXPERIMENT=simd).
	SIMD bool
	// SIMDEmulated reports whether that SIMD is emulated in pure Go because
	// the processor lacks the instructions: correct, but slow.
	SIMDEmulated bool
	// VectorBits is the SIMD vector width: 128 (SSE, Neon), 256 (AVX2) or
	// 512 (AVX-512); 0 without SIMD.
	VectorBits int
	// AVX2FMA reports whether the processor supports AVX2 and FMA, used by
	// the float32 assembly matrix kernel (amd64).
	AVX2FMA bool
	// AVXVNNI reports whether the processor supports AVX-VNNI, used by the
	// int8 matrix kernel (WithInt8).
	AVXVNNI bool
	// AVX512VNNI reports whether the processor supports AVX-512 VNNI, used
	// by the int8 matrix kernel in preference to AVX-VNNI. Server
	// processors often have this form only.
	AVX512VNNI bool
	// Int8 reports whether an int8 matrix kernel is active: supported by
	// the processor and not turned off by the environment. Without one,
	// WithInt8 has no effect.
	Int8 bool
	// Int8Kernel names that kernel: "avx-512 vnni", "avx-vnni", "avx2"
	// (a processor without VNNI: slower than the first two, faster than
	// float32) or "neon dotprod"; empty without one.
	Int8Kernel string
	// Assembly reports whether the assembly kernels are active: supported
	// by the processor and not turned off by INDECIS_NOASM=1.
	Assembly bool
}

// DetectHardware reports the acceleration available on this machine.
func DetectHardware() Hardware {
	h := Hardware{Arch: runtime.GOARCH, SIMD: linalg.Accelerated, Assembly: linalg.Assembly()}
	h.VectorBits, h.SIMDEmulated = linalg.SIMDInfo()
	h.AVX2FMA, h.AVXVNNI = linalg.CPU()
	h.AVX512VNNI = linalg.CPU512()
	h.Int8 = linalg.Int8Fast()
	h.Int8Kernel = linalg.Int8Kernel()
	return h
}

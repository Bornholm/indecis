package main

import (
	"testing"

	"github.com/bornholm/indecis"
)

func TestComputeInfo(t *testing.T) {
	for _, c := range []struct {
		hw           indecis.Hardware
		int8         bool
		simd, kernel string
	}{
		{indecis.Hardware{SIMD: true, VectorBits: 256, Int8: true, Int8Kernel: "avx2"}, true, "256-bit", "avx2"},
		{indecis.Hardware{SIMD: true, VectorBits: 256, Int8: true, Int8Kernel: "avx2"}, false, "256-bit", "off: float32"},
		{indecis.Hardware{SIMD: true, VectorBits: 256}, true, "256-bit", "none: float32"},
		{indecis.Hardware{SIMD: true, SIMDEmulated: true, VectorBits: 128}, true, "emulated", "none: float32"},
		{indecis.Hardware{}, false, "not compiled in", "off: float32"},
	} {
		simd, kernel := computeInfo(c.hw, c.int8)
		if simd != c.simd || kernel != c.kernel {
			t.Errorf("%+v int8=%v: %q, %q, want %q, %q", c.hw, c.int8, simd, kernel, c.simd, c.kernel)
		}
	}
}

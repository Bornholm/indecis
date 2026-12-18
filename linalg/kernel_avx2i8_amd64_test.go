package linalg

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// operandsAVX2I8 is operands8 plus the bytes that would saturate
// VPMADDUBSW without the sign transfer: A at 0 or 255 against B at -127
// or 127, in every combination of signs within a pair.
func operandsAVX2I8(r *rand.Rand, kind string, kq, lda int) ([]uint8, []int8) {
	ap, bp := operands8(r, kind, kq, lda)
	switch kind {
	case "zero":
		clear(ap)
		for i := range bp {
			bp[i] = int8(-127 + 254*(i%2))
		}
	case "ends":
		for i := range ap {
			ap[i] = uint8(255 * r.Intn(2))
		}
		for i := range bp {
			bp[i] = int8(-127 + 254*r.Intn(2))
		}
	}
	return ap, bp
}

var kindsAVX2I8 = []string{"random", "max", "mixed", "zero", "ends"}

// The AVX2 kernel gives exactly the integers of microKernel8Go, whatever
// kernel the processor would use.
func TestMicroKernelAVX2I8MatchesGo(t *testing.T) {
	if !cpuAVX2() {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewSource(11))
	for _, kind := range kindsAVX2I8 {
		for _, kq := range depths8[1:] {
			lda := kq*4 + 7
			ap, bp := operandsAVX2I8(r, kind, kq, lda)
			var got, want [mr8 * nr8]int32
			microKernelAVX2I8(kq, &ap[0], lda, &bp[0], &got[0])
			microKernel8Go(kq, ap, lda, bp, &want)
			if got != want {
				t.Fatalf("%s kq=%d: %v\nwant %v", kind, kq, got[:8], want[:8])
			}
		}
	}
}

// Both rescaling kernels give, bit for bit, (Σ qa·qb − zc)·sb·sa: the
// general one for any zc, the centered one for zc = 128·Σb.
func TestMicroKernelAVX2I8DeqMatchesGo(t *testing.T) {
	if !cpuAVX2() {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewSource(12))
	for _, kind := range kindsAVX2I8 {
		for _, kq := range depths8[1:] {
			for _, centered := range []bool{false, true} {
				for _, accumulate := range []bool{false, true} {
					name := fmt.Sprintf("%s/kq=%d/centered=%v/acc=%v", kind, kq, centered, accumulate)
					lda, ldc := kq*4+5, 23
					ap, bp := operandsAVX2I8(r, kind, kq, lda)
					sb, zc, sa := randSlice(r, nr8), randSlice(r, nr8), randSlice(r, mr8)
					for j := range zc {
						zc[j] *= 1e5
						if centered {
							var sum int32
							for q := 0; q < kq*4; q++ {
								sum += int32(bp[(q/4)*nr8*4+j*4+q%4])
							}
							zc[j] = 128 * float32(sum)
						}
					}
					c := randSlice(r, (mr8-1)*ldc+nr8)
					want := append([]float32(nil), c...)
					acc := 0
					if accumulate {
						acc = 1
					}
					if centered {
						microKernelAVX2I8DeqC(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
					} else {
						microKernelAVX2I8Deq(kq, &ap[0], lda, &bp[0], &c[0], ldc, &sb[0], &zc[0], &sa[0], acc)
					}
					var tile [mr8 * nr8]int32
					microKernel8Go(kq, ap, lda, bp, &tile)
					for i := 0; i < mr8; i++ {
						for j := 0; j < nr8; j++ {
							v := float32(float32(float32(float32(tile[i*nr8+j])-zc[j])*sb[j]) * sa[i])
							if accumulate {
								v = want[i*ldc+j] + v
							}
							want[i*ldc+j] = v
						}
					}
					for i := range c {
						if math.Float32bits(c[i]) != math.Float32bits(want[i]) {
							t.Fatalf("%s: [%d] %v, want %v", name, i, c[i], want[i])
						}
					}
				}
			}
		}
	}
}

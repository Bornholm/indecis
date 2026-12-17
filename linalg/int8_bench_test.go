package linalg

import (
	"fmt"
	"math/rand"
	"testing"
)

// The products of an encoder layer of width 384 (QKV, attention output,
// MLP in and out), for a short text, an MLP chunk and a long slice, on
// one core.
func BenchmarkMatMul8Shapes(b *testing.B) {
	r := rand.New(rand.NewSource(4))
	for _, s := range []struct{ m, k, n int }{
		{15, 384, 1152}, {15, 384, 384}, {15, 384, 2304}, {15, 1152, 384},
		{64, 384, 2304}, {64, 1152, 384},
		{256, 384, 1152}, {256, 384, 384},
	} {
		a := randSlice(r, s.m*s.k)
		c := make([]float32, s.m*s.n)
		p := PackB8(randSlice(r, s.k*s.n), s.k, s.n, true)
		b.Run(fmt.Sprintf("m=%d/k=%d/n=%d", s.m, s.k, s.n), func(b *testing.B) {
			for range b.N {
				MatMul8N(c, a, p, s.m, true, 1)
			}
		})
	}
}

package linalg

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func randSlice(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = r.Float32()*2 - 1
	}
	return s
}

// naive computes the reference in float64.
func naive(a, b []float32, m, k, n int, transA, transB bool) []float64 {
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float64
			for q := 0; q < k; q++ {
				av := a[i*k+q]
				if transA {
					av = a[q*m+i]
				}
				bv := b[q*n+j]
				if transB {
					bv = b[j*k+q]
				}
				s += float64(av) * float64(bv)
			}
			out[i*n+j] = s
		}
	}
	return out
}

func TestMatMul_AllLayoutsAndEdges(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	// Sizes chosen to hit the edges: m not a multiple of mr,
	// n not a multiple of nr, k crossing a kc block, and large enough
	// to trigger parallelism.
	shapes := [][3]int{
		{1, 1, 1}, {5, 3, 7}, {6, 16, 16}, {7, 17, 33},
		{13, 300, 29}, {73, 257, 259}, {150, 520, 300},
	}
	for _, sh := range shapes {
		m, k, n := sh[0], sh[1], sh[2]
		for _, tA := range []bool{false, true} {
			for _, tB := range []bool{false, true} {
				name := fmt.Sprintf("%dx%dx%d/tA=%v/tB=%v", m, k, n, tA, tB)
				t.Run(name, func(t *testing.T) {
					a, b := randSlice(r, m*k), randSlice(r, k*n)
					want := naive(a, b, m, k, n, tA, tB)

					c := randSlice(r, m*n) // garbage values: must be overwritten
					MatMul(c, a, b, m, k, n, tA, tB, false)
					check(t, c, want, nil, k)

					init := randSlice(r, m*n)
					acc := append([]float32(nil), init...)
					MatMul(acc, a, b, m, k, n, tA, tB, true)
					check(t, acc, want, init, k)
				})
			}
		}
	}
}

func check(t *testing.T, got []float32, want []float64, init []float32, k int) {
	t.Helper()
	// float32 rounding error: proportional to sqrt(k) for terms on the
	// order of 1.
	tol := 1e-5 * math.Sqrt(float64(k)) * 4
	for i := range want {
		w := want[i]
		if init != nil {
			w += float64(init[i])
		}
		if d := math.Abs(float64(got[i]) - w); d > tol {
			t.Fatalf("index %d: got %v want %v (|d| = %g > %g)", i, got[i], w, d, tol)
		}
	}
}

// The result does not depend on the number of workers, bit for bit: a
// task owns its region of C and sums the k blocks in order. The shapes are
// those of a training step: forward (many rows), weight gradient (k is
// the number of tokens, dozens of k blocks, transposed A), few rows with a
// wide and a narrow C, sizes that leave partial panels.
func TestMatMul_SameWithAnyWorkers(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	defer SetMaxWorkers(0)
	shapes := []struct {
		m, k, n int
		tA, tB  bool
	}{
		{700, 96, 608, false, true},
		{608, 1300, 96, true, false},
		{100, 70, 1040, false, true},
		{100, 600, 96, false, false},
		{331, 517, 203, true, true},
		{45, 300, 1000, false, false},
	}
	for _, sh := range shapes {
		a, b := randSlice(r, sh.m*sh.k), randSlice(r, sh.k*sh.n)
		init := randSlice(r, sh.m*sh.n)
		for _, acc := range []bool{false, true} {
			var want []float32
			for _, w := range []int{1, 2, 3, 5, 14} {
				SetMaxWorkers(w)
				c := append([]float32(nil), init...)
				// run directly: MatMul would also bound the workers by
				// GOMAXPROCS.
				g := &gemm{c: c, a: a, b: b, m: sh.m, k: sh.k, n: sh.n, transA: sh.tA, transB: sh.tB, accumulate: acc, nr: nr()}
				g.run(w)
				if want == nil {
					want = c
					ref := naive(a, b, sh.m, sh.k, sh.n, sh.tA, sh.tB)
					for i := range c {
						x := ref[i]
						if acc {
							x += float64(init[i])
						}
						if math.Abs(float64(c[i])-x) > 1e-3 {
							t.Fatalf("%+v acc=%v [%d]: %v, want %v", sh, acc, i, c[i], x)
						}
					}
					continue
				}
				for i := range c {
					if math.Float32bits(c[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%+v acc=%v, %d workers: [%d] %v, with one %v", sh, acc, w, i, c[i], want[i])
					}
				}
			}
		}
	}
}

func TestMatMul_ZeroK(t *testing.T) {
	c := []float32{1, 2, 3, 4}
	MatMul(c, nil, nil, 2, 0, 2, false, false, false)
	for _, v := range c {
		if v != 0 {
			t.Fatalf("got %v", c)
		}
	}
	c = []float32{1, 2, 3, 4}
	MatMul(c, nil, nil, 2, 0, 2, false, false, true)
	if c[3] != 4 {
		t.Fatalf("accumulate with k=0 must leave C: %v", c)
	}
}

// Shapes taken from bekko-a8m: batch of 16 × 96 tokens, dimension 384,
// MLP 2×1152.
func BenchmarkMatMul(b *testing.B) {
	cases := []struct {
		name           string
		m, k, n        int
		transA, transB bool
	}{
		{"fwd_Wi_x·Wᵀ", 1536, 384, 2304, false, true},
		{"bwd_dX_dY·W", 1536, 2304, 384, false, false},
		{"bwd_dW_dYᵀ·X", 2304, 1536, 384, true, false},
		{"attn_QKᵀ", 96, 64, 96, false, true},
	}
	r := rand.New(rand.NewSource(1))
	for _, cs := range cases {
		b.Run(cs.name, func(b *testing.B) {
			a, bb := randSlice(r, cs.m*cs.k), randSlice(r, cs.k*cs.n)
			c := make([]float32, cs.m*cs.n)
			b.ResetTimer()
			for range b.N {
				MatMul(c, a, bb, cs.m, cs.k, cs.n, cs.transA, cs.transB, false)
			}
			flops := 2 * float64(cs.m*cs.k*cs.n) * float64(b.N)
			b.ReportMetric(flops/b.Elapsed().Seconds()/1e9, "GFLOPS")
		})
	}
}

func TestMatMulPacked_MatchesMatMul(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, s := range [][3]int{{1, 1, 1}, {7, 384, 1152}, {15, 1152, 384}, {33, 300, 17}, {80, 520, 40}} {
		m, k, n := s[0], s[1], s[2]
		for _, transB := range []bool{false, true} {
			a := randSlice(r, m*k)
			b := randSlice(r, k*n)
			want := make([]float32, m*n)
			MatMul(want, a, b, m, k, n, false, transB, false)
			p := PackB(b, k, n, transB)
			orig := append([]float32(nil), b...)
			clear(b) // the pack no longer depends on b
			p.Unpack(b, transB)
			for i := range b {
				if b[i] != orig[i] {
					t.Fatalf("%v transB=%v: Unpack [%d] %v, want %v", s, transB, i, b[i], orig[i])
				}
			}
			got := make([]float32, m*n)
			MatMulPacked(got, a, p, m, false)
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("%v transB=%v: [%d] %v, want %v", s, transB, i, got[i], want[i])
				}
			}
			MatMulPacked(got, a, p, m, true)
			for i := range got {
				if got[i] != 2*want[i] && math.Abs(float64(got[i]-2*want[i])) > 1e-4 {
					t.Fatalf("%v accumulate: [%d] %v, want %v", s, i, got[i], 2*want[i])
				}
			}
		}
	}
}

package linalg

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// The hardware kernel and the portable kernel produce the same integers.
func TestMicroKernel8MatchesGo(t *testing.T) {
	if !Int8Fast() {
		t.Skip("no AVX-VNNI")
	}
	r := rand.New(rand.NewSource(1))
	for _, kq := range []int{1, 3, 96, 288} {
		lda := kq*4 + 12 // not just the width of the row: the kernel must respect it
		ap := make([]uint8, mr8*lda)
		bp := make([]int8, kq*nr8*4)
		for i := range ap {
			ap[i] = uint8(r.Intn(256))
		}
		for i := range bp {
			bp[i] = int8(r.Intn(255) - 127)
		}
		var got, want [mr8 * nr8]int32
		microKernel8(kq, ap, lda, bp, &got)
		microKernel8Go(kq, ap, lda, bp, &want)
		if got != want {
			t.Fatalf("kq=%d: %v\nwant %v", kq, got[:8], want[:8])
		}
	}
}

// The quantized product stays close to the float32 product: the error
// comes from int8 rounding, not from packing.
func TestMatMul8(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for _, s := range [][3]int{{1, 1, 1}, {7, 384, 1152}, {15, 1152, 384}, {33, 301, 17}} {
		m, k, n := s[0], s[1], s[2]
		for _, transB := range []bool{false, true} {
			a := randSlice(r, m*k)
			b := randSlice(r, k*n)
			want := make([]float32, m*n)
			MatMul(want, a, b, m, k, n, false, transB, false)
			p := PackB8(b, k, n, transB)
			got := make([]float32, m*n)
			MatMul8(got, a, p, m, false)
			var num, den float64
			for i := range got {
				d := float64(got[i] - want[i])
				num += d * d
				den += float64(want[i]) * float64(want[i])
			}
			if rel := math.Sqrt(num / den); rel > 0.02 {
				t.Fatalf("%v transB=%v: relative error %.3g", s, transB, rel)
			}
			before := append([]float32(nil), got...)
			MatMul8(got, a, p, m, true)
			for i := range got {
				if math.Abs(float64(got[i]-2*before[i])) > 1e-4*math.Abs(float64(before[i]))+1e-6 {
					t.Fatalf("%v accumulate: [%d] %v, want %v", s, i, got[i], 2*before[i])
				}
			}
		}
	}
}

func BenchmarkMatMul8(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	m, k, n := 28, 384, 2304
	a := randSlice(r, m*k)
	w := randSlice(r, k*n)
	c := make([]float32, m*n)
	p8 := PackB8(w, k, n, true)
	p32 := PackB(w, k, n, true)
	b.Run("int8", func(b *testing.B) {
		for range b.N {
			MatMul8(c, a, p8, m, false)
		}
	})
	b.Run("float32", func(b *testing.B) {
		for range b.N {
			MatMulPacked(c, a, p32, m, false)
		}
	})
}

func TestRoundHalfEven(t *testing.T) {
	for _, v := range []float32{0, 0.5, 1.5, 2.5, -0.5, -1.5, 126.7, -127, 3.49999, -3.5000002} {
		if got, want := roundHalfEven(v), float32(math.RoundToEven(float64(v))); got != want {
			t.Errorf("roundHalfEven(%v) = %v, want %v", v, got, want)
		}
	}
}

// With a few massive input channels, splitting them off keeps the int8
// product close to float32, where per-row quantization loses the rest.
func TestMatMul8Outliers(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	m, k, n := 64, 3072, 96
	a := make([]float32, m*k)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	for i := 0; i < m; i++ {
		a[i*k+1038] = 1000 * float32(r.NormFloat64())
		a[i*k+7] = 150
	}
	b := make([]float32, k*n)
	for i := range b {
		b[i] = float32(r.NormFloat64() * 0.02)
	}
	want := make([]float32, m*n)
	MatMul(want, a, b, m, k, n, false, false, false)
	p := PackB8(b, k, n, false)
	plain, split := make([]float32, m*n), make([]float32, m*n)
	MatMul8(plain, a, p, m, false)
	MatMul8Outliers(split, a, p, m, false, 6, 0)
	errOf := func(got []float32) float64 {
		var e, s float64
		for i := range want {
			d := float64(got[i] - want[i])
			e += d * d
			s += float64(want[i]) * float64(want[i])
		}
		return math.Sqrt(e / s)
	}
	ep, es := errOf(plain), errOf(split)
	t.Logf("relative error: MatMul8 %.2e, MatMul8Outliers %.2e", ep, es)
	if es > ep/5 || es > 1e-2 {
		t.Fatalf("MatMul8Outliers error %.2e, MatMul8 %.2e", es, ep)
	}
	// Without outliers, the same result as MatMul8.
	for i := 0; i < m; i++ {
		a[i*k+1038], a[i*k+7] = 0, 0
	}
	MatMul8(plain, a, p, m, false)
	MatMul8Outliers(split, a, p, m, false, 6, 0)
	for i := range plain {
		if plain[i] != split[i] {
			t.Fatalf("without outliers, [%d] %v vs %v", i, split[i], plain[i])
		}
	}
}

// A row of C does not depend on the rows computed with it: in a whole
// tile (rescaled by the kernel) or on an edge (Dequantize), its values
// are the same, bit for bit. Batched requests rely on it.
func TestMatMul8RowsIndependent(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const m, k, n = 13, 70, 40
	a, w := make([]float32, m*k), make([]float32, k*n)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	for i := range w {
		w[i] = float32(r.NormFloat64())
	}
	b := PackB8(w, k, n, false)
	all := make([]float32, m*n)
	MatMul8N(all, a, b, m, false, 1)
	one := make([]float32, n)
	for i := 0; i < m; i++ {
		MatMul8N(one, a[i*k:(i+1)*k], b, 1, false, 1)
		for j, v := range one {
			if v != all[i*n+j] {
				t.Fatalf("row %d, column %d: %v alone, %v among %d rows", i, j, v, all[i*n+j], m)
			}
		}
	}
}

// MatMul8N gives, bit for bit, the portable kernel's integers rescaled
// tile by tile with Dequantize: whatever tiles, edge kernels and workers
// the product goes through. The last three shapes are large enough for
// several workers: the slices of column panels then cut the groups of
// panels the wide and edge kernels take at once.
func TestMatMul8MatchesPortable(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	for _, s := range []struct{ m, k, n, limit int }{
		{1, 70, 40, 1}, {2, 64, 64, 1}, {3, 64, 128, 1}, {4, 70, 100, 1}, {5, 384, 96, 1},
		{6, 384, 384, 1}, {7, 1152, 384, 1}, {9, 384, 1152, 1}, {15, 384, 2304, 1},
		{17, 33, 17, 1}, {100, 64, 176, 1},
		{159, 384, 2304, 4}, {913, 384, 384, 4}, {458, 384, 776, 4},
	} {
		if s.limit > 1 && s.m*s.n*s.k/(4*macsPerWorker) < 2 {
			t.Fatalf("m=%d k=%d n=%d: too small for several workers", s.m, s.k, s.n)
		}
		for _, accumulate := range []bool{false, true} {
			name := fmt.Sprintf("m=%d/k=%d/n=%d/limit=%d/acc=%v", s.m, s.k, s.n, s.limit, accumulate)
			a := randSlice(r, s.m*s.k)
			b := PackB8(randSlice(r, s.k*s.n), s.k, s.n, true)
			got := randSlice(r, s.m*s.n)
			want := append([]float32(nil), got...)
			MatMul8N(got, a, b, s.m, accumulate, s.limit)

			lda := b.kq * 4
			rowPanels := (s.m + mr8 - 1) / mr8
			apack := make([]uint8, rowPanels*mr8*lda)
			sa := make([]float32, rowPanels*mr8)
			quantizeA(apack, sa, a, s.m, s.k, lda)
			var tile [mr8 * nr8]int32
			for i0 := 0; i0 < s.m; i0 += mr8 {
				for j0 := 0; j0 < s.n; j0 += nr8 {
					p := j0 / nr8
					cols := min(nr8, s.n-j0)
					microKernel8Go(b.kq, apack[i0*lda:(i0+mr8)*lda], lda, b.data[p*b.kq*nr8*4:(p+1)*b.kq*nr8*4], &tile)
					for i := i0; i < min(i0+mr8, s.m); i++ {
						Dequantize(want[i*s.n+j0:i*s.n+j0+cols], tile[(i-i0)*nr8:(i-i0)*nr8+cols], b.scale[j0:j0+cols], b.zc[j0:j0+cols], sa[i], accumulate)
					}
				}
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s: [%d] %v, want %v", name, i, got[i], want[i])
				}
			}
		}
	}
}

// Int8Kernel names a kernel exactly when one is active.
func TestInt8KernelNamed(t *testing.T) {
	if (Int8Kernel() != "") != Int8Fast() {
		t.Fatalf("Int8Kernel() = %q, Int8Fast() = %v", Int8Kernel(), Int8Fast())
	}
}

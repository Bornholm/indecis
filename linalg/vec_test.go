package linalg

import (
	"math"
	"math/rand"
	"testing"
)

func TestVectorOps(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, n := range []int{1, 7, 16, 37, 384, 1153} {
		x := make([]float32, n)
		b := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64() * 3)
			b[i] = float32(r.NormFloat64())
		}
		var want float32
		for _, v := range x {
			want = max(want, float32(math.Abs(float64(v))))
		}
		if got := AbsMax(x); got != want {
			t.Fatalf("n=%d AbsMax %v, want %v", n, got, want)
		}

		q := make([]uint8, n)
		inv := 127 / want
		QuantizeRow(q, x, inv)
		for i, v := range x {
			if w := uint8(int32(math.RoundToEven(float64(v*inv))) + 128); q[i] != w {
				t.Fatalf("n=%d QuantizeRow[%d] %d, want %d", n, i, q[i], w)
			}
		}

		o := make([]float32, n)
		GeluMul(o, x, b)
		for i := range o {
			g := 0.5 * float64(x[i]) * (1 + math.Erf(float64(x[i])/math.Sqrt2)) * float64(b[i])
			if math.Abs(float64(o[i])-g) > 1e-5*(1+math.Abs(g)) {
				t.Fatalf("n=%d GeluMul[%d] %v, want %v", n, i, o[i], g)
			}
		}

		da, db := make([]float32, n), make([]float32, n)
		up := make([]float32, n) // the upstream gradient, unrelated to b
		for i := range up {
			up[i] = float32(math.Cos(float64(3*i+1))) * 2
		}
		GeluMulBackward(da, db, up, x, b)
		for i := range da {
			xv, bv, dv := float64(x[i]), float64(b[i]), float64(up[i])
			cdf := 0.5 * (1 + math.Erf(xv/math.Sqrt2))
			wa := dv * bv * (cdf + xv*math.Exp(-0.5*xv*xv)/math.Sqrt(2*math.Pi))
			wb := dv * xv * cdf
			if math.Abs(float64(da[i])-wa) > 1e-5*(1+math.Abs(wa)) || math.Abs(float64(db[i])-wb) > 1e-5*(1+math.Abs(wb)) {
				t.Fatalf("n=%d GeluMulBackward[%d] %v %v, want %v %v", n, i, da[i], db[i], wa, wb)
			}
		}

		GeluTanh(o, x)
		for i := range o {
			xv := float64(x[i])
			g := 0.5 * xv * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(xv+0.044715*xv*xv*xv)))
			if math.Abs(float64(o[i])-g) > 2e-6*(1+math.Abs(g)) {
				t.Fatalf("n=%d GeluTanh[%d] %v, want %v", n, i, o[i], g)
			}
		}

		HardSwish(o, x)
		for i := range o {
			xv := float64(x[i])
			g := xv * min(max(xv+3, 0), 6) / 6
			if math.Abs(float64(o[i])-g) > 1e-6*(1+math.Abs(g)) {
				t.Fatalf("n=%d HardSwish[%d] %v, want %v", n, i, o[i], g)
			}
		}

		MulTo(o, x, b)
		for i := range o {
			if o[i] != x[i]*b[i] {
				t.Fatalf("n=%d MulTo[%d] %v, want %v", n, i, o[i], x[i]*b[i])
			}
		}

		fma := append([]float32(nil), b...)
		MulAddTo(fma, x, b)
		for i := range fma {
			if g := float64(b[i]) + float64(x[i])*float64(b[i]); math.Abs(float64(fma[i])-g) > 1e-6*(1+math.Abs(g)) {
				t.Fatalf("n=%d MulAddTo[%d] %v, want %v", n, i, fma[i], g)
			}
		}

		d := make([]float32, n)
		SubTo(d, x, b)
		mx := append([]float32(nil), b...)
		MaxAbsTo(mx, x)
		inv2 := make([]float32, n)
		for i := range inv2 {
			inv2[i] = 127 / want * float32(0.5+r.Float64()/2)
		}
		qc := make([]uint8, n)
		QuantizeCols(qc, x, inv2)
		for i := range d {
			if d[i] != x[i]-b[i] || mx[i] != max(b[i], float32(math.Abs(float64(x[i])))) {
				t.Fatalf("n=%d SubTo/MaxAbsTo[%d] %v %v", n, i, d[i], mx[i])
			}
			if w := uint8(int32(math.RoundToEven(float64(x[i]*inv2[i]))) + 128); qc[i] != w {
				t.Fatalf("n=%d QuantizeCols[%d] %d, want %d", n, i, qc[i], w)
			}
		}
		if n%2 == 0 {
			half := n / 2
			rot := append([]float32(nil), x...)
			Rope(rot, b[:half], b[half:])
			for i := 0; i < half; i++ {
				w1 := x[i]*b[i] - x[i+half]*b[half+i]
				w2 := x[i+half]*b[i] + x[i]*b[half+i]
				if rot[i] != w1 || rot[i+half] != w2 {
					t.Fatalf("n=%d Rope[%d] %v %v, want %v %v", n, i, rot[i], rot[i+half], w1, w2)
				}
			}
		}

		s := append([]float32(nil), x...)
		AddTo(s, b)
		for i := range s {
			if s[i] != x[i]+b[i] {
				t.Fatalf("n=%d AddTo[%d] %v, want %v", n, i, s[i], x[i]+b[i])
			}
		}

		e := append([]float32(nil), x...)
		e[0] = float32(math.Inf(-1))
		m := float32(2)
		sum := ExpShift(e, m)
		var ws float64
		for i, v := range x {
			w := math.Exp(float64(v - m))
			if i == 0 {
				w = 0
			}
			ws += w
			if math.Abs(float64(e[i])-w) > 1e-6*(1+w) {
				t.Fatalf("n=%d ExpShift[%d] %v, want %v", n, i, e[i], w)
			}
		}
		if math.Abs(float64(sum)-ws) > 1e-5*ws+1e-7 {
			t.Fatalf("n=%d sum %v, want %v", n, sum, ws)
		}

		gamma := b
		LayerNormRow(o, x, gamma, 1e-5)
		var mean, v2 float64
		for _, v := range x {
			mean += float64(v)
		}
		mean /= float64(n)
		for _, v := range x {
			v2 += (float64(v) - mean) * (float64(v) - mean)
		}
		rstd := 1 / math.Sqrt(v2/float64(n)+1e-5)
		for i := range o {
			w := (float64(x[i]) - mean) * rstd * float64(gamma[i])
			if math.Abs(float64(o[i])-w) > 1e-5*(1+math.Abs(w)) {
				t.Fatalf("n=%d LayerNormRow[%d] %v, want %v", n, i, o[i], w)
			}
		}

		acc := make([]int32, n)
		zc := make([]float32, n)
		for i := range acc {
			acc[i] = int32(r.Intn(200000) - 100000)
			zc[i] = float32(128 * (r.Intn(2000) - 1000))
		}
		Dequantize(o, acc, b, zc, 0.01, false)
		for i := range o {
			w := 0.01 * float64(b[i]) * (float64(acc[i]) - float64(zc[i]))
			if math.Abs(float64(o[i])-w) > 1e-5*(1+math.Abs(w)) {
				t.Fatalf("n=%d Dequantize[%d] %v, want %v", n, i, o[i], w)
			}
		}
	}
}

// ZeroUpper must link and run on every build, between vector code and
// scalar float code, without changing either one's results.
func TestZeroUpper(t *testing.T) {
	x := []float32{-4, -1, 0, 0.5, 2, 5, 7, 9, 11}
	o := make([]float32, len(x))
	HardSwish(o, x)
	ZeroUpper()
	for i, v := range x {
		if want := hardSwishScalar(v); o[i] != want {
			t.Fatalf("HardSwish[%d] %v, want %v", i, o[i], want)
		}
		if got, want := float64(exp32(v)), math.Exp(float64(v)); math.Abs(got-want) > 1e-6*want {
			t.Fatalf("exp32(%v) %v, want %v", v, got, want)
		}
	}
}

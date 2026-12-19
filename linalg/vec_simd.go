//go:build goexperiment.simd

package linalg

import (
	"math"
	"simd"
)

// Vector operations for inference, in portable SIMD (scalar fallback in
// vec_scalar.go, same contract). None is inlined: a SIMD function inlined
// into a closure crashes the Go 1.27 compiler.

// AbsMax returns max |x[i]|.
//
//go:noinline
func AbsMax(x []float32) float32 {
	var acc simd.Float32s
	V := acc.Len()
	i := 0
	for ; i+V <= len(x); i += V {
		acc = acc.Max(simd.LoadFloat32s(x[i:]).Abs())
	}
	var lanes [16]float32
	acc.Store(lanes[:])
	// No ZeroUpper here, unlike MaxOf: tried and measured without effect
	// (infbench, int8, 256 tokens: 21.85 ms with it, 21.77 ms without).
	var m float32
	for _, v := range lanes[:V] {
		m = max(m, v)
	}
	for ; i < len(x); i++ {
		m = max(m, abs32(x[i]))
	}
	return m
}

// QuantizeRow writes dst[i] = round(x[i]*inv) + 128 (|x[i]*inv| <= 127).
//
//go:noinline
func QuantizeRow(dst []uint8, x []float32, inv float32) {
	vinv := simd.BroadcastFloat32s(inv)
	magic := simd.BroadcastFloat32s(12582912) // 1.5*2^23: round to even
	off := simd.BroadcastInt32s(128)
	V := vinv.Len()
	var tmp [16]int32
	i := 0
	for ; i+V <= len(x); i += V {
		q := simd.LoadFloat32s(x[i:]).Mul(vinv).Add(magic).Sub(magic).ConvertToInt32().Add(off)
		q.Store(tmp[:])
		d := dst[i : i+V]
		for j := range d {
			d[j] = uint8(tmp[j])
		}
	}
	for ; i < len(x); i++ {
		dst[i] = uint8(int32(roundHalfEven(x[i]*inv)) + 128)
	}
}

// QuantizeRowU8 writes dst[i] = round(x[i]*inv), for 0 <= x[i]*inv <= 255:
// non-negative values without offset (see Attend8). It returns the sum of
// dst.
//
//go:noinline
func QuantizeRowU8(dst []uint8, x []float32, inv float32) int32 {
	vinv := simd.BroadcastFloat32s(inv)
	magic := simd.BroadcastFloat32s(12582912)
	V := vinv.Len()
	var tmp [16]int32
	var acc simd.Int32s
	i := 0
	for ; i+V <= len(x); i += V {
		q := simd.LoadFloat32s(x[i:]).Mul(vinv).Add(magic).Sub(magic).ConvertToInt32()
		acc = acc.Add(q)
		q.Store(tmp[:])
		d := dst[i : i+V]
		for j := range d {
			d[j] = uint8(tmp[j])
		}
	}
	acc.Store(tmp[:])
	ZeroUpper() // scalar float code follows (see ZeroUpper)
	var sum int32
	for _, v := range tmp[:V] {
		sum += v
	}
	for ; i < len(x); i++ {
		q := int32(roundHalfEven(x[i] * inv))
		dst[i] = uint8(q)
		sum += q
	}
	return sum
}

// Dequantize writes, for a row of C, dst[j] (+)= (acc[j] - zc[j])*sb[j]*sa,
// where zc = 128*Sum qb of a column (see MatMul8). The operations are
// those of the int8 kernel's own rescaling (microKernel8Deq), in the same
// order: a row gets the same values in a whole tile or on an edge.
//
//go:noinline
func Dequantize(dst []float32, acc []int32, sb, zc []float32, sa float32, accumulate bool) {
	vs := simd.BroadcastFloat32s(sa)
	V := vs.Len()
	j := 0
	for ; j+V <= len(dst); j += V {
		a := simd.LoadInt32s(acc[j:]).ConvertToFloat32().Sub(simd.LoadFloat32s(zc[j:]))
		v := a.Mul(simd.LoadFloat32s(sb[j:])).Mul(vs)
		if accumulate {
			v = v.Add(simd.LoadFloat32s(dst[j:]))
		}
		v.Store(dst[j:])
	}
	for ; j < len(dst); j++ {
		// Explicit conversion: no product fused with the addition into C,
		// as in the vectors above and in the kernels.
		v := float32((float32(acc[j]) - zc[j]) * sb[j] * sa)
		if accumulate {
			dst[j] += v
		} else {
			dst[j] = v
		}
	}
}

// GeluMul writes o[i] = gelu(a[i])*b[i], using the exact GELU (erf) as a
// float32 rational approximation (error < 2e-7).
//
//go:noinline
func GeluMul(o, a, b []float32) {
	half := simd.BroadcastFloat32s(0.5)
	one := simd.BroadcastFloat32s(1)
	rs2 := simd.BroadcastFloat32s(0.7071067811865476)
	lo, hi := simd.BroadcastFloat32s(-4), simd.BroadcastFloat32s(4)
	a13, a11 := simd.BroadcastFloat32s(-2.72614225801306e-10), simd.BroadcastFloat32s(2.77068142495902e-08)
	a9, a7 := simd.BroadcastFloat32s(-2.10102402082508e-06), simd.BroadcastFloat32s(-5.69250639462346e-05)
	a5, a3 := simd.BroadcastFloat32s(-7.34990630326855e-04), simd.BroadcastFloat32s(-2.95459980854025e-03)
	a1 := simd.BroadcastFloat32s(-1.60960333262415e-02)
	b8, b6 := simd.BroadcastFloat32s(-1.45660718464996e-05), simd.BroadcastFloat32s(-2.13374055278905e-04)
	b4, b2 := simd.BroadcastFloat32s(-1.68282697438203e-03), simd.BroadcastFloat32s(-7.37332916720468e-03)
	b0 := simd.BroadcastFloat32s(-1.42647390514189e-02)
	V := one.Len()
	i := geluMulFast(o, a, b)
	for ; i+V <= len(o); i += V {
		x := simd.LoadFloat32s(a[i:])
		t := x.Mul(rs2).Max(lo).Min(hi)
		t2 := t.Mul(t)
		p := t2.MulAdd(a13, a11)
		p = t2.MulAdd(p, a9)
		p = t2.MulAdd(p, a7)
		p = t2.MulAdd(p, a5)
		p = t2.MulAdd(p, a3)
		p = t2.MulAdd(p, a1)
		p = p.Mul(t)
		q := t2.MulAdd(b8, b6)
		q = t2.MulAdd(q, b4)
		q = t2.MulAdd(q, b2)
		q = t2.MulAdd(q, b0)
		g := half.Mul(x).Mul(one.Add(p.Div(q)))
		g.Mul(simd.LoadFloat32s(b[i:])).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] = geluScalar(a[i]) * b[i]
	}
}

// GeluMulBackward is the backward pass of GeluMul: for a gradient d of
// o = gelu(a)·b, it writes da[i] = d[i]·b[i]·gelu'(a[i]) and
// db[i] = d[i]·gelu(a[i]). The derivative Φ(a) + a·φ(a) uses the same
// float32 erf as GeluMul and Cephes' expf.
//
//go:noinline
func GeluMulBackward(da, db, d, a, b []float32) {
	half := simd.BroadcastFloat32s(0.5)
	one := simd.BroadcastFloat32s(1)
	rs2 := simd.BroadcastFloat32s(0.7071067811865476)
	lo, hi := simd.BroadcastFloat32s(-4), simd.BroadcastFloat32s(4)
	a13, a11 := simd.BroadcastFloat32s(-2.72614225801306e-10), simd.BroadcastFloat32s(2.77068142495902e-08)
	a9, a7 := simd.BroadcastFloat32s(-2.10102402082508e-06), simd.BroadcastFloat32s(-5.69250639462346e-05)
	a5, a3 := simd.BroadcastFloat32s(-7.34990630326855e-04), simd.BroadcastFloat32s(-2.95459980854025e-03)
	a1 := simd.BroadcastFloat32s(-1.60960333262415e-02)
	b8, b6 := simd.BroadcastFloat32s(-1.45660718464996e-05), simd.BroadcastFloat32s(-2.13374055278905e-04)
	b4, b2 := simd.BroadcastFloat32s(-1.68282697438203e-03), simd.BroadcastFloat32s(-7.37332916720468e-03)
	b0 := simd.BroadcastFloat32s(-1.42647390514189e-02)
	floor := simd.BroadcastFloat32s(-87.3)
	log2e := simd.BroadcastFloat32s(1.44269504088896341)
	magic := simd.BroadcastFloat32s(12582912)
	ln2hi, ln2lo := simd.BroadcastFloat32s(0.693359375), simd.BroadcastFloat32s(-2.12194440e-4)
	c5, c4 := simd.BroadcastFloat32s(1.9875691500e-4), simd.BroadcastFloat32s(1.3981999507e-3)
	c3, c2 := simd.BroadcastFloat32s(8.3334519073e-3), simd.BroadcastFloat32s(4.1665795894e-2)
	c1, c0 := simd.BroadcastFloat32s(1.6666665459e-1), simd.BroadcastFloat32s(5.0000001201e-1)
	nhalf := simd.BroadcastFloat32s(-0.5)
	rs2pi := simd.BroadcastFloat32s(0.3989422804014327)
	bias := simd.BroadcastInt32s(127)
	V := one.Len()
	i := 0
	for ; i+V <= len(d); i += V {
		x := simd.LoadFloat32s(a[i:])
		t := x.Mul(rs2).Max(lo).Min(hi)
		t2 := t.Mul(t)
		p := t2.MulAdd(a13, a11)
		p = t2.MulAdd(p, a9)
		p = t2.MulAdd(p, a7)
		p = t2.MulAdd(p, a5)
		p = t2.MulAdd(p, a3)
		p = t2.MulAdd(p, a1)
		p = p.Mul(t)
		q := t2.MulAdd(b8, b6)
		q = t2.MulAdd(q, b4)
		q = t2.MulAdd(q, b2)
		q = t2.MulAdd(q, b0)
		cdf := half.Mul(one.Add(p.Div(q)))
		// exp(-x²/2), as in ExpShift
		v := x.Mul(x).Mul(nhalf).Max(floor)
		n := v.MulAdd(log2e, magic).Sub(magic)
		r := n.MulAdd(ln2hi.Neg(), v)
		r = n.MulAdd(ln2lo.Neg(), r)
		e := r.MulAdd(c5, c4)
		e = r.MulAdd(e, c3)
		e = r.MulAdd(e, c2)
		e = r.MulAdd(e, c1)
		e = r.MulAdd(e, c0)
		e = e.Mul(r).MulAdd(r, r).Add(one)
		e = e.Mul(n.ConvertToInt32().Add(bias).ShiftAllLeft(23).ToBits().BitsToFloat32())
		grad := x.Mul(e.Mul(rs2pi)).Add(cdf)
		dv := simd.LoadFloat32s(d[i:])
		dv.Mul(simd.LoadFloat32s(b[i:])).Mul(grad).Store(da[i:])
		dv.Mul(x.Mul(cdf)).Store(db[i:])
	}
	ZeroUpper() // scalar float code follows (see ZeroUpper)
	for ; i < len(d); i++ {
		da[i], db[i] = geluBackwardScalar(d[i], a[i], b[i])
	}
}

// GeluTanh writes o[i] = gelu(a[i]) with the tanh approximation, computed
// as a[i] * sigmoid(2u), u = sqrt(2/pi) * (a[i] + 0.044715 a[i]^3).
//
//go:noinline
func GeluTanh(o, a []float32) {
	one := simd.BroadcastFloat32s(1)
	k := simd.BroadcastFloat32s(-2 * 0.7978845608028654)
	c := simd.BroadcastFloat32s(0.044715)
	floor, ceil := simd.BroadcastFloat32s(-87.3), simd.BroadcastFloat32s(88.7)
	log2e := simd.BroadcastFloat32s(1.44269504088896341)
	magic := simd.BroadcastFloat32s(12582912)
	ln2hi, ln2lo := simd.BroadcastFloat32s(0.693359375), simd.BroadcastFloat32s(-2.12194440e-4)
	c5, c4 := simd.BroadcastFloat32s(1.9875691500e-4), simd.BroadcastFloat32s(1.3981999507e-3)
	c3, c2 := simd.BroadcastFloat32s(8.3334519073e-3), simd.BroadcastFloat32s(4.1665795894e-2)
	c1, c0 := simd.BroadcastFloat32s(1.6666665459e-1), simd.BroadcastFloat32s(5.0000001201e-1)
	bias := simd.BroadcastInt32s(127)
	V := one.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		x := simd.LoadFloat32s(a[i:])
		// v = -2u, clamped where exp stays finite: beyond, gelu is x or 0.
		v := x.Mul(x).MulAdd(c, one).Mul(x).Mul(k).Max(floor).Min(ceil)
		n := v.MulAdd(log2e, magic).Sub(magic)
		r := n.MulAdd(ln2hi.Neg(), v)
		r = n.MulAdd(ln2lo.Neg(), r)
		p := r.MulAdd(c5, c4)
		p = r.MulAdd(p, c3)
		p = r.MulAdd(p, c2)
		p = r.MulAdd(p, c1)
		p = r.MulAdd(p, c0)
		y := p.Mul(r).MulAdd(r, r).Add(one)
		pow := n.ConvertToInt32().Add(bias).ShiftAllLeft(23).ToBits().BitsToFloat32()
		x.Div(one.Add(y.Mul(pow))).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] = geluTanhScalar(a[i])
	}
}

// AddTo adds b to o, element by element.
//
//go:noinline
func AddTo(o, b []float32) {
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		simd.LoadFloat32s(o[i:]).Add(simd.LoadFloat32s(b[i:])).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] += b[i]
	}
}

// ExpShift writes x[i] = exp(x[i] - m) (0 below -87.3, for the -Inf of
// masked positions) and returns their sum.
//
//go:noinline
func ExpShift(x []float32, m float32) float32 {
	vm := simd.BroadcastFloat32s(m)
	floor, ceil := simd.BroadcastFloat32s(-87.3), simd.BroadcastFloat32s(88.7)
	log2e := simd.BroadcastFloat32s(1.44269504088896341)
	magic := simd.BroadcastFloat32s(12582912)
	ln2hi, ln2lo := simd.BroadcastFloat32s(0.693359375), simd.BroadcastFloat32s(-2.12194440e-4)
	c5, c4 := simd.BroadcastFloat32s(1.9875691500e-4), simd.BroadcastFloat32s(1.3981999507e-3)
	c3, c2 := simd.BroadcastFloat32s(8.3334519073e-3), simd.BroadcastFloat32s(4.1665795894e-2)
	c1, c0 := simd.BroadcastFloat32s(1.6666665459e-1), simd.BroadcastFloat32s(5.0000001201e-1)
	one := simd.BroadcastFloat32s(1)
	bias := simd.BroadcastInt32s(127)
	var zero, acc simd.Float32s
	V := one.Len()
	i := 0
	for ; i+V <= len(x); i += V {
		v := simd.LoadFloat32s(x[i:]).Sub(vm)
		under := v.Less(floor)
		v = v.Max(floor).Min(ceil)
		n := v.MulAdd(log2e, magic).Sub(magic)
		r := n.MulAdd(ln2hi.Neg(), v)
		r = n.MulAdd(ln2lo.Neg(), r)
		p := r.MulAdd(c5, c4)
		p = r.MulAdd(p, c3)
		p = r.MulAdd(p, c2)
		p = r.MulAdd(p, c1)
		p = r.MulAdd(p, c0)
		y := p.Mul(r).MulAdd(r, r).Add(one)
		pow := n.ConvertToInt32().Add(bias).ShiftAllLeft(23).ToBits().BitsToFloat32()
		e := zero.IfElse(under, y.Mul(pow)) // 0 where x - m < -87.3
		e.Store(x[i:])
		acc = acc.Add(e)
	}
	var lanes [16]float32
	acc.Store(lanes[:])
	ZeroUpper() // scalar float code follows (see ZeroUpper)
	var sum float32
	for _, v := range lanes[:V] {
		sum += v
	}
	for ; i < len(x); i++ {
		e := exp32(x[i] - m)
		x[i] = e
		sum += e
	}
	return sum
}

// Scale multiplies x by s.
//
//go:noinline
func Scale(x []float32, s float32) {
	vs := simd.BroadcastFloat32s(s)
	V := vs.Len()
	i := 0
	for ; i+V <= len(x); i += V {
		simd.LoadFloat32s(x[i:]).Mul(vs).Store(x[i:])
	}
	for ; i < len(x); i++ {
		x[i] *= s
	}
}

// LayerNormRow writes o = (x - mean)/std * gamma, the moments being
// computed in float64 in blocks of V lanes. It does not call ZeroUpper:
// tried and measured without effect (750 ns a row of 384 with and
// without).
//
//go:noinline
func LayerNormRow(o, x, gamma []float32, eps float64) {
	var acc simd.Float32s
	V := acc.Len()
	i := 0
	var sum float64
	for ; i+V <= len(x); i += V {
		acc = acc.Add(simd.LoadFloat32s(x[i:]))
	}
	var lanes [16]float32
	acc.Store(lanes[:])
	for _, v := range lanes[:V] {
		sum += float64(v)
	}
	for ; i < len(x); i++ {
		sum += float64(x[i])
	}
	mean := float32(sum / float64(len(x)))
	vm := simd.BroadcastFloat32s(mean)
	var sq simd.Float32s
	i = 0
	for ; i+V <= len(x); i += V {
		d := simd.LoadFloat32s(x[i:]).Sub(vm)
		sq = d.MulAdd(d, sq)
	}
	sq.Store(lanes[:])
	var variance float64
	for _, v := range lanes[:V] {
		variance += float64(v)
	}
	for ; i < len(x); i++ {
		d := float64(x[i] - mean)
		variance += d * d
	}
	rstd := float32(1 / math.Sqrt(variance/float64(len(x))+eps))
	vr := simd.BroadcastFloat32s(rstd)
	i = 0
	for ; i+V <= len(x); i += V {
		simd.LoadFloat32s(x[i:]).Sub(vm).Mul(vr).Mul(simd.LoadFloat32s(gamma[i:])).Store(o[i:])
	}
	for ; i < len(x); i++ {
		o[i] = (x[i] - mean) * rstd * gamma[i]
	}
}

// MaxOf returns max x[i] (-Inf for an empty slice).
//
//go:noinline
func MaxOf(x []float32) float32 {
	m := float32(math.Inf(-1))
	acc := simd.BroadcastFloat32s(m)
	V := acc.Len()
	i := 0
	for ; i+V <= len(x); i += V {
		acc = acc.Max(simd.LoadFloat32s(x[i:]))
	}
	var lanes [16]float32
	acc.Store(lanes[:])
	ZeroUpper() // scalar float code follows (see ZeroUpper)
	for _, v := range lanes[:V] {
		m = max(m, v)
	}
	for ; i < len(x); i++ {
		m = max(m, x[i])
	}
	return m
}

// SubTo writes o[i] = x[i] - y[i].
//
//go:noinline
func SubTo(o, x, y []float32) {
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		simd.LoadFloat32s(x[i:]).Sub(simd.LoadFloat32s(y[i:])).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] = x[i] - y[i]
	}
}

// MaxAbsTo writes o[i] = max(o[i], |x[i]|).
//
//go:noinline
func MaxAbsTo(o, x []float32) {
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		simd.LoadFloat32s(o[i:]).Max(simd.LoadFloat32s(x[i:]).Abs()).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] = max(o[i], abs32(x[i]))
	}
}

// QuantizeCols writes dst[i] = round(x[i]*inv[i]) + 128 (|x[i]*inv[i]| <=
// 127): QuantizeRow with a scale per value.
//
//go:noinline
func QuantizeCols(dst []uint8, x, inv []float32) {
	magic := simd.BroadcastFloat32s(12582912) // 1.5*2^23: round to even
	off := simd.BroadcastInt32s(128)
	V := magic.Len()
	var tmp [16]int32
	i := 0
	for ; i+V <= len(x); i += V {
		q := simd.LoadFloat32s(x[i:]).Mul(simd.LoadFloat32s(inv[i:])).Add(magic).Sub(magic).ConvertToInt32().Add(off)
		q.Store(tmp[:])
		d := dst[i : i+V]
		for j := range d {
			d[j] = uint8(tmp[j])
		}
	}
	for ; i < len(x); i++ {
		dst[i] = uint8(int32(roundHalfEven(x[i]*inv[i])) + 128)
	}
}

// Rope rotates x (a head, 2·len(cos) values) in place, rotate_half style:
// x' = x·cos + [-x₂, x₁]·sin.
//
//go:noinline
func Rope(x, cos, sin []float32) {
	half := len(cos)
	x1, x2 := x[:half], x[half:2*half]
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= half; i += V {
		a, b := simd.LoadFloat32s(x1[i:]), simd.LoadFloat32s(x2[i:])
		c, s := simd.LoadFloat32s(cos[i:]), simd.LoadFloat32s(sin[i:])
		a.Mul(c).Sub(b.Mul(s)).Store(x1[i:])
		b.Mul(c).Add(a.Mul(s)).Store(x2[i:])
	}
	for ; i < half; i++ {
		a, b := x1[i], x2[i]
		x1[i] = a*cos[i] - b*sin[i]
		x2[i] = b*cos[i] + a*sin[i]
	}
}

// MulAddTo adds a·b to o, element by element.
//
//go:noinline
func MulAddTo(o, a, b []float32) {
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		simd.LoadFloat32s(a[i:]).MulAdd(simd.LoadFloat32s(b[i:]), simd.LoadFloat32s(o[i:])).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] += a[i] * b[i]
	}
}

// HardSwish writes o[i] = x·clamp(x+3, 0, 6)/6 of a[i].
//
//go:noinline
func HardSwish(o, a []float32) {
	three, six := simd.BroadcastFloat32s(3), simd.BroadcastFloat32s(6)
	sixth := simd.BroadcastFloat32s(1.0 / 6)
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		x := simd.LoadFloat32s(a[i:])
		x.Mul(x.Add(three).Max(zero).Min(six)).Mul(sixth).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] = hardSwishScalar(a[i])
	}
}

// MulTo writes o = a·b, element by element.
//
//go:noinline
func MulTo(o, a, b []float32) {
	var zero simd.Float32s
	V := zero.Len()
	i := 0
	for ; i+V <= len(o); i += V {
		simd.LoadFloat32s(a[i:]).Mul(simd.LoadFloat32s(b[i:])).Store(o[i:])
	}
	for ; i < len(o); i++ {
		o[i] = a[i] * b[i]
	}
}

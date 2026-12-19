package modernbert

import (
	"math"

	"github.com/bornholm/indecis/linalg"
)

// Granularity of the parallel loops, in rows.
const rowGrain = 32

// lnCache holds what a LayerNorm's backward pass reads back.
type lnCache struct {
	xhat []float32 // (x - μ) / σ, [N, H]
	rstd []float32 // 1 / σ, [N]
}

// layerNorm computes out = (x - μ)/σ · γ, without bias, row by row.
func layerNorm(out, x, gamma []float32, n, h int, eps float64, c *lnCache) {
	c.xhat = grow(c.xhat, n*h)
	c.rstd = grow(c.rstd, n)
	linalg.Parallel(n, rowGrain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := x[r*h : (r+1)*h]
			var mean float64
			for _, v := range row {
				mean += float64(v)
			}
			mean /= float64(h)
			var variance float64
			for _, v := range row {
				d := float64(v) - mean
				variance += d * d
			}
			variance /= float64(h)
			rstd := 1 / math.Sqrt(variance+eps)
			c.rstd[r] = float32(rstd)
			xh := c.xhat[r*h : (r+1)*h]
			o := out[r*h : (r+1)*h]
			for i, v := range row {
				xh[i] = float32((float64(v) - mean) * rstd)
				o[i] = xh[i] * gamma[i]
			}
		}
	})
}

// layerNormBackward adds dx to dxOut (accumulation: dxOut also receives
// the gradient of the residual connection) and dγ to dgamma.
func layerNormBackward(dxOut, dy, gamma, dgamma []float32, n, h int, c *lnCache) {
	// dγ is reduced over rows: a partial sum per chunk, then a sequential
	// reduction, to stay deterministic.
	parts := linalg.Partials(n, rowGrain, h, func(lo, hi int, acc []float64) {
		for r := lo; r < hi; r++ {
			dyr := dy[r*h : (r+1)*h]
			xh := c.xhat[r*h : (r+1)*h]
			for i := range dyr {
				acc[i] += float64(dyr[i]) * float64(xh[i])
			}
		}
	})
	if dgamma != nil {
		for i := range dgamma {
			dgamma[i] += float32(parts[i])
		}
	}
	linalg.Parallel(n, rowGrain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			dyr := dy[r*h : (r+1)*h]
			xh := c.xhat[r*h : (r+1)*h]
			var sumD, sumDX float64
			for i := range dyr {
				d := float64(dyr[i]) * float64(gamma[i])
				sumD += d
				sumDX += d * float64(xh[i])
			}
			mD, mDX := sumD/float64(h), sumDX/float64(h)
			rstd := float64(c.rstd[r])
			dx := dxOut[r*h : (r+1)*h]
			for i := range dyr {
				d := float64(dyr[i]) * float64(gamma[i])
				dx[i] += float32(rstd * (d - mD - float64(xh[i])*mDX))
			}
		}
	})
}

const invSqrt2 = 0.7071067811865476

// gluForward computes g = gelu(a) ⊙ b, where z = [a | b] per row. The
// GELU is the exact one (erf) in float32, the same as in inference.
func gluForward(g, z []float32, n, inter int) {
	linalg.Parallel(n, rowGrain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			linalg.GeluMul(g[r*inter:(r+1)*inter], z[r*2*inter:r*2*inter+inter], z[r*2*inter+inter:(r+1)*2*inter])
		}
	})
}

// gluBackward computes dz = [dg ⊙ b ⊙ gelu'(a) | dg ⊙ gelu(a)].
func gluBackward(dz, dg, z []float32, n, inter int) {
	linalg.Parallel(n, rowGrain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			a := z[r*2*inter : r*2*inter+inter]
			b := z[r*2*inter+inter : (r+1)*2*inter]
			linalg.GeluMulBackward(dz[r*2*inter:r*2*inter+inter], dz[r*2*inter+inter:(r+1)*2*inter], dg[r*inter:(r+1)*inter], a, b)
		}
	})
}

// applyRope rotates x (D values of a head at position pos), rotate_half
// style: x' = x·cos + [-x₂, x₁]·sin.
func applyRope(x []float32, cos, sin []float32) {
	half := len(x) / 2
	for i := 0; i < half; i++ {
		x1, x2 := x[i], x[i+half]
		x[i] = x1*cos[i] - x2*sin[i]
		x[i+half] = x2*cos[i] + x1*sin[i]
	}
}

// applyRopeBackward applies the transposed rotation: it is a rotation of
// opposite angle, so the gradient goes back through the exact inverse of
// the forward pass.
func applyRopeBackward(d []float32, cos, sin []float32) {
	half := len(d) / 2
	for i := 0; i < half; i++ {
		d1, d2 := d[i], d[i+half]
		d[i] = d1*cos[i] + d2*sin[i]
		d[i+half] = d2*cos[i] - d1*sin[i]
	}
}

// softmaxRows normalizes each row of s (n rows of m values) in place.
// Masking is applied beforehand: -Inf.
func softmaxRows(s []float32, n, m int) {
	for r := 0; r < n; r++ {
		row := s[r*m : (r+1)*m]
		mx := linalg.MaxOf(row)
		if math.IsInf(float64(mx), -1) {
			clear(row) // fully masked row
			continue
		}
		linalg.Scale(row, 1/linalg.ExpShift(row, mx))
	}
}

func grow[T any](s []T, n int) []T {
	if cap(s) >= n {
		return s[:n]
	}
	return make([]T, n)
}

func sqrt(x float64) float64 { return math.Sqrt(x) }

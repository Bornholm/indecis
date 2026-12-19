// Package linalg provides the numerical kernels for training and
// inference: matrix product, vector operations.
//
// Everything is float32, contiguous row-major. The matrix product follows
// the GotoBLAS scheme: both operands are copied ("packed") into contiguous
// panels, then a micro-kernel computes mr×nr tiles in registers. Packing
// absorbs the transpositions: the three forms backpropagation needs
// (A·B, A·Bᵀ, Aᵀ·B) share the same micro-kernel.
//
// Only the micro-kernel is architecture-dependent. It exists in two
// versions: portable SIMD (GOEXPERIMENT=simd) and scalar. The rest of the
// package is shared.
//
// The code leading to SIMD does not use closures: with Go 1.27's
// experimental support, a closure calling a SIMD function crashes the
// compiler.
package linalg

import (
	"math"
	"sync"
	"sync/atomic"
)

const (
	mr = 6   // rows of a micro-kernel tile
	kc = 256 // depth of a k block: a B panel fits in L1/L2
	mc = 72  // rows of A per task (multiple of mr)
	nc = 256 // columns of C per task (rounded to a multiple of nr)

	// Columns of C up to which a k block of the packed B (l2Cols·kc
	// floats, 512 KB) fits in a core's L2 cache.
	l2Cols = 512

	// Minimum multiply-adds per worker (~0.2 ms on AVX2).
	macsPerWorker = 8 << 20
)

// MatMul computes C = op(A)·op(B), or C += op(A)·op(B) if accumulate.
//
// op(A) is m×k: A is stored m×k, or k×m if transA.
// op(B) is k×n: B is stored k×n, or n×k if transB.
// C is m×n.
func MatMul(c, a, b []float32, m, k, n int, transA, transB, accumulate bool) {
	if m == 0 || n == 0 {
		return
	}
	if len(c) < m*n || len(a) < m*k || len(b) < k*n {
		panic("linalg: MatMul: slice too short")
	}
	if k == 0 {
		if !accumulate {
			clear(c[:m*n])
		}
		return
	}

	g := &gemm{
		c: c, a: a, b: b,
		m: m, k: k, n: n,
		transA: transA, transB: transB,
		accumulate: accumulate,
		nr:         nr(),
	}
	g.run(Workers())
}

// MatMulSerial is MatMul without internal parallelism, for calls made from
// tasks that are already parallel (one attention head per goroutine).
func MatMulSerial(c, a, b []float32, m, k, n int, transA, transB, accumulate bool) {
	if m == 0 || n == 0 {
		return
	}
	if len(c) < m*n || len(a) < m*k || len(b) < k*n {
		panic("linalg: MatMulSerial: slice too short")
	}
	if k == 0 {
		if !accumulate {
			clear(c[:m*n])
		}
		return
	}
	g := &gemm{
		c: c, a: a, b: b,
		m: m, k: k, n: n,
		transA: transA, transB: transB,
		accumulate: accumulate,
		nr:         nr(),
	}
	g.run(1)
}

type gemm struct {
	c, a, b        []float32
	m, k, n        int
	transA, transB bool
	accumulate     bool
	nr             int
	mcr            int // rows of C per task (multiple of mr)
	ncr            int // columns of C per task (multiple of nr)

	// pre, if set, provides B already packed; otherwise bbuf holds it, one
	// block of panels·nr·kc elements per kc slice of k.
	pre    *PackedB
	bbuf   []float32
	panels int

	tasksM, tasksN int
	next           atomic.Int64
}

// run packs B once, then hands out regions of C: a task owns its rows and
// columns and walks the kc blocks of k itself, in order. The goroutines
// are started once per product, not once per k block: a weight gradient
// (k is the number of tokens of the batch) has dozens of blocks, each
// well under a millisecond. Each element of C still sums the blocks in
// the same order, whoever computes it.
func (g *gemm) run(limit int) {
	// As many workers as the computation justifies: launching and
	// synchronizing a goroutine costs more than a few million
	// multiplications. A single sentence (28 tokens) thus runs twice as
	// fast on one core as spread over fourteen.
	active := min(limit, max(1, g.m*g.n*g.k/macsPerWorker))
	g.mcr = mc
	g.ncr = (g.n + g.nr - 1) / g.nr * g.nr
	if active > 1 {
		// Four tasks per worker: on a hybrid processor, the slow cores
		// (E, LP-E) only pick up a small share. With enough rows, a task
		// holds all the columns and packs its rows of A once. With fewer,
		// the rows are cut finer as long as a k block of the packed B
		// stays in the L2 cache (narrow C): a task walks it once per k
		// block. For a wide C the columns are split too, into regions
		// about as many rows as columns: thin regions would either read
		// all of B for a few rows or pack the same rows of A many times.
		want := 4 * active
		if (g.m+mc-1)/mc < want {
			if g.n <= l2Cols {
				g.mcr = min(mc, max(mr, g.m/want/mr*mr))
			} else {
				side := int(math.Sqrt(float64(g.m) * float64(g.n) / float64(want)))
				g.mcr = min(mc, max(2*mr, side/mr*mr))
			}
			if tasksM := (g.m + g.mcr - 1) / g.mcr; tasksM < want {
				split := (want + tasksM - 1) / tasksM
				cols := (g.n + split - 1) / split
				g.ncr = max(g.nr, (cols+g.nr-1)/g.nr*g.nr)
			}
		}
	}
	g.tasksM = (g.m + g.mcr - 1) / g.mcr
	g.tasksN = (g.n + g.ncr - 1) / g.ncr
	workers := min(active, g.tasksM*g.tasksN)

	if g.pre == nil {
		g.panels = (g.n + g.nr - 1) / g.nr
		blocks := (g.k + kc - 1) / kc
		g.bbuf = getBBuf(blocks * g.panels * g.nr * kc)
		defer putBBuf(g.bbuf)
		g.fanOut(min(workers, blocks*((g.panels+packPanels-1)/packPanels)), (*gemm).packBWork)
	}
	g.fanOut(workers, (*gemm).work)
}

// fanOut runs fn on workers goroutines, the calling one included, and
// waits for them. Without closures: see the package comment.
func (g *gemm) fanOut(workers int, fn func(*gemm)) {
	g.next.Store(0)
	if workers <= 1 {
		fn(g)
		return
	}
	// If fn panics here, the panic waits for the other goroutines: the
	// buffers of the product are not given back while they read them.
	var wg sync.WaitGroup
	defer wg.Wait()
	wg.Add(workers - 1)
	for w := 1; w < workers; w++ {
		go g.worker(&wg, fn)
	}
	fn(g)
}

func (g *gemm) worker(wg *sync.WaitGroup, fn func(*gemm)) {
	defer wg.Done()
	fn(g)
}

// packPanels is the number of B panels a packing task takes.
const packPanels = 16

// packBWork packs slices of packPanels panels of a k block until none
// remain.
func (g *gemm) packBWork() {
	chunks := (g.panels + packPanels - 1) / packPanels
	total := int64((g.k + kc - 1) / kc * chunks)
	for {
		t := g.next.Add(1) - 1
		if t >= total {
			return
		}
		p, ch := int(t)/chunks, int(t)%chunks
		kb := min(kc, g.k-p*kc)
		g.packB(g.block(p), p*kc, kb, ch*packPanels*g.nr, min((ch+1)*packPanels*g.nr, g.n))
	}
}

// block returns the packed B of the p-th kc slice of k.
func (g *gemm) block(p int) []float32 {
	if g.pre != nil {
		return g.pre.blocks[p]
	}
	off := p * g.panels * g.nr * kc
	return g.bbuf[off : off+g.panels*g.nr*min(kc, g.k-p*kc)]
}

// work processes tasks (row block × column block) until exhausted.
func (g *gemm) work() {
	apack := getBuf((g.mcr + mr - 1) / mr * mr * min(kc, g.k))
	tile := getBuf(mr * g.nr)
	defer putBuf(apack)
	defer putBuf(tile)

	total := int64(g.tasksM * g.tasksN)
	for {
		t := g.next.Add(1) - 1
		if t >= total {
			return
		}
		ti, tj := int(t)/g.tasksN, int(t)%g.tasksN
		i0, i1 := ti*g.mcr, min(ti*g.mcr+g.mcr, g.m)
		j0, j1 := tj*g.ncr, min(tj*g.ncr+g.ncr, g.n)
		// The full tiles read an A that is not transposed where it is:
		// only the rows of an incomplete last panel are packed. A partial
		// last panel of columns goes through the packed A.
		direct := !g.transA && g.n%g.nr == 0 && directA()
		for p, pc := 0, 0; pc < g.k; p, pc = p+1, pc+kc {
			kb := min(kc, g.k-pc)
			if !direct {
				g.packA(apack, i0, i1, pc, kb)
			} else if full := i0 + (i1-i0)/mr*mr; full < i1 {
				g.packA(apack[(full-i0)*kb:], full, i1, pc, kb)
			}
			g.compute(apack, tile, g.block(p), i0, i1, j0, j1, pc, kb, pc == 0 && !g.accumulate, direct)
		}
	}
}

// compute chains the micro-kernels over the block [i0,i1)×[j0,j1) for the
// k block [pc,pc+kb), packed in apack and bpack. A full tile goes
// straight into C when the kernel can, reading A in place if direct (see
// work); the others pass through tile.
func (g *gemm) compute(apack, tile, bpack []float32, i0, i1, j0, j1, pc, kb int, store, direct bool) {
	nr := g.nr
	for j := j0; j < j1; j += nr {
		bp := bpack[(j/nr)*nr*kb : (j/nr+1)*nr*kb]
		cols := min(nr, j1-j)
		for i := i0; i < i1; i += mr {
			rows := min(mr, i1-i)
			if direct && rows == mr {
				microKernelCL(kb, g.a[i*g.k+pc:], g.k, bp, g.c[i*g.n+j:], g.n, !store)
				continue
			}
			ap := apack[((i-i0)/mr)*mr*kb : ((i-i0)/mr+1)*mr*kb]
			if rows == mr && cols == nr && microKernelC(kb, ap, bp, g.c[i*g.n+j:], g.n, !store) {
				continue
			}
			microKernel(kb, ap, bp, tile, nr)
			for r := 0; r < rows; r++ {
				dst := g.c[(i+r)*g.n+j : (i+r)*g.n+j+cols]
				src := tile[r*nr : r*nr+cols]
				if store {
					copy(dst, src)
				} else {
					for x, v := range src {
						dst[x] += v
					}
				}
			}
		}
	}
}

// packA copies rows [i0,i1) × columns [pc,pc+kb) of op(A) into panels of
// mr rows: panel p, depth q -> apack[p·mr·kb + q·mr + r].
// Rows beyond m are padded with zeros.
func (g *gemm) packA(apack []float32, i0, i1, pc, kb int) {
	if g.transA {
		// A stored k×m: op(A)[i][q] = A[q][i]. One pass over each stored
		// row, whose elements [i0,i1) are contiguous, spread over the
		// panels.
		full := (i1 - i0) / mr
		for q := 0; q < kb; q++ {
			src := g.a[(pc+q)*g.m+i0 : (pc+q)*g.m+i1]
			for p := 0; p < full; p++ {
				// Element by element: an array assignment calls memmove.
				d, v := (*[mr]float32)(apack[p*mr*kb+q*mr:]), (*[mr]float32)(src[p*mr:])
				d[0], d[1], d[2], d[3], d[4], d[5] = v[0], v[1], v[2], v[3], v[4], v[5]
			}
			if rest := src[full*mr:]; len(rest) > 0 {
				d := apack[full*mr*kb+q*mr : full*mr*kb+q*mr+mr]
				copy(d, rest)
				clear(d[len(rest):])
			}
		}
		return
	}
	for i := i0; i < i1; i += mr {
		dst := apack[((i-i0)/mr)*mr*kb : ((i-i0)/mr+1)*mr*kb]
		rows := min(mr, i1-i)
		if rows == mr {
			// The six rows at once: one pass over dst.
			a := g.a[i*g.k+pc:]
			k := g.k
			s0, s1, s2 := a[:kb], a[k:k+kb], a[2*k:2*k+kb]
			s3, s4, s5 := a[3*k:3*k+kb], a[4*k:4*k+kb], a[5*k:5*k+kb]
			for q := range kb {
				d := (*[mr]float32)(dst[q*mr:])
				d[0], d[1], d[2], d[3], d[4], d[5] = s0[q], s1[q], s2[q], s3[q], s4[q], s5[q]
			}
			continue
		}
		for r := 0; r < mr; r++ {
			if r >= rows {
				for q := 0; q < kb; q++ {
					dst[q*mr+r] = 0
				}
				continue
			}
			src := g.a[(i+r)*g.k+pc : (i+r)*g.k+pc+kb]
			for q, v := range src {
				dst[q*mr+r] = v
			}
		}
	}
}

// packB copies rows [pc,pc+kb) of op(B), columns [j0,j1) (j0 a multiple
// of nr), into panels of nr columns: panel p, depth q ->
// bpack[p·nr·kb + q·nr + c].
func (g *gemm) packB(bpack []float32, pc, kb, j0, j1 int) {
	nr := g.nr
	for j := j0; j < j1; j += nr {
		dst := bpack[(j/nr)*nr*kb : (j/nr+1)*nr*kb]
		cols := min(nr, g.n-j)
		if g.transB {
			// B stored n×k: op(B)[q][j] = B[j][q]
			for c := 0; c < nr; c++ {
				if c >= cols {
					for q := 0; q < kb; q++ {
						dst[q*nr+c] = 0
					}
					continue
				}
				src := g.b[(j+c)*g.k+pc : (j+c)*g.k+pc+kb]
				for q, v := range src {
					dst[q*nr+c] = v
				}
			}
			continue
		}
		for q := 0; q < kb; q++ {
			src := g.b[(pc+q)*g.n+j : (pc+q)*g.n+j+cols]
			d := dst[q*nr : q*nr+nr]
			copy(d, src)
			clear(d[cols:])
		}
	}
}

// PackedB is a B operand packed once and for all. A model's weights don't
// change between requests: packing them on every product used to cost
// nearly a fifth of inference time.
type PackedB struct {
	k, n, nr int
	blocks   [][]float32 // one block per kc-row slice of op(B)
}

// PackB packs op(B), k×n: B is stored k×n, or n×k if transB. The result no
// longer depends on b, which can change afterwards.
func PackB(b []float32, k, n int, transB bool) *PackedB {
	if len(b) < k*n {
		panic("linalg: PackB: slice too short")
	}
	p := &PackedB{k: k, n: n, nr: nr()}
	g := &gemm{b: b, k: k, n: n, transB: transB, nr: p.nr}
	panels := (n + p.nr - 1) / p.nr
	for pc := 0; pc < k; pc += kc {
		kb := min(kc, k-pc)
		blk := make([]float32, panels*p.nr*kb)
		g.packB(blk, pc, kb, 0, n)
		p.blocks = append(p.blocks, blk)
	}
	return p
}

// Unpack rewrites B, in the layout given to PackB, from the packed form.
func (p *PackedB) Unpack(b []float32, transB bool) {
	k, n, nr := p.k, p.n, p.nr
	if len(b) < k*n {
		panic("linalg: Unpack: slice too short")
	}
	for bi, blk := range p.blocks {
		pc := bi * kc
		kb := min(kc, k-pc)
		for j := 0; j < n; j++ {
			panel := blk[(j/nr)*nr*kb:]
			c := j % nr
			for q := 0; q < kb; q++ {
				v := panel[q*nr+c]
				if transB {
					b[j*k+pc+q] = v
				} else {
					b[(pc+q)*n+j] = v
				}
			}
		}
	}
}

// Size is the number of float32 elements used.
func (p *PackedB) Size() int {
	n := 0
	for _, b := range p.blocks {
		n += len(b)
	}
	return n
}

// MatMulPacked is MatMul with a B packed by PackB: C = A·op(B), A being
// m×k.
func MatMulPacked(c, a []float32, b *PackedB, m int, accumulate bool) {
	MatMulPackedN(c, a, b, m, accumulate, Workers())
}

// MatMulPackedN is MatMulPacked with at most limit workers.
func MatMulPackedN(c, a []float32, b *PackedB, m int, accumulate bool, limit int) {
	k, n := b.k, b.n
	if m == 0 || n == 0 || k == 0 {
		if !accumulate && k == 0 {
			clear(c[:m*n])
		}
		return
	}
	if len(c) < m*n || len(a) < m*k {
		panic("linalg: MatMulPacked: slice too short")
	}
	if b.nr != nr() {
		panic("linalg: MatMulPacked: B packed for a different micro-kernel")
	}
	g := &gemm{
		c: c, a: a,
		m: m, k: k, n: n,
		accumulate: accumulate,
		nr:         b.nr,
		pre:        b,
	}
	g.run(max(1, min(limit, Workers())))
}

var bufPool sync.Pool

func getBuf(n int) []float32 {
	if p, ok := bufPool.Get().(*[]float32); ok && cap(*p) >= n {
		return (*p)[:n]
	}
	return make([]float32, n)
}

func putBuf(b []float32) {
	bufPool.Put(&b)
}

// bbufPool holds the buffers of a whole packed B, much larger than the
// per-worker buffers of bufPool.
var bbufPool sync.Pool

func getBBuf(n int) []float32 {
	if p, ok := bbufPool.Get().(*[]float32); ok && cap(*p) >= n {
		return (*p)[:n]
	}
	return make([]float32, n)
}

func putBBuf(b []float32) {
	bbufPool.Put(&b)
}

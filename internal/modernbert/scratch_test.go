package modernbert

import (
	"math"
	"testing"
)

func TestScratchReuse(t *testing.T) {
	var nilScratch *scratch
	if b := nilScratch.get(8); len(b) != 8 {
		t.Fatalf("nil scratch: %d values", len(b))
	}
	nilScratch.put(make([]float32, 8))
	nilScratch.tick()

	s := &scratch{}
	a := s.get(100000)
	a[0] = 7
	s.put(a)
	if b := s.get(60000); &b[0] != &a[0] || len(b) != 60000 {
		t.Fatal("a buffer of 100000 should serve a request of 60000")
	} else {
		s.put(b)
	}
	if b := s.get(1000); &b[0] == &a[0] {
		t.Fatal("a buffer of 100000 should not be spent on a request of 1000")
	}
	if b := s.zero(100000); &b[0] != &a[0] || b[0] != 0 {
		t.Fatal("zero should reuse the buffer and clear it")
	} else {
		s.put(b)
	}
	// The smallest that fits.
	small := s.get(70000)
	s.put(small)
	if &small[0] == &a[0] {
		s.put(make([]float32, 70000))
	}
	if b := s.get(65000); cap(b) != 70000 {
		t.Fatalf("got a buffer of %d, want the one of 70000", cap(b))
	}
	// A buffer nobody asks for is dropped.
	for range scratchKeep + 1 {
		s.tick()
	}
	if len(s.free) != 0 {
		t.Fatalf("%d buffers kept after %d releases", len(s.free), scratchKeep+1)
	}
}

// A step run on recycled buffers, which hold the values of a longer batch,
// gives the hidden states and the gradients of a step run on new ones.
func TestTrainStepOnRecycledBuffers(t *testing.T) {
	fresh := tinyModel(t, 3)
	cfg := fresh.Cfg
	short := NewBatch([][]int32{{1, 5, 9, 2}, {1, 7, 2}, {3}}, cfg.PadID)
	long := NewBatch([][]int32{{1, 5, 9, 2, 8, 8, 4, 11, 12, 13, 2}, {1, 7, 2, 4, 4, 4, 4, 9}, {6, 6, 6, 6, 6, 6, 6, 6, 6}}, cfg.PadID)

	step := func(m *Model, g *Grads, b Batch, release bool) (hidden []float32, grads [][]float32) {
		m.ZeroGrad(g)
		s, err := m.Forward(b)
		if err != nil {
			t.Fatal(err)
		}
		hidden = append(hidden, s.Hidden...)
		d := make([]float32, len(s.Hidden))
		for bi, n := range b.Lens {
			for i := 0; i < n*cfg.Hidden; i++ {
				d[bi*b.T*cfg.Hidden+i] = float32(math.Sin(float64(i + bi)))
			}
		}
		m.Backward(s, d, g)
		if release {
			s.Release()
		}
		for _, p := range m.Params() {
			if p != m.Emb {
				grads = append(grads, append([]float32(nil), p.G...))
			}
		}
		for _, id := range g.Emb.IDs() {
			grads = append(grads, append([]float32(nil), g.Emb.Rows[id]...))
		}
		return hidden, grads
	}

	wantH, wantG := step(fresh, fresh.EnableGrad(), short, false)

	m := tinyModel(t, 3)
	g := m.EnableGrad()
	step(m, g, long, true)
	// Poison what came back: a value read before being written shows.
	for _, b := range m.scratch.free {
		b = b[:cap(b)]
		for i := range b {
			b[i] = float32(math.NaN())
		}
	}
	gotH, gotG := step(m, g, short, true)
	if len(m.scratch.free) == 0 {
		t.Fatal("no buffer came back to the scratch")
	}
	same := func(name string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("%s[%d]: %v, want %v", name, i, got[i], want[i])
			}
		}
	}
	same("hidden", gotH, wantH)
	if len(gotG) != len(wantG) {
		t.Fatalf("%d gradients, want %d", len(gotG), len(wantG))
	}
	for i := range gotG {
		same("gradient", gotG[i], wantG[i])
	}
}

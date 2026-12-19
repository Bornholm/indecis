package modernbert

import "sync"

// scratch recycles the large buffers of the training steps. A step
// allocates the activations of every layer, which the backward pass reads
// back: hundreds of megabytes for long sequences (the attention
// probabilities alone are B·heads·T² values per layer), that the runtime
// would zero on one core at each step, then collect.
//
// A buffer comes back with whatever it held: the caller writes it all, or
// asks for a zeroed one.
type scratch struct {
	mu    sync.Mutex
	free  [][]float32
	stamp []int // release count at which the buffer came back
	now   int
}

// scratchKeep is the number of releases a buffer can stay unused before
// it is dropped: the sizes follow the lengths of the batches, and a buffer
// no step asks for any more should not be kept.
const scratchKeep = 16

// get returns a buffer of n values: the smallest free one that holds them
// without being more than twice too large, or a new one.
func (s *scratch) get(n int) []float32 {
	if s == nil || n == 0 {
		return make([]float32, n)
	}
	s.mu.Lock()
	best := -1
	for i, b := range s.free {
		if c := cap(b); c >= n && c <= 2*n+4096 && (best < 0 || c < cap(s.free[best])) {
			best = i
		}
	}
	if best < 0 {
		s.mu.Unlock()
		return make([]float32, n)
	}
	b := s.free[best]
	last := len(s.free) - 1
	s.free[best], s.stamp[best] = s.free[last], s.stamp[last]
	s.free, s.stamp = s.free[:last], s.stamp[:last]
	s.mu.Unlock()
	return b[:n]
}

// zero is get with the buffer set to zero.
func (s *scratch) zero(n int) []float32 {
	b := s.get(n)
	clear(b)
	return b
}

// put gives buffers back.
func (s *scratch) put(bufs ...[]float32) {
	if s == nil {
		return
	}
	s.mu.Lock()
	for _, b := range bufs {
		if cap(b) > 0 {
			s.free = append(s.free, b[:0])
			s.stamp = append(s.stamp, s.now)
		}
	}
	s.mu.Unlock()
}

// tick counts a release and drops the buffers unused for scratchKeep of
// them.
func (s *scratch) tick() {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.now++
	kept := 0
	for i, b := range s.free {
		if s.now-s.stamp[i] <= scratchKeep {
			s.free[kept], s.stamp[kept] = b, s.stamp[i]
			kept++
		}
	}
	clear(s.free[kept:])
	s.free, s.stamp = s.free[:kept], s.stamp[:kept]
	s.mu.Unlock()
}

package main

import (
	"net/http"
	"runtime"
	"runtime/debug"
	"runtime/metrics"
	"sync"
	"sync/atomic"
	"time"
)

// gcPercent is the GOGC that lets about headroom bytes of garbage pile up
// above a live heap of live bytes: Go collects when the heap has grown by
// GOGC percent of its live part. It never exceeds ceiling, the GOGC the
// process started with (100 unless the operator set another), and stays
// above 10 when the ceiling allows, so that a model part loaded later
// cannot make the collector run without end.
func gcPercent(headroom, live uint64, ceiling int) int {
	return min(int(min(max(headroom*100/max(live, 1), 10), 100)), ceiling)
}

// gcSentinel is collected at each cycle: its finalizer is where the tuner
// runs (see tuneGC). Larger than the tiny allocator's blocks, so that it
// is not kept alive by a neighbor.
type gcSentinel struct{ _ [32]byte }

// tuneGC keeps the collection threshold about headroom bytes above the
// live heap, whatever that is: it sets GOGC again after each collection,
// from the heap the collection found live, and never above ceiling. The
// function returned stops it.
//
// A threshold set once at startup only fits models that sit in the heap. A
// compact model is memory-mapped and leaves a live heap of a few MB: GOGC
// then stays at its ceiling, and under load, when the buffers of the
// requests make hundreds of MB of live heap, as much garbage piles up on
// top.
func tuneGC(headroom uint64, ceiling int) (stop func()) {
	sample := []metrics.Sample{{Name: "/gc/heap/live:bytes"}}
	last := -1
	var stopped atomic.Bool
	var tune func(*gcSentinel)
	tune = func(s *gcSentinel) {
		if stopped.Load() {
			return
		}
		metrics.Read(sample)
		if sample[0].Value.Kind() == metrics.KindUint64 {
			if pct := gcPercent(headroom, sample[0].Value.Uint64(), ceiling); pct != last {
				debug.SetGCPercent(pct)
				last = pct
			}
		}
		runtime.SetFinalizer(s, tune) // again at the next collection
	}
	runtime.SetFinalizer(&gcSentinel{}, tune)
	return func() { stopped.Store(true) }
}

// idleRelease returns memory to the system once the server has been idle
// for a while. Go frees the buffers of a request at the next collection,
// but a collection only comes with new allocations, and the freed memory
// goes back to the system slowly: without this, a server that indexed a
// corpus keeps its peak as resident memory, for nothing.
type idleRelease struct {
	next    http.Handler
	after   time.Duration
	release func()

	inFlight atomic.Int64
	mu       sync.Mutex
	timer    *time.Timer
}

// releaseWhenIdle wraps next: after of quiet following the last request,
// the memory it left is returned to the system.
func releaseWhenIdle(next http.Handler, after time.Duration) *idleRelease {
	return &idleRelease{next: next, after: after, release: func() {
		// Buffers kept in a sync.Pool survive one collection: the first
		// one retires them, the second, in FreeOSMemory, frees them.
		runtime.GC()
		debug.FreeOSMemory()
	}}
}

func (h *idleRelease) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.inFlight.Add(1)
	h.mu.Lock()
	if h.timer != nil {
		h.timer.Stop()
		h.timer = nil
	}
	h.mu.Unlock()
	defer h.done()
	h.next.ServeHTTP(w, r)
}

// done arms the release when the last request in flight ends.
func (h *idleRelease) done() {
	if h.inFlight.Add(-1) != 0 {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.timer != nil {
		h.timer.Stop()
	}
	var timer *time.Timer
	timer = time.AfterFunc(h.after, func() {
		// A request that came in the meantime keeps its memory: the
		// release waits for the next quiet period. One that starts just
		// after this check runs during the release: it only pays the
		// pause of a collection.
		h.mu.Lock()
		idle := h.timer == timer && h.inFlight.Load() == 0
		if h.timer == timer {
			h.timer = nil
		}
		h.mu.Unlock()
		if idle {
			h.release()
		}
	})
	h.timer = timer
}

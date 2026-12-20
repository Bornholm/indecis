package main

import (
	"net/http"
	"net/http/httptest"
	"runtime"
	"runtime/debug"
	"sync/atomic"
	"testing"
	"time"
)

func TestGCPercent(t *testing.T) {
	const mib = 1 << 20
	for _, c := range []struct {
		headroom, live uint64
		want           int
	}{
		{64 * mib, 0, 100},         // nothing live yet
		{64 * mib, 8 * mib, 100},   // compact model at rest: Go's default
		{64 * mib, 64 * mib, 100},  // as much garbage as live
		{64 * mib, 256 * mib, 25},  // requests in flight
		{64 * mib, 512 * mib, 12},  // a model in the heap
		{64 * mib, 4096 * mib, 10}, // never below 10
	} {
		if got := gcPercent(c.headroom, c.live); got != c.want {
			t.Errorf("gcPercent(%d MiB, %d MiB) = %d, want %d", c.headroom/mib, c.live/mib, got, c.want)
		}
	}
}

// The threshold follows the live heap: tightened while a large buffer is
// alive, back to Go's default once it is gone.
func TestTuneGCFollowsLiveHeap(t *testing.T) {
	defer debug.SetGCPercent(debug.SetGCPercent(100))
	tuneGC(32 << 20)
	// The finalizer of a collection sets the threshold: collect until it
	// is within the bounds, for a slow machine.
	settles := func(lo, hi int) (pct int) {
		for range 100 {
			runtime.GC()
			time.Sleep(20 * time.Millisecond)
			pct = debug.SetGCPercent(100)
			debug.SetGCPercent(pct)
			if pct >= lo && pct <= hi {
				break
			}
		}
		return pct
	}
	big := make([]byte, 128<<20)
	for i := 0; i < len(big); i += 4096 {
		big[i] = 1
	}
	// 32 MiB above 128 MiB and the little the test binary holds.
	if pct := settles(20, 25); pct < 20 || pct > 25 {
		t.Errorf("GOGC with 128 MiB live: %d, want about 25", pct)
	}
	runtime.KeepAlive(big)
	big = nil
	if pct := settles(100, 100); pct != 100 {
		t.Errorf("GOGC once the buffer is gone: %d, want 100", pct)
	}
}

// The memory is released once, after the quiet time that follows the last
// request, and not while a request is in flight.
func TestReleaseWhenIdle(t *testing.T) {
	var released atomic.Int64
	hold := make(chan struct{})
	h := releaseWhenIdle(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slow" {
			<-hold
		}
	}), 30*time.Millisecond)
	h.release = func() { released.Add(1) }
	get := func(path string) { h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("GET", path, nil)) }

	if time.Sleep(60 * time.Millisecond); released.Load() != 0 {
		t.Fatal("released before any request")
	}
	// Requests closer than the quiet time: one release, after the last.
	for range 3 {
		get("/")
		time.Sleep(5 * time.Millisecond)
	}
	if released.Load() != 0 {
		t.Fatal("released between close requests")
	}
	time.Sleep(100 * time.Millisecond)
	if n := released.Load(); n != 1 {
		t.Fatalf("%d releases after a burst, want 1", n)
	}
	// A request in flight holds the release, even past the quiet time
	// that followed another one.
	done := make(chan struct{})
	go func() { get("/slow"); close(done) }()
	time.Sleep(10 * time.Millisecond)
	get("/")
	time.Sleep(100 * time.Millisecond)
	if n := released.Load(); n != 1 {
		t.Fatalf("%d releases with a request in flight, want 1", n)
	}
	close(hold)
	<-done
	time.Sleep(100 * time.Millisecond)
	if n := released.Load(); n != 2 {
		t.Fatalf("%d releases once the slow request ended, want 2", n)
	}
}

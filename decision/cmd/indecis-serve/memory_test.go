package main

import (
	"net/http"
	"net/http/httptest"
	"runtime"
	"runtime/debug"
	"testing"
	"time"
)

func TestGCPercent(t *testing.T) {
	const mib = 1 << 20
	for _, c := range []struct {
		headroom, live uint64
		ceiling, want  int
	}{
		{64 * mib, 0, 100, 100},         // nothing live yet
		{64 * mib, 8 * mib, 100, 100},   // compact model at rest: Go's default
		{64 * mib, 64 * mib, 100, 100},  // as much garbage as live
		{64 * mib, 256 * mib, 100, 25},  // requests in flight
		{64 * mib, 512 * mib, 100, 12},  // a model in the heap
		{64 * mib, 4096 * mib, 100, 10}, // never below 10
		{64 * mib, 8 * mib, 20, 20},     // GOGC=20 set by the operator: kept
		{64 * mib, 512 * mib, 20, 12},   // and still tightened under it
		{64 * mib, 4096 * mib, 5, 5},    // a ceiling under the floor wins
		{64 * mib, 8 * mib, 200, 100},   // a higher GOGC does not loosen it
	} {
		if got := gcPercent(c.headroom, c.live, c.ceiling); got != c.want {
			t.Errorf("gcPercent(%d MiB, %d MiB, %d) = %d, want %d", c.headroom/mib, c.live/mib, c.ceiling, got, c.want)
		}
	}
}

// The threshold follows the live heap: tightened while a large buffer is
// alive, back to Go's default once it is gone.
func TestTuneGCFollowsLiveHeap(t *testing.T) {
	defer debug.SetGCPercent(debug.SetGCPercent(100))
	defer tuneGC(32<<20, 100)() // stopped first: it would set GOGC again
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
	const quiet = 200 * time.Millisecond
	released := make(chan struct{}, 8)
	entered, hold := make(chan struct{}), make(chan struct{})
	h := releaseWhenIdle(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slow" {
			close(entered)
			<-hold
		}
	}), quiet)
	h.release = func() { released <- struct{}{} }
	get := func(path string) { h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("GET", path, nil)) }
	// none reports a release that came within d; one waits for a release.
	none := func(d time.Duration, when string) {
		t.Helper()
		select {
		case <-released:
			t.Fatalf("released %s", when)
		case <-time.After(d):
		}
	}
	one := func(when string) {
		t.Helper()
		select {
		case <-released:
		case <-time.After(10 * time.Second):
			t.Fatalf("no release %s", when)
		}
	}

	none(2*quiet, "before any request")
	// Requests closer than the quiet time: one release, after the last.
	for range 3 {
		get("/")
		none(quiet/10, "between close requests")
	}
	one("after a burst")
	none(2*quiet, "a second time after a burst")
	// A request in flight holds the release, even past the quiet time
	// that followed another one.
	done := make(chan struct{})
	go func() { get("/slow"); close(done) }()
	<-entered
	get("/")
	none(3*quiet, "with a request in flight")
	close(hold)
	<-done
	one("once the slow request ended")
	none(2*quiet, "a second time once the slow request ended")
}

package indecis

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func checkpointOptions() TrainOptions {
	opts := DefaultTrainOptions()
	// Dropout draws at each step: resuming must bring the generator back
	// where it was, not only the weights.
	opts.Epochs, opts.BatchSize, opts.Dropout = 3, 4, 0.1
	opts.LR, opts.HeadLR = 2e-4, 5e-3
	return opts
}

func sameWeights(t *testing.T, a, b *Model) {
	t.Helper()
	wa, wb := a.trainWeights(), b.trainWeights()
	for i := range wa {
		for j := range wa[i] {
			if wa[i][j] != wb[i][j] {
				t.Fatalf("parameter %d differs at %d: %g and %g", i, j, wa[i][j], wb[i][j])
			}
		}
	}
	if a.Info().Steps != b.Info().Steps {
		t.Fatalf("steps: %d and %d", a.Info().Steps, b.Info().Steps)
	}
}

func fitWhole(t *testing.T) *Model {
	t.Helper()
	m, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Fit(context.Background(), toyData, checkpointOptions()); err != nil {
		t.Fatal(err)
	}
	return m
}

// An interrupted training, resumed by another process, ends with the
// weights of a training nobody interrupted.
func TestFitResumesAfterAnInterruption(t *testing.T) {
	whole := fitWhole(t)
	for _, stopAt := range []int{1, 3, 5} {
		path := filepath.Join(t.TempDir(), "state")
		opts := checkpointOptions()
		opts.Checkpoint = path
		ctx, cancel := context.WithCancel(context.Background())
		opts.Progress = func(p Progress) {
			if p.Step == stopAt {
				cancel()
			}
		}
		m, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Fit(ctx, toyData, opts); !errors.Is(err, ErrInterrupted) || !errors.Is(err, context.Canceled) {
			t.Fatalf("stop at %d: %v", stopAt, err)
		}
		cancel()

		opts.Progress = nil
		var steps []int
		opts.Progress = func(p Progress) { steps = append(steps, p.Step) }
		resumed, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
		if err != nil {
			t.Fatal(err)
		}
		if err := resumed.Fit(context.Background(), toyData, opts); err != nil {
			t.Fatal(err)
		}
		if len(steps) == 0 || steps[0] != stopAt+1 {
			t.Fatalf("stop at %d: resumed at %v", stopAt, steps)
		}
		sameWeights(t, whole, resumed)
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("the state outlives the training: %v", err)
		}
	}
}

// A state written along the way, as a machine that goes down leaves it,
// resumes like one written on interruption.
func TestFitResumesFromAPeriodicState(t *testing.T) {
	whole := fitWhole(t)
	dir := t.TempDir()
	path, kept := filepath.Join(dir, "state"), filepath.Join(dir, "kept")
	opts := checkpointOptions()
	opts.Checkpoint, opts.CheckpointEvery = path, time.Nanosecond
	opts.Progress = func(p Progress) {
		// The state of step 4 is on disk when step 5 reports.
		if p.Step == 5 {
			b, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(kept, b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	m, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Fit(context.Background(), toyData, opts); err != nil {
		t.Fatal(err)
	}
	sameWeights(t, whole, m)

	opts.Checkpoint, opts.CheckpointEvery, opts.Progress = kept, 0, nil
	resumed, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
	if err != nil {
		t.Fatal(err)
	}
	if err := resumed.Fit(context.Background(), toyData, opts); err != nil {
		t.Fatal(err)
	}
	sameWeights(t, whole, resumed)
}

// A state does not resume another training.
func TestFitRefusesAStateOfAnotherTraining(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state")
	opts := checkpointOptions()
	opts.Checkpoint = path
	ctx, cancel := context.WithCancel(context.Background())
	opts.Progress = func(p Progress) { cancel() }
	m, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Fit(ctx, toyData, opts); !errors.Is(err, ErrInterrupted) {
		t.Fatal(err)
	}
	opts.Progress = nil
	for name, change := range map[string]func(*TrainOptions) []int{
		"options":  func(o *TrainOptions) []int { o.LR *= 2; return nil },
		"examples": func(o *TrainOptions) []int { return []int{1} },
	} {
		o := opts
		data := toyData
		if change(&o) != nil {
			data = toyData[1:]
		}
		other, err := New(bekkoDir(t), toySchema, 1, WithMaxLen(64))
		if err != nil {
			t.Fatal(err)
		}
		if err := other.Fit(context.Background(), data, o); err == nil {
			t.Fatalf("other %s: resumed", name)
		}
	}
	if err := os.WriteFile(path, []byte("not a state"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := m.Fit(context.Background(), toyData, opts); err == nil {
		t.Fatal("a damaged state resumed")
	}
}

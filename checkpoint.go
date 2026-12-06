package indecis

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/bornholm/indecis/optim"
)

// ErrInterrupted is returned by Fit when its context ends and the state of
// the training was saved in TrainOptions.Checkpoint: the same call resumes
// it.
var ErrInterrupted = errors.New("indecis: training interrupted, state saved")

const checkpointMagic = "indecis-checkpoint-1\n"

// checkpoint is where a training stopped, between two steps. With the
// weights and the moments of the optimizers that follow it in the file, it
// is enough to go on as if nothing had happened.
type checkpoint struct {
	// Fingerprint ties the state to the examples, the options and the
	// model it was taken with.
	Fingerprint string `json:"fingerprint"`
	Epoch       int    `json:"epoch"`
	// Batch is the next batch of the epoch.
	Batch  int `json:"batch"`
	Step   int `json:"step"`
	Tokens int `json:"tokens"`
	// EpochDraws counts the random draws before the batches of the epoch
	// were built, Draws those before the next step: the generator is
	// replayed up to there.
	EpochDraws uint64        `json:"epoch_draws"`
	Draws      uint64        `json:"draws"`
	Elapsed    time.Duration `json:"elapsed"`
	EncStep    int           `json:"enc_step"`
	HeadStep   int           `json:"head_step"`

	weights   [][]float32
	enc, head optim.State
}

// countedSource counts the draws of a generator, whose state cannot be
// saved: drawing as many again from the same seed brings it back.
type countedSource struct {
	src rand.Source64
	n   uint64
}

func newCountedSource(seed int64) *countedSource {
	return &countedSource{src: rand.NewSource(seed).(rand.Source64)}
}

func (c *countedSource) Int63() int64   { c.n++; return c.src.Int63() }
func (c *countedSource) Uint64() uint64 { c.n++; return c.src.Uint64() }
func (c *countedSource) Seed(seed int64) {
	c.src.Seed(seed)
	c.n = 0
}

// skip draws until n draws have been made.
func (c *countedSource) skip(n uint64) error {
	if c.n > n {
		return fmt.Errorf("indecis: checkpoint: the generator is past the saved position")
	}
	for c.n < n {
		c.Uint64()
	}
	return nil
}

// trainWeights lists what a training modifies, in a fixed order: the
// parameters of the encoder, then the heads.
func (m *Model) trainWeights() [][]float32 {
	var out [][]float32
	for _, p := range m.enc.Params() {
		out = append(out, p.W)
	}
	for _, h := range m.heads {
		out = append(out, h.w, h.b)
	}
	return out
}

// fingerprint identifies a training: resuming with other examples, other
// options or another model would give a model that no training produces.
func (m *Model) fingerprint(data []encoded, opts TrainOptions) string {
	h := sha256.New()
	fmt.Fprintf(h, "%d %d %g %g %g %g %g %g %d %t %g %g %g\n", opts.Epochs, opts.BatchSize, opts.LR, opts.HeadLR,
		opts.WeightDecay, opts.Warmup, opts.ClipNorm, opts.Dropout, opts.Seed, opts.Teacher != nil,
		opts.Distill, opts.DistillTemp, opts.DistillHidden)
	for _, q := range m.schema {
		fmt.Fprintf(h, "%q %v %q\n", q.Name, q.Kind, q.Options)
	}
	buf := bufio.NewWriter(h)
	// The weights are those the training starts from, on a resume too: the
	// state is restored after this. They tell one backbone from another of
	// the same shape, and one teacher from another.
	weights := m.trainWeights()
	if opts.Teacher != nil {
		weights = append(weights, opts.Teacher.trainWeights()...)
	}
	for _, w := range weights {
		binary.Write(buf, binary.LittleEndian, int64(len(w)))
		binary.Write(buf, binary.LittleEndian, w)
	}
	fmt.Fprintf(buf, "\n%d\n", len(data))
	for _, e := range data {
		binary.Write(buf, binary.LittleEndian, int32(len(e.ids)))
		binary.Write(buf, binary.LittleEndian, e.ids)
		for _, t := range e.targets {
			binary.Write(buf, binary.LittleEndian, int32(len(t)))
			binary.Write(buf, binary.LittleEndian, t)
		}
		for _, t := range e.tags {
			binary.Write(buf, binary.LittleEndian, int32(len(t)))
			binary.Write(buf, binary.LittleEndian, t)
		}
	}
	buf.Flush()
	return fmt.Sprintf("%x", h.Sum(nil))
}

// writeCheckpoint writes the state next to its destination, then renames
// it: an interruption during the write leaves the previous state whole.
func writeCheckpoint(path string, c *checkpoint) (err error) {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(f.Name())
		}
	}()
	// The file ends with the SHA-256 of what precedes it.
	sum := sha256.New()
	w := bufio.NewWriterSize(io.MultiWriter(f, sum), 1<<20)
	head, err := json.Marshal(c)
	if err != nil {
		return err
	}
	w.WriteString(checkpointMagic)
	put := func(v any) { binary.Write(w, binary.LittleEndian, v) }
	put(uint32(len(head)))
	w.Write(head)
	arrays := func(a [][]float32) {
		put(uint32(len(a)))
		for _, x := range a {
			put(uint64(len(x)))
			put(x)
		}
	}
	rows := func(a []map[int32][]float32) {
		put(uint32(len(a)))
		for _, t := range a {
			ids := make([]int32, 0, len(t))
			for id := range t {
				ids = append(ids, id)
			}
			sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
			put(uint32(len(ids)))
			for _, id := range ids {
				put(id)
				put(uint32(len(t[id])))
				put(t[id])
			}
		}
	}
	arrays(c.weights)
	for _, s := range []optim.State{c.enc, c.head} {
		arrays(s.M)
		arrays(s.V)
		rows(s.SM)
		rows(s.SV)
	}
	if err = w.Flush(); err != nil {
		return err
	}
	if _, err = f.Write(sum.Sum(nil)); err != nil {
		return err
	}
	if err = f.Sync(); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

// readCheckpoint reads a state, or returns nil if there is none.
func readCheckpoint(path string) (*checkpoint, error) {
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if st.Size() < sha256.Size {
		return nil, fmt.Errorf("indecis: checkpoint %s: damaged file", path)
	}
	sum := sha256.New()
	r := bufio.NewReaderSize(io.TeeReader(io.LimitReader(f, st.Size()-sha256.Size), sum), 1<<20)
	fail := func(err error) (*checkpoint, error) {
		return nil, fmt.Errorf("indecis: checkpoint %s: %w", path, err)
	}
	magic := make([]byte, len(checkpointMagic))
	if _, err := io.ReadFull(r, magic); err != nil || string(magic) != checkpointMagic {
		return fail(errors.New("not a training state of this version"))
	}
	var rerr error
	get := func(v any) {
		if rerr == nil {
			rerr = binary.Read(r, binary.LittleEndian, v)
		}
	}
	// Lengths come from the file: a damaged one must not make us allocate
	// what it claims, and no array is longer than the file.
	maxLen := uint64(st.Size()) / 4
	floats := func(n uint64) []float32 {
		if rerr == nil && n > maxLen {
			rerr = errors.New("damaged file")
		}
		if rerr != nil {
			return nil
		}
		x := make([]float32, n)
		get(x)
		return x
	}
	var n uint32
	get(&n)
	if rerr != nil || n > 1<<20 {
		return fail(errors.New("damaged file"))
	}
	head := make([]byte, n)
	if _, err := io.ReadFull(r, head); err != nil {
		return fail(err)
	}
	c := &checkpoint{}
	if err := json.Unmarshal(head, c); err != nil {
		return fail(err)
	}
	arrays := func() [][]float32 {
		var k uint32
		get(&k)
		if rerr != nil || k > 1<<20 {
			rerr = errors.Join(rerr, errors.New("damaged file"))
			return nil
		}
		a := make([][]float32, k)
		for i := range a {
			var l uint64
			get(&l)
			a[i] = floats(l)
		}
		return a
	}
	rows := func() []map[int32][]float32 {
		var k uint32
		get(&k)
		if rerr != nil || k > 1<<20 {
			rerr = errors.Join(rerr, errors.New("damaged file"))
			return nil
		}
		a := make([]map[int32][]float32, k)
		for i := range a {
			a[i] = map[int32][]float32{}
			var count uint32
			get(&count)
			for j := uint32(0); j < count && rerr == nil; j++ {
				var id int32
				var l uint32
				get(&id)
				get(&l)
				a[i][id] = floats(uint64(l))
			}
		}
		return a
	}
	c.weights = arrays()
	for _, s := range []*optim.State{&c.enc, &c.head} {
		s.M, s.V, s.SM, s.SV = arrays(), arrays(), rows(), rows()
	}
	c.enc.Step, c.head.Step = c.EncStep, c.HeadStep
	if rerr != nil {
		return fail(rerr)
	}
	// Whatever is left before the sum is not of this format either.
	if n, _ := io.Copy(io.Discard, r); n != 0 {
		return fail(errors.New("damaged file"))
	}
	want := make([]byte, sha256.Size)
	if _, err := f.ReadAt(want, st.Size()-sha256.Size); err != nil {
		return fail(err)
	}
	if !bytes.Equal(sum.Sum(nil), want) {
		return fail(errors.New("damaged file"))
	}
	return c, nil
}

// restore puts the weights of a state back in the model.
func (m *Model) restore(c *checkpoint) error {
	weights := m.trainWeights()
	if len(weights) != len(c.weights) {
		return fmt.Errorf("indecis: checkpoint: %d parameters, the model has %d", len(c.weights), len(weights))
	}
	for i, w := range weights {
		if len(w) != len(c.weights[i]) {
			return fmt.Errorf("indecis: checkpoint: parameter %d has %d values, the model %d", i, len(c.weights[i]), len(w))
		}
	}
	for i, w := range weights {
		copy(w, c.weights[i])
	}
	return nil
}

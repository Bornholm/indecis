package indecis

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"time"

	"github.com/bornholm/indecis/dataset"
	"github.com/bornholm/indecis/internal/modernbert"
	"github.com/bornholm/indecis/optim"
	"github.com/bornholm/indecis/tokenizer"
)

// TrainOptions configures the fine-tuning.
type TrainOptions struct {
	Epochs    int
	BatchSize int
	// LR is the encoder's learning rate, HeadLR that of the heads, higher:
	// they start from scratch.
	LR, HeadLR  float64
	WeightDecay float64
	// Warmup is the fraction of steps spent raising the rate linearly,
	// which then decreases linearly to zero.
	Warmup float64
	// ClipNorm bounds the global gradient norm (0: no clipping).
	ClipNorm float64
	// Dropout applies to the pooled vector before the heads, and to the
	// state of each token before the heads of Spans questions.
	Dropout float64
	Seed    int64
	// Symmetric (FitEmbeddings) also optimizes the option -> texts
	// direction: each option in a batch must prefer its texts over the
	// others, like CLM's bidirectional InfoNCE loss.
	Symmetric bool
	// Progress, if provided, is called after each step.
	Progress func(Progress)

	// Checkpoint, if set, is a file where Fit saves the state of the
	// training every CheckpointEvery (0: never on its own), and when its
	// context ends: Fit then returns ErrInterrupted. A Fit that finds the
	// file resumes from it, and ends with the weights an uninterrupted
	// training gives; it refuses a state taken with other examples,
	// options or model. Fit leaves the state of the finished training in
	// the file, so that what follows (Calibrate, Save) can fail without
	// the training being lost: remove it once the model is saved.
	Checkpoint      string
	CheckpointEvery time.Duration

	// Teacher, if set, is distilled into the model (see PruneMLP): the
	// loss of each Spans question mixes the labels, weight 1 − Distill,
	// and the teacher's tags, weight Distill, both distributions softened
	// by DistillTemp (Hinton et al. 2015: the soft term is multiplied by
	// T² so that its gradients keep their scale). DistillHidden weighs
	// the mean squared distance between the final states of the two
	// encoders. The teacher must have the model's questions, tokenizer
	// and width; it runs in inference, int8 if it was loaded so.
	Teacher       *Model
	Distill       float64
	DistillTemp   float64
	DistillHidden float64
}

// DefaultTrainOptions are starting settings for a small encoder.
func DefaultTrainOptions() TrainOptions {
	return TrainOptions{
		Epochs: 3, BatchSize: 16, LR: 1e-4, HeadLR: 1e-3, WeightDecay: 0.01,
		Warmup: 0.1, ClipNorm: 1, Dropout: 0.1, Seed: 1,
	}
}

// Progress describes the training's progress.
type Progress struct {
	Epoch, Step, Steps int
	Loss               float64 // mean loss of the step
	LR                 float64
	Tokens             int // tokens processed since the start
	Elapsed            time.Duration
}

// encoded is a tokenized example and its targets, one per question (nil if
// the label is missing). In a model with Spans questions, ids are the
// text's tokens without the template, and tags their BIO tags for each
// Spans question (see spanWindows).
type encoded struct {
	ids     []int32
	targets [][]float64
	tags    [][]int8
	spans   [][]goldSpan
}

func (m *Model) encode(examples []dataset.Example) ([]encoded, error) {
	out := make([]encoded, len(examples))
	withSpans := m.hasSpans()
	for i, e := range examples {
		var offs []tokenizer.Offset
		if withSpans {
			if e.Context != "" {
				return nil, fmt.Errorf("indecis: example %d: a model with Spans questions reads no context", i)
			}
			out[i].ids, offs = m.tok.AppendOffsets(nil, nil, e.Text)
			out[i].tags = make([][]int8, len(m.schema))
			out[i].spans = make([][]goldSpan, len(m.schema))
		} else {
			ids, err := m.tokenize(e.Context, e.Text)
			if err != nil {
				return nil, fmt.Errorf("indecis: example %d: %w", i, err)
			}
			out[i].ids = ids
		}
		out[i].targets = make([][]float64, len(m.schema))
		for name := range e.Labels {
			if m.schema.Index(name) < 0 {
				return nil, fmt.Errorf("indecis: example %d: question %q absent from schema", i, name)
			}
		}
		for qi, q := range m.schema {
			if q.Kind == Spans {
				spans, ok, err := q.spans(e.Labels[q.Name], e.Text)
				if err != nil {
					return nil, fmt.Errorf("indecis: example %d: %w", i, err)
				}
				if ok {
					out[i].spans[qi] = spans
					out[i].tags[qi] = tagTokens(e.Text, offs, spans)
				}
				continue
			}
			t, ok, err := q.target(e.Labels[q.Name])
			if err != nil {
				return nil, fmt.Errorf("indecis: example %d: %w", i, err)
			}
			if ok {
				out[i].targets[qi] = t
			}
		}
	}
	return out, nil
}

// Fit fine-tunes the whole model, encoder included, on the examples.
func (m *Model) Fit(ctx context.Context, examples []dataset.Example, opts TrainOptions) error {
	if opts.BatchSize <= 0 || opts.Epochs <= 0 {
		return fmt.Errorf("indecis: BatchSize and Epochs must be positive")
	}
	if opts.Teacher != nil {
		if err := m.checkTeacher(opts.Teacher); err != nil {
			return err
		}
	}
	data, err := m.encode(examples)
	if err != nil {
		return err
	}
	if len(data) == 0 {
		return fmt.Errorf("indecis: no examples")
	}
	m.recordPriors(data)
	if m.hasSpans() {
		data = m.spanWindows(data)
	}

	H := m.enc.Cfg.Hidden
	// Training modifies the weights: the embedding table must be in
	// float32, and the weights packed for inference are rebuilt after
	// each step (Progress can evaluate the model along the way).
	m.enc.Materialize()
	defer m.enc.Invalidate()
	m.embedCache.clear() // the embeddings are about to change
	grads := m.enc.EnableGrad()
	var encDense []optim.Dense
	for _, p := range m.enc.Params() {
		if p == m.enc.Emb {
			continue
		}
		encDense = append(encDense, optim.Dense{W: p.W, G: p.G, Decay: len(p.Shape) == 2})
	}
	encSparse := []optim.Sparse{{W: m.enc.Emb.W, Width: H, Rows: grads.Emb.Rows}}
	var headDense []optim.Dense
	for _, h := range m.heads {
		h.enableGrad()
		headDense = append(headDense, optim.Dense{W: h.w, G: h.gw, Decay: true}, optim.Dense{W: h.b, G: h.gb})
	}
	encOpt := optim.New(optim.Config{LR: opts.LR, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: opts.WeightDecay})
	headOpt := optim.New(optim.Config{LR: opts.HeadLR, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: opts.WeightDecay})

	src := newCountedSource(opts.Seed)
	rng := rand.New(src)
	stepsPerEpoch := (len(data) + opts.BatchSize - 1) / opts.BatchSize
	total := stepsPerEpoch * opts.Epochs
	warmup := int(math.Round(opts.Warmup * float64(total)))
	schedule := func(step int) float64 {
		if step < warmup {
			return float64(step+1) / float64(warmup+1)
		}
		return max(0, float64(total-step)/float64(max(1, total-warmup)))
	}

	start := time.Now()
	step, tokens := 0, 0
	var resumed *checkpoint
	fingerprint := ""
	if opts.Checkpoint != "" {
		fingerprint = m.fingerprint(data, opts)
		if resumed, err = readCheckpoint(opts.Checkpoint); err != nil {
			return err
		}
	}
	if resumed != nil {
		if resumed.Fingerprint != fingerprint {
			return fmt.Errorf("indecis: checkpoint %s was taken with other examples, options or model: remove it to start over", opts.Checkpoint)
		}
		if err := m.restore(resumed); err != nil {
			return err
		}
		encOpt.Restore(resumed.enc)
		headOpt.Restore(resumed.head)
		step, tokens, start = resumed.Step, resumed.Tokens, start.Add(-resumed.Elapsed)
		if err := src.skip(resumed.EpochDraws); err != nil {
			return err
		}
		m.enc.Invalidate()
	}
	epochDraws := uint64(0)
	save := func(epoch, batch int) error {
		enc, head := encOpt.State(), headOpt.State()
		return writeCheckpoint(opts.Checkpoint, &checkpoint{
			Fingerprint: fingerprint, Epoch: epoch, Batch: batch, Step: step, Tokens: tokens,
			EpochDraws: epochDraws, Draws: src.n, Elapsed: time.Since(start),
			EncStep: enc.Step, HeadStep: head.Step,
			weights: m.trainWeights(), enc: enc, head: head,
		})
	}
	saved := time.Now()
	firstEpoch := 0
	if resumed != nil {
		firstEpoch = resumed.Epoch
	}
	for epoch := firstEpoch; epoch < opts.Epochs; epoch++ {
		epochDraws = src.n
		epochBatches := batches(data, opts.BatchSize, rng)
		first := 0
		if resumed != nil && epoch == resumed.Epoch {
			// The batches of the epoch are built again as they were, then
			// the generator is brought where the next step expects it.
			first = resumed.Batch
			if err := src.skip(resumed.Draws); err != nil {
				return err
			}
		}
		for bi := first; bi < len(epochBatches); bi++ {
			batch := epochBatches[bi]
			if err := ctx.Err(); err != nil {
				if opts.Checkpoint == "" {
					return err
				}
				if serr := save(epoch, bi); serr != nil {
					return errors.Join(err, serr)
				}
				return fmt.Errorf("%w in %s at step %d/%d (%w)", ErrInterrupted, opts.Checkpoint, step, total, err)
			}
			loss, n, err := m.trainStep(batch, grads, opts, rng)
			if err != nil {
				return err
			}
			tokens += n
			all := append(append([]optim.Dense(nil), encDense...), headDense...)
			if opts.ClipNorm > 0 {
				optim.ClipGradNorm(opts.ClipNorm, all, encSparse)
			}
			f := schedule(step)
			encOpt.Step(opts.LR*f, encDense, encSparse)
			headOpt.Step(opts.HeadLR*f, headDense, nil)
			m.enc.Invalidate()
			m.enc.ZeroGrad(grads)
			for _, h := range m.heads {
				h.zeroGrad()
			}
			step++
			if opts.Progress != nil {
				opts.Progress(Progress{Epoch: epoch, Step: step, Steps: total, Loss: loss, LR: opts.LR * f, Tokens: tokens, Elapsed: time.Since(start)})
			}
			// The last step is saved once, below.
			if opts.Checkpoint != "" && opts.CheckpointEvery > 0 && step < total && time.Since(saved) >= opts.CheckpointEvery {
				if err := save(epoch, bi+1); err != nil {
					return err
				}
				saved = time.Now()
			}
		}
	}
	m.info.Steps += step
	// A training resumed from its end has nothing to write again.
	if opts.Checkpoint != "" && (resumed == nil || resumed.Epoch < opts.Epochs) {
		epochDraws = src.n
		if err := save(opts.Epochs, 0); err != nil {
			return err
		}
	}
	return nil
}

// batches shuffles the examples then groups neighboring lengths: windows of
// 50 batches are sorted by length before being split. Padding decreases
// without batches becoming predictable.
func batches(data []encoded, size int, rng *rand.Rand) [][]*encoded {
	idx := rng.Perm(len(data))
	window := size * 50
	var out [][]*encoded
	for w := 0; w < len(idx); w += window {
		chunk := idx[w:min(w+window, len(idx))]
		sort.SliceStable(chunk, func(a, b int) bool { return len(data[chunk[a]].ids) < len(data[chunk[b]].ids) })
		for s := 0; s < len(chunk); s += size {
			var b []*encoded
			for _, i := range chunk[s:min(s+size, len(chunk))] {
				b = append(b, &data[i])
			}
			out = append(out, b)
		}
	}
	rng.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}

// trainStep computes the loss of a batch and accumulates all the
// gradients. Each question's loss is averaged over the examples that
// label it, then the questions are summed.
func (m *Model) trainStep(batch []*encoded, grads *modernbert.Grads, opts TrainOptions, rng *rand.Rand) (float64, int, error) {
	H := m.enc.Cfg.Hidden
	dropout := opts.Dropout
	seqs := make([][]int32, len(batch))
	tokens := 0
	for i, e := range batch {
		seqs[i] = e.ids
		tokens += len(e.ids)
	}
	tc, err := teach(opts, seqs)
	if err != nil {
		return 0, 0, err
	}
	b := modernbert.NewBatch(seqs, m.enc.Cfg.PadID)
	s, err := m.enc.Forward(b)
	if err != nil {
		panic(err) // the ids come from the model's tokenizer
	}
	pooled := m.enc.Pool(s.Hidden, b)

	// Inverted dropout on the pooled vector.
	mask := make([]float32, len(pooled))
	keep := float32(1 / (1 - dropout))
	for i := range mask {
		if dropout <= 0 || rng.Float64() >= dropout {
			mask[i] = 1
			if dropout > 0 {
				mask[i] = keep
			}
		}
	}
	x := make([]float32, len(pooled))
	for i := range x {
		x[i] = pooled[i] * mask[i]
	}

	counts := make([]int, len(m.heads))
	for _, e := range batch {
		for qi, t := range e.targets {
			if t != nil {
				counts[qi]++
			}
		}
	}
	dx := make([]float32, len(pooled))
	var loss float64
	for i, e := range batch {
		xi := x[i*H : (i+1)*H]
		for qi, h := range m.heads {
			t := e.targets[qi]
			if t == nil || h.q.Kind == Spans {
				continue
			}
			l, dz := h.lossGrad(h.logits(xi), t)
			scale := 1 / float64(counts[qi])
			loss += l * scale
			for k := range dz {
				dz[k] *= scale
			}
			h.backward(xi, dz, dx[i*H:(i+1)*H])
		}
	}
	for i := range dx {
		dx[i] *= mask[i]
	}
	dHidden := m.enc.PoolBackward(dx, b)
	if m.hasSpans() {
		loss += m.spanLossGrad(batch, s.Hidden, dHidden, b.T, dropout, rng, tc)
	}
	if tc != nil {
		loss += m.hiddenLossGrad(batch, s.Hidden, dHidden, b.T, tc, opts.DistillHidden)
	}
	m.enc.Backward(s, dHidden, grads)
	s.Release()
	return loss, tokens, nil
}

func (m *Model) recordPriors(data []encoded) {
	m.info.TrainPrior = map[string]float64{}
	for qi, q := range m.schema {
		if q.Kind != Noul {
			continue
		}
		var sum float64
		n := 0
		for _, e := range data {
			if t := e.targets[qi]; t != nil {
				sum += t[0]
				n++
			}
		}
		if n > 0 {
			m.info.TrainPrior[q.Name] = sum / float64(n)
		}
	}
}

// Calibrate tunes each question's temperature on examples distinct from
// those used in training, by minimizing the negative log-likelihood.
// Returns the temperatures used.
//
// A question whose calibration examples are all perfectly classified keeps
// its temperature: these examples say nothing about the model's error,
// only that they are too easy.
func (m *Model) Calibrate(ctx context.Context, examples []dataset.Example) (map[string]float64, error) {
	data, err := m.encode(examples)
	if err != nil {
		return nil, err
	}
	res, err := m.infer(ctx, examplesToInputs(examples), 32)
	if err != nil {
		return nil, err
	}
	for qi, h := range m.heads {
		if h.q.Kind == Spans {
			m.calibrateSpans(qi, data, res)
			continue
		}
		var zs, ts [][]float64
		for i, e := range data {
			if e.targets[qi] != nil {
				zs = append(zs, res[i].pooled[qi])
				ts = append(ts, e.targets[qi])
			}
		}
		if len(zs) == 0 {
			continue
		}
		nll := func(T float64) float64 {
			var sum float64
			scaled := make([]float64, 0, 8)
			for i, z := range zs {
				scaled = scaled[:0]
				for _, v := range z {
					scaled = append(scaled, v/T)
				}
				l, _ := h.lossGrad(scaled, ts[i])
				sum += l
			}
			return sum / float64(len(zs))
		}
		if separable(h, zs, ts) {
			// Perfectly separated data: the likelihood keeps decreasing
			// down to T -> 0, and "calibrating" would make the model
			// arbitrarily sure of itself. The temperature stays unchanged.
			continue
		}
		m.temps[qi] = goldenLog(nll, 0.05, 20)
	}
	return m.Temperatures(), nil
}

// separable indicates whether all answers are correct and the loss only
// decreases by making the model sharper: no example pulls the temperature
// up.
func separable(h *head, zs, ts [][]float64) bool {
	for i, z := range zs {
		a := h.answer(z, 1)
		t := ts[i]
		switch h.q.Kind {
		case Noul:
			if (a.P >= 0.5) != (t[0] >= 0.5) || (t[0] > 0 && t[0] < 1) {
				return false
			}
		case Choice:
			if t[indexOf(h.q.Options, a.Choice)] != maxOf(t) || maxOf(t) < 1 {
				return false
			}
		case Score:
			if a.Choice != h.q.Options[int(t[0])] {
				return false
			}
		}
	}
	return true
}

// goldenLog minimizes f over [lo, hi] by golden section search on log(T).
func goldenLog(f func(float64) float64, lo, hi float64) float64 {
	a, b := math.Log(lo), math.Log(hi)
	const phi = 0.6180339887498949
	c, d := b-phi*(b-a), a+phi*(b-a)
	fc, fd := f(math.Exp(c)), f(math.Exp(d))
	for i := 0; i < 60; i++ {
		if fc < fd {
			b, d, fd = d, c, fc
			c = b - phi*(b-a)
			fc = f(math.Exp(c))
		} else {
			a, c, fc = c, d, fd
			d = a + phi*(b-a)
			fd = f(math.Exp(d))
		}
	}
	return math.Exp((a + b) / 2)
}

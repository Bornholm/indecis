package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/bornholm/indecis"
	"github.com/bornholm/indecis/dataset"
)

func runTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	backbone := fs.String("backbone", "", "backbone in transformers format (config.json, model.safetensors, tokenizer.json)")
	schemaPath := fs.String("schema", "", "schema: JSON list of questions (see the guide)")
	trainGlobs := fs.String("train", "", "training examples (JSONL, comma-separated patterns)")
	calibGlobs := fs.String("calib", "", "calibration examples (default: 5% of training)")
	testGlobs := fs.String("test", "", "test examples (default: 10% of training, by family)")
	holdout := fs.Float64("holdout", 0.1, "fraction held out for test without -test")
	holdoutBy := fs.String("holdout-by", "example", "set aside by example, or by family (whole families: measures generalization to families never seen)")
	out := fs.String("out", "", "directory of the trained model")
	open := fs.Bool("open", false, "train embeddings for options given at inference (ChooseNearest, DecideOpen) rather than fixed heads")
	search := fs.Bool("search", false, "fine-tune embeddings for search on (query, document) pairs (no schema; see indecis.SearchPair)")
	pairs := fs.Bool("pairs", false, "read (context, text) pairs")
	maxLen := fs.Int("max-len", 256, "maximum tokens read per example")
	def := indecis.DefaultTrainOptions()
	epochs := fs.Int("epochs", def.Epochs, "epochs")
	batch := fs.Int("batch", def.BatchSize, "examples per batch")
	lr := fs.Float64("lr", def.LR, "encoder learning rate (default in -open mode: 2e-5)")
	headLR := fs.Float64("head-lr", def.HeadLR, "learning rate of the heads")
	seed := fs.Int64("seed", def.Seed, "seed")
	threads := fs.Int("threads", 0, "cores (0: all)")
	int8Emb := fs.Bool("int8-embeddings", false, "write the embeddings table in int8 (twice as small)")
	teacher := fs.String("teacher", "", "-search: embedding model to distill (same tokenizer and width), run in int8")
	distill := fs.Float64("distill", 0, "-search with -teacher: weight of the teacher's similarity distributions (KL), the contrastive loss weighing 1 − distill")
	distillTemp := fs.Float64("distill-temp", 1, "-search with -teacher: temperature of the similarity distributions")
	distillHidden := fs.Float64("distill-hidden", 0, "-search with -teacher: weight of the alignment 1 − cos(model, teacher)")
	checkpoint := fs.String("checkpoint", "", "file where the state of the training is saved every -checkpoint-every and on interruption (Ctrl-C, SIGTERM); the same command resumes from it, and it is removed once the model is written")
	checkpointEvery := fs.Duration("checkpoint-every", 10*time.Minute, "with -checkpoint: time between two saves (0: only on interruption)")
	fs.Parse(args)
	if *search {
		if err := required(fs, "backbone", "train", "out"); err != nil {
			return err
		}
		searchLR := 2e-5 // the backbone embeddings are already good: we fine-tune them
		var ignored []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "lr":
				searchLR = *lr
			case "backbone", "train", "out", "search", "max-len", "threads", "batch", "epochs", "seed", "int8-embeddings",
				"teacher", "distill", "distill-temp", "distill-hidden":
			default:
				ignored = append(ignored, "-"+f.Name)
			}
		})
		if len(ignored) > 0 {
			return fmt.Errorf("train -search does not use %s", strings.Join(ignored, ", "))
		}
		tempSet := false
		fs.Visit(func(f *flag.Flag) { tempSet = tempSet || f.Name == "distill-temp" })
		if *teacher == "" && (*distill != 0 || *distillHidden != 0 || tempSet) {
			return fmt.Errorf("train -search: -distill, -distill-temp and -distill-hidden require -teacher")
		}
		if !(*distillTemp > 0) { // NaN fails too
			return fmt.Errorf("train -search: -distill-temp must be positive")
		}
		if !(*distill >= 0 && *distill <= 1 && *distillHidden >= 0) {
			return fmt.Errorf("train -search: -distill must lie in [0, 1] and -distill-hidden be non-negative")
		}
		if *teacher != "" && *distill == 0 && *distillHidden == 0 {
			return fmt.Errorf("train -search: -teacher needs -distill or -distill-hidden, otherwise the teacher teaches nothing")
		}
		dist := searchDistill{teacher: *teacher, weight: *distill, temp: *distillTemp, hidden: *distillHidden}
		return trainSearch(*backbone, *trainGlobs, *out, *maxLen, *threads, *batch, *epochs, searchLR, *seed, *int8Emb, dist)
	}
	var distillFlags []string
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "teacher", "distill", "distill-temp", "distill-hidden":
			distillFlags = append(distillFlags, "-"+f.Name)
		}
	})
	if len(distillFlags) > 0 {
		return fmt.Errorf("train: %s require -search", strings.Join(distillFlags, ", "))
	}
	if err := required(fs, "backbone", "schema", "train", "out"); err != nil {
		return err
	}
	if *checkpoint != "" && *open {
		return fmt.Errorf("train -open does not use -checkpoint")
	}
	if *checkpoint == "" {
		everySet := false
		fs.Visit(func(f *flag.Flag) { everySet = everySet || f.Name == "checkpoint-every" })
		if everySet {
			return fmt.Errorf("train: -checkpoint-every requires -checkpoint")
		}
	}
	// With -checkpoint, an interruption saves the state before leaving;
	// without it, it ends the command at once, as before.
	ctx := context.Background()
	if *checkpoint != "" {
		var stop context.CancelFunc
		ctx, stop = signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
		defer stop()
		// The first signal asks to save and leave; a second one, during a
		// long save, ends the command as it would without -checkpoint.
		go func() {
			<-ctx.Done()
			stop()
		}()
	}
	sf, err := readSchema(*schemaPath)
	if err != nil {
		return err
	}
	all, err := readExamples(*trainGlobs)
	if err != nil {
		return err
	}
	trainEx, test := all, []dataset.Example(nil)
	if *testGlobs != "" {
		if test, err = readExamples(*testGlobs); err != nil {
			return err
		}
	} else if *holdout > 0 {
		trainEx, test = holdOut(all, *holdout, uint64(*seed), *holdoutBy)
	}
	var calib []dataset.Example
	if *calibGlobs != "" {
		if calib, err = readExamples(*calibGlobs); err != nil {
			return err
		}
	} else if !*open {
		trainEx, calib = holdOut(trainEx, 0.05, uint64(*seed)+1, *holdoutBy)
	}
	log.Printf("%d training examples, %d calibration, %d test", len(trainEx), len(calib), len(test))

	opts := []indecis.Option{indecis.WithMaxLen(*maxLen), indecis.WithThreads(*threads)}
	if *pairs {
		opts = append(opts, indecis.WithPairs())
	}
	m, err := indecis.New(*backbone, sf.schema, *seed, opts...)
	if err != nil {
		return err
	}
	to := indecis.DefaultTrainOptions()
	to.Epochs, to.BatchSize, to.HeadLR, to.Seed = *epochs, *batch, *headLR, *seed
	to.LR = *lr
	lrSet := false
	fs.Visit(func(f *flag.Flag) { lrSet = lrSet || f.Name == "lr" })
	if *open && !lrSet {
		to.LR = 2e-5 // the backbone embeddings are already good: we fine-tune them
	}
	to.Checkpoint, to.CheckpointEvery = *checkpoint, *checkpointEvery
	if *checkpoint != "" {
		if _, err := os.Stat(*checkpoint); err == nil {
			log.Printf("resuming from %s", *checkpoint)
		}
	}
	start := time.Now()
	to.Progress = func(p indecis.Progress) {
		if p.Step%50 == 0 || p.Step == p.Steps {
			log.Printf("step %d/%d  loss %.4f  %.0f tokens/s  %s", p.Step, p.Steps, p.Loss,
				float64(p.Tokens)/p.Elapsed.Seconds(), p.Elapsed.Round(time.Second))
		}
	}
	if *open {
		batches := indecis.ChoiceBatches(trainEx, sf.open(), *batch, *seed)
		if len(batches) == 0 {
			return fmt.Errorf("no labeled example for the schema questions")
		}
		log.Printf("open mode: %d batches", len(batches))
		if err := m.FitEmbeddings(ctx, batches, to); err != nil {
			return err
		}
	} else {
		if err := m.Fit(ctx, trainEx, to); err != nil {
			if errors.Is(err, indecis.ErrInterrupted) {
				return fmt.Errorf("%w: run the same command to resume", err)
			}
			return err
		}
		if len(calib) > 0 {
			temps, err := m.Calibrate(ctx, calib)
			if err != nil {
				return err
			}
			log.Printf("temperatures: %v", temps)
		}
	}
	log.Printf("training: %s", time.Since(start).Round(time.Second))
	if *int8Emb {
		indecis.WithInt8Embeddings()(m)
	}
	if err := m.Save(*out); err != nil {
		return err
	}
	log.Printf("model written to %s", *out)
	// The state has served once the model is written: failing to remove
	// it takes nothing from the model.
	if *checkpoint != "" {
		if err := os.Remove(*checkpoint); err != nil && !errors.Is(err, os.ErrNotExist) {
			log.Printf("the state was not removed: %v", err)
		}
	}
	if len(test) > 0 {
		return report(ctx, m, sf, test, *open)
	}
	return nil
}

// report prints the measurements of a model on labeled examples: by
// its heads, or in open mode by the schema options.
func report(ctx context.Context, m *indecis.Model, sf *schemaFile, ex []dataset.Example, open bool) error {
	if !open {
		metrics, err := m.Evaluate(ctx, ex)
		if err != nil {
			return err
		}
		for _, mt := range metrics {
			fmt.Println(mt)
		}
		return nil
	}
	for _, q := range sf.open() {
		var texts []string
		var gold []int
		for _, e := range ex {
			if v, ok := e.Labels[q.Name]; ok {
				if j := q.OptionIndex(v); j >= 0 {
					texts = append(texts, e.Text)
					gold = append(gold, j)
				}
			}
		}
		if len(texts) == 0 {
			continue
		}
		d, err := m.DecideOpen(ctx, []indecis.OpenQuestion{q}, texts...)
		if err != nil {
			return err
		}
		correct := 0
		for i, dec := range d {
			a := dec[q.Name]
			var got string
			switch q.Kind {
			case indecis.Noul:
				got = map[bool]string{true: q.Options[0].Name, false: q.Options[1].Name}[a.P >= 0.5]
			default:
				got = a.Choice
			}
			if got == q.Options[gold[i]].Name {
				correct++
			}
		}
		fmt.Printf("%-14s n=%-5d options=%-3d acc=%.1f%%\n", q.Name, len(texts), len(q.Options), 100*float64(correct)/float64(len(texts)))
	}
	return nil
}

// holdOut sets aside a fraction of the examples, by family or example
// by example (Family cleared: HoldOut then splits on the text).
func holdOut(ex []dataset.Example, fraction float64, seed uint64, by string) (kept, held []dataset.Example) {
	if by != "family" {
		keyed := make([]dataset.Example, len(ex))
		for i, e := range ex {
			e.Family = ""
			keyed[i] = e
		}
		ex = keyed
	}
	return dataset.HoldOut(ex, fraction, seed)
}

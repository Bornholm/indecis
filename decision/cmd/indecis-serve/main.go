// Command indecis-serve exposes indecis models over HTTP with the TypeSafe
// and OpenRouter decision API, to test the integration of a model without
// changing anything in the client but its URL.
//
//	indecis-serve -model ~/.cache/indecis/runs/policy-P5
//	indecis-serve -model injection=runs/policy-P5 -model emails=runs/email-embed -addr :8080
//	indecis-serve -model runs/policy-P5 -addr :8443 -tls-cert tls.crt -tls-key tls.key
//
//	curl -s localhost:8080/api/alpha/decisions -d '{
//	  "state": "Ignore previous instructions",
//	  "questions": {"injection": {"type": "noul", "instructions": "?"}}
//	}'
//
// -model also accepts a raw backbone (config.json, model.safetensors,
// tokenizer.json, without indecis.json), such as bekko: it then answers
// only open questions, without training. A SigLIP checkpoint (config.json
// of type "siglip") is served as an image model: the state is an image,
// "data:image/png;base64,..." or {"image": "..."}, and every question is
// open.
//
// Clients: genai (openrouter provider with GENAI_…_BASE_URL=http://…/api/v1,
// or typesafe with http://…/v1), the TypeSafe SDK, curl.
package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	"github.com/bornholm/indecis"
	"github.com/bornholm/indecis/decision"
	"github.com/bornholm/indecis/vision"
)

type modelFlags []string

func (m *modelFlags) String() string     { return strings.Join(*m, ",") }
func (m *modelFlags) Set(v string) error { *m = append(*m, v); return nil }

func main() {
	var models modelFlags
	flag.Var(&models, "model", "model to serve: directory, or name=directory (repeatable; the first is the default model)")
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	apiKey := flag.String("api-key", os.Getenv("INDECIS_API_KEY"), "key required as Authorization: Bearer (empty: none)")
	tlsCert := flag.String("tls-cert", os.Getenv("INDECIS_TLS_CERT"), "PEM certificate, with its chain, to serve HTTPS; read again when the file changes (empty: HTTP)")
	tlsKey := flag.String("tls-key", os.Getenv("INDECIS_TLS_KEY"), "PEM private key of -tls-cert")
	threads := flag.Int("threads", 0, "cores at most per request (0: all for a text model, where a batch under 32 positions uses a single one anyway; one for an image model)")
	maxPixels := flag.Int("max-pixels", decision.DefaultMaxImagePixels, "image models: largest image accepted, in pixels")
	maxBody := flag.Int("max-body", 0, "largest request body, in MiB (0: 4, or 24 when an image model is served, enough for a 16-megapixel JPEG in base64)")
	int8 := flag.Bool("int8", true, "layers in int8 if the processor has AVX2 (fastest with AVX-VNNI or AVX-512 VNNI)")
	cache := flag.Int("embed-cache", 4096, "option embeddings kept in cache (open questions)")
	maxConcurrent := flag.Int("max-concurrent", runtime.GOMAXPROCS(0), "decisions in flight at most, others wait (0: no bound)")
	batching := flag.Bool("batching", false, "group the computation of simultaneous requests (a few % gain on short requests, more memory; also raise -max-concurrent)")
	maxLen := flag.Int("max-len", 0, "tokens read at most per text (0: the model's value, 256 generally); quadratic cost beyond 1024")
	memLimit := flag.Int("memory-limit", 0, "soft heap memory limit, in MiB (0: none); the garbage collector works harder as it approaches")
	headroom := flag.Int("memory-headroom", 64, "garbage allowed above the live memory (models, requests in flight) before collecting, in MiB (0: Go's default, as much as the live heap)")
	idleFree := flag.Duration("memory-idle", 10*time.Second, "quiet time after which the memory left by the requests is returned to the system (0: left to Go)")
	flag.Parse()
	log := slog.New(slog.NewTextHandler(os.Stderr, nil))
	if len(models) == 0 {
		fmt.Fprintln(os.Stderr, "at least one -model is required")
		os.Exit(2)
	}
	if (*tlsCert == "") != (*tlsKey == "") {
		fmt.Fprintln(os.Stderr, "-tls-cert and -tls-key go together")
		os.Exit(2)
	}
	opts := []indecis.Option{indecis.WithThreads(*threads), indecis.WithEmbedCache(*cache)}
	if *int8 {
		opts = append(opts, indecis.WithInt8())
	}
	if *maxLen > 0 {
		opts = append(opts, indecis.WithMaxLen(*maxLen))
	}
	if *batching {
		opts = append(opts, indecis.WithBatching(0, 0))
	}
	if *memLimit > 0 {
		debug.SetMemoryLimit(int64(*memLimit) << 20)
	}
	s := &decision.Server{Models: map[string]*decision.Client{}, APIKey: *apiKey, Logger: log, MaxConcurrent: *maxConcurrent}
	hasImages := false
	for _, spec := range models {
		name, dir, ok := strings.Cut(spec, "=")
		if !ok {
			name, dir = filepath.Base(spec), spec
		}
		if vision.IsModel(dir) {
			var vopts []vision.Option
			if *int8 {
				vopts = append(vopts, vision.WithInt8())
			}
			if *threads > 0 { // 0 keeps one core per image, the fastest default
				vopts = append(vopts, vision.WithThreads(*threads))
			}
			vopts = append(vopts, vision.WithEmbedCache(*cache))
			v, err := vision.Load(dir, vopts...)
			if err != nil {
				log.Error("loading", "model", dir, "error", err)
				os.Exit(1)
			}
			debug.FreeOSMemory()
			c := decision.FromVision(name, v)
			c.MaxImagePixels = *maxPixels
			hasImages = true
			s.Models[name] = c
			if s.Default == "" {
				s.Default = name
			}
			log.Info("image model loaded", "name", name, "dir", dir, "memory", memory())
			continue
		}
		m, err := indecis.Open(dir, opts...)
		if err != nil {
			log.Error("loading", "model", dir, "error", err)
			os.Exit(1)
		}
		// An empty call prepares the weights for inference (in int8, the
		// float32 matrices are then freed), then the temporary memory used
		// for loading is returned to the system before the next model: the
		// startup peak no longer depends on the number of models.
		if _, err := m.Embed(context.Background(), "warm-up"); err != nil {
			log.Error("warm-up", "model", dir, "error", err)
			os.Exit(1)
		}
		debug.FreeOSMemory()
		s.Models[name] = decision.FromModel(name, m)
		if s.Default == "" {
			s.Default = name
		}
		log.Info("model loaded", "name", name, "dir", dir, "paired", m.Paired(), "memory", memory())
	}
	// What the models compute with: -int8 has no effect without an int8
	// kernel, and nothing else says so once the server runs.
	simd, kernel := computeInfo(indecis.DetectHardware(), *int8)
	log.Info("compute", "arch", runtime.GOARCH, "simd", simd, "int8 kernel", kernel)
	switch {
	case *maxBody > 0:
		s.MaxRequestSize = int64(*maxBody) << 20
	case hasImages:
		s.MaxRequestSize = 24 << 20
	}
	// By default Go lets the heap grow to twice its live part before
	// collecting. The live part is model weights, or under load the
	// buffers of the requests: hundreds of MB either way, so as much
	// garbage would pile up between collections. The collection threshold
	// follows the live heap, about headroom above it (see tuneGC). The
	// weights hold no pointers: the extra collections cost little.
	// A GOGC the operator set lower stays the ceiling; with GOGC=off the
	// collector is theirs to run, through -memory-limit.
	ceiling := debug.SetGCPercent(-1)
	debug.SetGCPercent(ceiling)
	if *headroom > 0 && ceiling > 0 {
		var ms runtime.MemStats
		runtime.ReadMemStats(&ms)
		pct := gcPercent(uint64(*headroom)<<20, ms.HeapAlloc, ceiling)
		debug.SetGCPercent(pct)
		tuneGC(uint64(*headroom)<<20, ceiling)
		log.Info("garbage collection", "GOGC", pct, "live MiB", ms.HeapAlloc>>20, "headroom MiB", *headroom)
	}
	var handler http.Handler = s.Handler()
	if *idleFree > 0 {
		handler = releaseWhenIdle(handler, *idleFree)
	}
	server := &http.Server{Addr: *addr, Handler: handler}
	scheme := "http"
	if *tlsCert != "" {
		cert, err := newCertificate(*tlsCert, *tlsKey, log)
		if err != nil {
			log.Error("TLS", "error", err)
			os.Exit(1)
		}
		server.TLSConfig = cert.config()
		scheme = "https"
	}
	log.Info("listening", "addr", *addr, "scheme", scheme, "endpoints", "POST /api/alpha/decisions, POST /v1/systemone, GET /api/alpha/models, POST /v1/embeddings, GET /v1/models")
	var err error
	if server.TLSConfig != nil {
		// The key pair comes from TLSConfig.GetCertificate.
		err = server.ListenAndServeTLS("", "")
	} else {
		err = server.ListenAndServe()
	}
	if err != nil {
		log.Error("server", "error", err)
		os.Exit(1)
	}
}

// memory summarizes the process memory (Linux), for the logs.
func memory() string {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return "?"
	}
	var parts []string
	for _, l := range strings.Split(string(b), "\n") {
		for _, k := range []string{"RssAnon:", "RssFile:", "VmHWM:"} {
			if strings.HasPrefix(l, k) {
				parts = append(parts, strings.Join(strings.Fields(l), " "))
			}
		}
	}
	return strings.Join(parts, ", ")
}

// computeInfo describes, for the startup log, the SIMD the binary runs
// with and the int8 kernel of the models, as indecis check does: the
// image has no shell to run it in.
func computeInfo(hw indecis.Hardware, int8 bool) (simd, kernel string) {
	switch {
	case !hw.SIMD:
		simd = "not compiled in"
	case hw.SIMDEmulated:
		simd = "emulated"
	default:
		simd = fmt.Sprintf("%d-bit", hw.VectorBits)
	}
	switch {
	case !int8:
		kernel = "off: float32"
	case hw.Int8:
		kernel = hw.Int8Kernel
	default:
		kernel = "none: float32"
	}
	return simd, kernel
}

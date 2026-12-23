package modernbert

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const configDims = `"hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 2, "intermediate_size": 6,
	"vocab_size": 17, "local_attention": 4, "hidden_activation": "gelu"`

func TestConfigLayouts(t *testing.T) {
	const (
		every = `, "global_attn_every_n_layers": 3`
		old   = `, "global_rope_theta": 160000.0, "local_rope_theta": 10000.0`
		rope  = `, "rope_parameters": {"full_attention": {"rope_theta": 150000, "rope_type": "default"}, "sliding_attention": {"rope_theta": 500, "rope_type": "default"}}`
		types = `, "layer_types": ["full_attention", "sliding_attention", "full_attention", "sliding_attention"]`
	)
	for _, c := range []struct {
		name, fields  string
		global, local float64
		every         int
		err           string
	}{
		{name: "transformers 4", fields: every + old, global: 160000, local: 10000, every: 3},
		{name: "transformers 5", fields: rope + types, global: 150000, local: 500, every: 2},
		{name: "new fields win", fields: every + old + rope + types, global: 150000, local: 500, every: 2},
		{name: "null fields", fields: every + old + `, "rope_parameters": null, "layer_types": null`, global: 160000, local: 10000, every: 3},
		{name: "rope_parameters without theta", fields: every + old + `, "rope_parameters": {"full_attention": {"rope_type": "default"}}`, global: 160000, local: 10000, every: 3},
		{name: "one global layer", fields: old + `, "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"]`, global: 160000, local: 10000, every: 4},
		{name: "no theta", fields: every, err: "RoPE bases"},
		{name: "one theta", fields: every + `, "global_rope_theta": 160000`, err: "RoPE bases"},
		{name: "scaled rope", fields: every + `, "rope_parameters": {"full_attention": {"rope_theta": 1, "rope_type": "yarn"}}`, err: `"yarn"`},
		{name: "irregular layers", fields: old + `, "layer_types": ["full_attention", "sliding_attention", "full_attention", "full_attention"]`, err: "layer 3"},
		{name: "local first layer", fields: old + `, "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"]`, err: "layer 0"},
		{name: "wrong count", fields: old + `, "layer_types": ["full_attention"]`, err: "1 layer_types for 4 layers"},
	} {
		t.Run(c.name, func(t *testing.T) {
			var cfg Config
			err := json.Unmarshal([]byte("{"+configDims+c.fields+"}"), &cfg)
			if err == nil {
				err = cfg.validate()
			}
			if c.err != "" {
				if err == nil || !strings.Contains(err.Error(), c.err) {
					t.Fatalf("error %v, expected %q", err, c.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if cfg.GlobalTheta != c.global || cfg.LocalTheta != c.local || cfg.GlobalEvery != c.every || cfg.Hidden != 8 {
				t.Fatalf("got %+v", cfg)
			}
		})
	}
}

func TestReadPooling(t *testing.T) {
	for _, c := range []struct{ json, want string }{
		{`{"pooling_mode_cls_token": true, "pooling_mode_mean_tokens": false}`, "cls"},
		{`{"pooling_mode_cls_token": false, "pooling_mode_mean_tokens": true}`, "mean"},
		{`{"embedding_dimension": 8, "pooling_mode": "cls", "include_prompt": true}`, "cls"},
		{`{"pooling_mode": "mean"}`, "mean"},
		{`{"pooling_mode": ["cls"]}`, "cls"},
		{`{"pooling_mode": "cls", "pooling_mode_mean_tokens": true}`, "cls"},
		{`{"pooling_mode": ["cls", "mean"]}`, ""},
		{`{"pooling_mode": "lasttoken"}`, ""},
		{`{"pooling_mode_mean_sqrt_len_tokens": true}`, ""},
		{`{"pooling_mode_cls_token": true, "pooling_mode_mean_tokens": true}`, ""},
		{`{}`, ""},
	} {
		dir := t.TempDir()
		if err := os.Mkdir(filepath.Join(dir, "1_Pooling"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "1_Pooling", "config.json"), []byte(c.json), 0o644); err != nil {
			t.Fatal(err)
		}
		var cfg Config
		err := readPooling(dir, &cfg)
		if (err != nil) != (c.want == "") || cfg.Pooling != c.want {
			t.Errorf("%s: pooling %q, error %v, expected %q", c.json, cfg.Pooling, err, c.want)
		}
	}
}

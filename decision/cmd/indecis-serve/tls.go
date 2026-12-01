package main

import (
	"crypto/tls"
	"fmt"
	"log/slog"
	"os"
	"sync"
	"time"
)

// checkInterval bounds how often the key pair files are looked at. A renewed
// certificate is served at most this long after it was written.
const checkInterval = time.Second

// certificate serves a TLS key pair read from two files, and reads them
// again when either changes: a certificate renewed in place, as cert-manager
// does in a mounted Secret, is picked up without a restart. A pair that
// fails to load leaves the previous one in service.
type certificate struct {
	certFile, keyFile string
	log               *slog.Logger
	// now is the clock, replaced in tests.
	now func() time.Time

	mu      sync.Mutex
	current *tls.Certificate
	certMod time.Time
	keyMod  time.Time
	checked time.Time
}

// newCertificate loads the pair once, so that a wrong path or a key that
// does not match stops the server at startup rather than at the first
// handshake.
func newCertificate(certFile, keyFile string, log *slog.Logger) (*certificate, error) {
	c := &certificate{certFile: certFile, keyFile: keyFile, log: log, now: time.Now}
	if err := c.load(); err != nil {
		return nil, err
	}
	c.checked = c.now()
	return c, nil
}

func (c *certificate) load() error {
	certInfo, err := os.Stat(c.certFile)
	if err != nil {
		return fmt.Errorf("TLS certificate: %w", err)
	}
	keyInfo, err := os.Stat(c.keyFile)
	if err != nil {
		return fmt.Errorf("TLS key: %w", err)
	}
	pair, err := tls.LoadX509KeyPair(c.certFile, c.keyFile)
	if err != nil {
		return fmt.Errorf("TLS key pair: %w", err)
	}
	c.current, c.certMod, c.keyMod = &pair, certInfo.ModTime(), keyInfo.ModTime()
	return nil
}

// changed tells whether either file was written since the last load. A file
// that cannot be read counts as unchanged: the pair in service stays.
func (c *certificate) changed() bool {
	certInfo, err := os.Stat(c.certFile)
	if err != nil {
		return false
	}
	keyInfo, err := os.Stat(c.keyFile)
	if err != nil {
		return false
	}
	return !certInfo.ModTime().Equal(c.certMod) || !keyInfo.ModTime().Equal(c.keyMod)
}

// get is tls.Config.GetCertificate. Handshakes share one lock, held for the
// time of a comparison: the files are looked at once per checkInterval at
// most, so neither a burst of connections nor a renewal caught between its
// two files costs a system call, or a warning, per handshake.
func (c *certificate) get(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	if now.Sub(c.checked) < checkInterval {
		return c.current, nil
	}
	c.checked = now
	if c.changed() {
		if err := c.load(); err != nil {
			// The two files are rarely replaced at the same instant: a
			// later check reads the complete pair.
			c.log.Warn("TLS key pair not reloaded, the previous one stays in service", "error", err)
		} else {
			c.log.Info("TLS key pair reloaded", "cert", c.certFile)
		}
	}
	return c.current, nil
}

// config is the server's TLS configuration.
func (c *certificate) config() *tls.Config {
	return &tls.Config{MinVersion: tls.VersionTLS12, GetCertificate: c.get}
}

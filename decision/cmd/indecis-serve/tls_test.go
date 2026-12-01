package main

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"io"
	"log/slog"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

// writePair writes a self-signed key pair for localhost and returns its
// certificate. modTime sets the files' modification time, which a fast test
// would otherwise leave unchanged between two writes.
func writePair(t *testing.T, certFile, keyFile, commonName string, modTime time.Time) *x509.Certificate {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	serial, err := rand.Int(rand.Reader, big.NewInt(1<<62))
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: commonName},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{"localhost"},
		IPAddresses:  []net.IP{net.IPv4(127, 0, 0, 1)},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{certFile, keyFile} {
		if err := os.Chtimes(file, modTime, modTime); err != nil {
			t.Fatal(err)
		}
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	return cert
}

func quiet() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// served returns the common name of the certificate the server presents to
// a client that trusts only root.
func served(t *testing.T, addr string, root *x509.Certificate) string {
	t.Helper()
	pool := x509.NewCertPool()
	pool.AddCert(root)
	conn, err := tls.Dial("tcp", addr, &tls.Config{RootCAs: pool, ServerName: "localhost"})
	if err != nil {
		t.Fatalf("handshake: %v", err)
	}
	defer conn.Close()
	return conn.ConnectionState().PeerCertificates[0].Subject.CommonName
}

func TestCertificateServesAndReloads(t *testing.T) {
	dir := t.TempDir()
	certFile, keyFile := filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")
	start := time.Now().Add(-time.Minute).Truncate(time.Second)
	first := writePair(t, certFile, keyFile, "first", start)

	cert, err := newCertificate(certFile, keyFile, quiet())
	if err != nil {
		t.Fatal(err)
	}
	// The clock only moves when the test says so.
	var clock atomic.Int64
	clock.Store(time.Now().UnixNano())
	cert.now = func() time.Time { return time.Unix(0, clock.Load()) }
	cert.checked = cert.now()
	listener, err := tls.Listen("tcp", "127.0.0.1:0", cert.config())
	if err != nil {
		t.Fatal(err)
	}
	server := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok\n")) })}
	go server.Serve(listener)
	defer server.Close()
	addr := listener.Addr().String()

	if got := served(t, addr, first); got != "first" {
		t.Fatalf("certificate served: %q, want first", got)
	}

	// A renewal replaces both files. The files are not looked at again
	// before the interval has passed.
	second := writePair(t, certFile, keyFile, "second", start.Add(10*time.Second))
	if got := served(t, addr, first); got != "first" {
		t.Fatalf("certificate served within the check interval: %q, want first", got)
	}
	clock.Add(int64(checkInterval))
	if got := served(t, addr, second); got != "second" {
		t.Fatalf("certificate served after renewal: %q, want second", got)
	}

	// A certificate without its key keeps the pair in service, and is tried
	// once per interval, not once per handshake.
	var warnings atomic.Int64
	cert.log = slog.New(countingHandler{slog.NewTextHandler(io.Discard, nil), &warnings})
	other := filepath.Join(dir, "other")
	writePair(t, certFile, other, "third", start.Add(20*time.Second))
	clock.Add(int64(checkInterval))
	for range 3 {
		if got := served(t, addr, second); got != "second" {
			t.Fatalf("certificate served with a mismatched key: %q, want second", got)
		}
	}
	if got := warnings.Load(); got != 1 {
		t.Fatalf("warnings for one failed check: %d, want 1", got)
	}
}

// countingHandler counts the records at warning level or above.
type countingHandler struct {
	slog.Handler
	warnings *atomic.Int64
}

func (h countingHandler) Handle(ctx context.Context, record slog.Record) error {
	if record.Level >= slog.LevelWarn {
		h.warnings.Add(1)
	}
	return h.Handler.Handle(ctx, record)
}

func TestNewCertificateRefusesAnUnusablePair(t *testing.T) {
	dir := t.TempDir()
	certFile, keyFile := filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")
	now := time.Now().Truncate(time.Second)

	if _, err := newCertificate(certFile, keyFile, quiet()); err == nil {
		t.Fatal("missing files accepted")
	}
	writePair(t, certFile, keyFile, "first", now)
	writePair(t, filepath.Join(dir, "other.crt"), keyFile, "second", now)
	if _, err := newCertificate(certFile, keyFile, quiet()); err == nil {
		t.Fatal("certificate accepted with another certificate's key")
	}
}

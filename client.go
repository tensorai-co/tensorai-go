// Package tensorai is the Go library for the TensorAI API.
//
// The API follows the OpenAI API specification, so this library also works with any other server
// that does, such as vLLM or llama.cpp. It uses only Go's standard library.
package tensorai

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"math/rand/v2"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// Version is this library's version.
const Version = "0.1.0"

// DefaultBaseURL is where requests go unless you choose another address.
const DefaultBaseURL = "https://api.tensorai.co/v1"

// Client calls the API. It's safe to share between goroutines.
type Client struct {
	Responses *Responses
	Chat      *Chat
	Models    *Models
}

type api struct {
	key, baseURL string
	retries      int
	http         *http.Client
	header       http.Header
}

// Option changes one of the client's settings.
type Option func(*api)

// WithAPIKey sets the key. The default is TENSORAI_API_KEY.
func WithAPIKey(key string) Option { return func(a *api) { a.key = key } }

// WithBaseURL sends requests to another server, such as http://localhost:8000/v1. Without a path,
// /v1 is added. The default is TENSORAI_BASE_URL, or else the TensorAI API.
func WithBaseURL(address string) Option { return func(a *api) { a.baseURL = address } }

// WithMaxRetries sets how often a failed request is sent again. The default is 2.
func WithMaxRetries(n int) Option { return func(a *api) { a.retries = n } }

// WithHeader adds a header to every request.
func WithHeader(name, value string) Option { return func(a *api) { a.header.Set(name, value) } }

// WithHTTPClient replaces the HTTP client, for example to set a proxy. To limit how long one request
// may take, give it a context with a deadline.
func WithHTTPClient(client *http.Client) Option { return func(a *api) { a.http = client } }

// NewClient returns a client. Options win over the environment variables.
func NewClient(options ...Option) *Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 10 * time.Minute
	a := &api{
		key:     os.Getenv("TENSORAI_API_KEY"),
		baseURL: os.Getenv("TENSORAI_BASE_URL"),
		retries: 2,
		http: &http.Client{
			Transport: transport,
			// The API never redirects, so a redirect is a mistake in the address.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		header: http.Header{"User-Agent": {"tensorai-go/" + Version}},
	}
	for _, option := range options {
		option(a)
	}
	a.key = strings.TrimSpace(a.key)
	a.baseURL = strings.TrimRight(cmp.Or(strings.TrimSpace(a.baseURL), DefaultBaseURL), "/")
	if u, err := url.Parse(a.baseURL); err == nil && u.Host != "" && u.Path == "" {
		a.baseURL += "/v1"
	}
	return &Client{Responses: &Responses{a}, Chat: &Chat{&Completions{a}}, Models: &Models{a}}
}

// Error is what every failed request returns. Use errors.As to read it.
type Error struct {
	Status  int    // The HTTP status, or 0 if the server didn't answer with an error.
	Code    string // Such as "rate_limit_exceeded".
	Param   string // The option at fault, if there is one.
	Message string
	Err     error // What went wrong underneath, if anything.
}

func (e *Error) Error() string {
	text := "tensorai: " + e.Message
	if e.Status != 0 {
		text += fmt.Sprintf(" (status %d)", e.Status)
	}
	return text
}

// Unwrap returns the error underneath, such as context.Canceled.
func (e *Error) Unwrap() error { return e.Err }

// send makes a request and returns the answer once the server accepts it.
func (a *api) send(ctx context.Context, method, path string, body any) (*http.Response, error) {
	if a.key == "" && a.baseURL == DefaultBaseURL {
		return nil, &Error{Code: "no_api_key", Message: "no API key: set TENSORAI_API_KEY, or use tensorai.WithAPIKey"}
	}
	if u, err := url.Parse(a.baseURL); err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return nil, &Error{Code: "invalid_base_url", Message: "the base URL must look like http://localhost:8000/v1, not " + strconv.Quote(a.baseURL)}
	}
	var data []byte
	if body != nil {
		var err error
		if data, err = json.Marshal(body); err != nil {
			return nil, &Error{Code: "invalid_request", Message: "the request can't be written as JSON: " + err.Error(), Err: err}
		}
	}
	for attempt := 0; ; attempt++ {
		req, err := http.NewRequestWithContext(ctx, method, a.baseURL+path, bytes.NewReader(data))
		if err != nil {
			return nil, &Error{Code: "invalid_request", Message: err.Error(), Err: err}
		}
		req.Header = a.header.Clone()
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		if a.key != "" {
			req.Header.Set("Authorization", "Bearer "+a.key)
		}
		res, err := a.http.Do(req)
		if err == nil && res.StatusCode < 300 {
			return res, nil
		}
		wait := time.Duration(float64(500*time.Millisecond) * float64(int(1)<<min(attempt, 4)) * (0.75 + rand.Float64()/2))
		again := attempt < a.retries
		if err != nil {
			err = connectionError(err)
			again = again && ctx.Err() == nil && !isTimeout(err)
		} else {
			again = again && (res.StatusCode == 408 || res.StatusCode == 429 || res.StatusCode >= 500)
			if seconds, e := strconv.ParseFloat(res.Header.Get("Retry-After"), 64); e == nil && seconds >= 0 {
				wait = time.Duration(seconds * float64(time.Second))
				again = again && seconds <= 60
			}
			err = statusError(res)
		}
		if !again {
			return nil, err
		}
		select {
		case <-time.After(wait):
		case <-ctx.Done():
			return nil, connectionError(ctx.Err())
		}
	}
}

func isTimeout(err error) bool {
	var timeout interface{ Timeout() bool }
	return errors.As(err, &timeout) && timeout.Timeout()
}

func connectionError(err error) error {
	if isTimeout(err) {
		return &Error{Code: "timeout", Message: "the server took too long: " + err.Error(), Err: err}
	}
	return &Error{Code: "connection_failed", Message: "the connection failed: " + err.Error(), Err: err}
}

// statusError reads an error in the spec's shape, or shows the start of anything else.
func statusError(res *http.Response) error {
	defer res.Body.Close()
	text, _ := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	var body struct{ Error map[string]any }
	if json.Unmarshal(text, &body) == nil && body.Error != nil {
		return apiError(res.StatusCode, body.Error)
	}
	message := strings.TrimSpace(string(text[:min(len(text), 300)]))
	return &Error{Status: res.StatusCode, Message: cmp.Or(message, http.StatusText(res.StatusCode))}
}

func apiError(status int, fields map[string]any) error {
	text := func(name string) string {
		if fields[name] == nil {
			return ""
		}
		return fmt.Sprint(fields[name])
	}
	return &Error{Status: status, Code: text("code"), Param: text("param"), Message: cmp.Or(text("message"), "the request failed")}
}

// get sends a request and reads its answer, which must have the given shape.
func get[T any](ctx context.Context, a *api, method, path, shape string, body any) (*T, error) {
	res, err := a.send(ctx, method, path, body)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	data, err := io.ReadAll(res.Body)
	if err != nil {
		return nil, connectionError(err)
	}
	return decode[T](data, shape)
}

func decode[T any](data []byte, shape string) (*T, error) {
	var tree any
	if err := json.Unmarshal(data, &tree); err != nil {
		return nil, invalid("it isn't JSON")
	}
	if problem := check(tree, shape, ""); problem != "" {
		return nil, invalid(problem)
	}
	out := new(T)
	if err := json.Unmarshal(data, out); err != nil {
		return nil, invalid(err.Error())
	}
	return out, nil
}

func invalid(problem string) error {
	return &Error{Code: "invalid_response", Message: "the answer doesn't follow the OpenAI API specification: " + problem}
}

// stream sends a request and yields its events. `last` says whether an event ends the answer.
func stream[T any](ctx context.Context, a *api, path, shape string, body any, last func(*T) (bool, error)) iter.Seq2[*T, error] {
	return func(yield func(*T, error) bool) {
		res, err := a.send(ctx, http.MethodPost, path, body)
		if err != nil {
			yield(nil, err)
			return
		}
		defer res.Body.Close()
		lines, data := bufio.NewReader(res.Body), []string(nil)
		for {
			line, err := lines.ReadString('\n')
			if err == io.EOF {
				err = &Error{Code: "stream_ended", Message: "the stream ended before the answer was complete"}
			} else if err != nil {
				err = connectionError(err)
			}
			if err != nil {
				yield(nil, err)
				return
			}
			line = strings.TrimRight(line, "\r\n")
			if text, ok := strings.CutPrefix(line, "data:"); ok {
				data = append(data, strings.TrimPrefix(text, " "))
			}
			if line != "" || data == nil {
				continue
			}
			text := strings.Join(data, "\n")
			data = nil
			if text == "[DONE]" {
				return
			}
			var failure struct{ Error map[string]any }
			if json.Unmarshal([]byte(text), &failure) == nil && failure.Error != nil {
				yield(nil, apiError(0, failure.Error))
				return
			}
			event, err := decode[T]([]byte(text), shape)
			if err != nil {
				yield(nil, err)
				return
			}
			done, err := last(event)
			if !yield(event, nil) {
				return
			}
			if err != nil {
				yield(nil, err)
				return
			}
			if done {
				return
			}
		}
	}
}

// Models lists what the server can run.
type Models struct{ api *api }

// Model is one model.
type Model struct {
	ID      string `json:"id"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

// List returns every model.
func (m *Models) List(ctx context.Context) ([]Model, error) {
	list, err := get[struct{ Data []Model }](ctx, m.api, http.MethodGet, "/models", "models", nil)
	if err != nil {
		return nil, err
	}
	return list.Data, nil
}

// Get returns one model.
func (m *Models) Get(ctx context.Context, id string) (*Model, error) {
	return get[Model](ctx, m.api, http.MethodGet, "/models/"+url.PathEscape(id), "model", nil)
}

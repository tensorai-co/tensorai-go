// Package tensorai is the Go library for the TensorAI API.
//
// The API uses the OpenAI format, so requests and answers use the types from openai-go.
package tensorai

import (
	"cmp"
	"errors"
	"net/http"
	"os"
	"slices"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
)

// Version is this library's version.
const Version = "0.1.0"

// DefaultBaseURL is where requests go unless you choose another address.
const DefaultBaseURL = "https://api.tensorai.co/v1"

// ErrNoKey is returned by every request made without an API key.
var ErrNoKey = errors.New("no API key: set TENSORAI_API_KEY, or pass option.WithAPIKey to tensorai.NewClient")

// Client calls the TensorAI API. It has only the parts of the OpenAI format that TensorAI supports.
type Client struct {
	Responses responses.ResponseService
	Chat      openai.ChatService
	Models    openai.ModelService
}

// NewClient returns a client that uses the key in TENSORAI_API_KEY. TENSORAI_BASE_URL changes the
// address. Options come after both, so they win.
//
// It doesn't use openai.NewClient, because that also reads OPENAI_ settings from the environment and
// would send someone's OpenAI organization, project and custom headers to TensorAI.
func NewClient(opts ...option.RequestOption) *Client {
	defaults := []option.RequestOption{
		option.WithBaseURL(cmp.Or(os.Getenv("TENSORAI_BASE_URL"), DefaultBaseURL)),
		option.WithHeader("User-Agent", "tensorai-go/"+Version),
		option.WithMiddleware(needKey),
	}
	if key := os.Getenv("TENSORAI_API_KEY"); key != "" {
		defaults = append(defaults, option.WithAPIKey(key))
	}
	opts = slices.Concat(defaults, opts)
	return &Client{
		Responses: responses.NewResponseService(opts...),
		Chat:      openai.NewChatService(opts...),
		Models:    openai.NewModelService(opts...),
	}
}

func needKey(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	if req.Header.Get("Authorization") == "" {
		return nil, ErrNoKey
	}
	return next(req)
}

package tensorai

import (
	"cmp"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/openai/openai-go/v3/shared"
)

// These tests talk to ../tensorai-test-server, which must be running.
var server = cmp.Or(os.Getenv("TEST_SERVER"), "http://127.0.0.1:8787")

const answer, answerJSON = "Hello from TensorAI", `{"city":"Paris","population":2100000}`

var city = map[string]any{
	"type": "object", "additionalProperties": false, "required": []string{"city", "population"},
	"properties": map[string]any{"city": map[string]any{"type": "string"}, "population": map[string]any{"type": "integer"}},
}

func client(t *testing.T) *Client {
	t.Setenv("TENSORAI_API_KEY", "test-key")
	t.Setenv("TENSORAI_BASE_URL", server+"/v1")
	// Someone who also uses OpenAI has these set. The test server refuses a request that carries any of them.
	t.Setenv("OPENAI_API_KEY", "key-theirs")
	t.Setenv("OPENAI_ADMIN_KEY", "admin-theirs")
	t.Setenv("OPENAI_ORG_ID", "org-theirs")
	t.Setenv("OPENAI_PROJECT_ID", "project-theirs")
	t.Setenv("OPENAI_WEBHOOK_SECRET", "secret-theirs")
	t.Setenv("OPENAI_CUSTOM_HEADERS", "X-Secret: header-theirs\nAuthorization: Bearer header-theirs")
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/theirs")
	return NewClient()
}

func ask(prompt string) responses.ResponseNewParams {
	return responses.ResponseNewParams{Model: "qwen3.5-9b", Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(prompt)}}
}

func chat(prompt string) openai.ChatCompletionNewParams {
	return openai.ChatCompletionNewParams{Model: "qwen3.5-9b", Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage(prompt)}}
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func equal[T comparable](t *testing.T, got, want T) {
	t.Helper()
	if got != want {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestAnswer(t *testing.T) {
	r, err := client(t).Responses.New(t.Context(), ask("Hello"))
	check(t, err)
	equal(t, r.OutputText(), answer)
}

func TestSendsOnlyOurSettings(t *testing.T) {
	_, err := client(t).Responses.New(t.Context(), ask("Hello"))
	check(t, err)
	res, err := http.Get(server + "/_last")
	check(t, err)
	defer res.Body.Close()
	var last struct {
		Path    string
		Headers map[string]string
	}
	check(t, json.NewDecoder(res.Body).Decode(&last))
	equal(t, last.Path, "/v1/responses")
	equal(t, last.Headers["authorization"], "Bearer test-key")
	equal(t, last.Headers["user-agent"], "tensorai-go/"+Version)
}

func TestStream(t *testing.T) {
	c := client(t)
	stream := c.Responses.NewStreaming(t.Context(), ask("Hello"))
	var text strings.Builder
	for stream.Next() {
		if event := stream.Current(); event.Type == "response.output_text.delta" {
			text.WriteString(event.Delta)
		}
	}
	check(t, stream.Err())
	equal(t, text.String(), answer)
}

func TestThinking(t *testing.T) {
	c, q := client(t), ask("Hello")
	q.Reasoning.Effort = shared.ReasoningEffortHigh
	r, err := c.Responses.New(t.Context(), q)
	check(t, err)
	equal(t, r.Output[0].Type, "reasoning")
	equal(t, r.OutputText(), answer)
}

func TestFunctionCall(t *testing.T) {
	c, q := client(t), ask("Weather?")
	q.Tools = []responses.ToolUnionParam{responses.ToolParamOfFunction("get_weather", city, true)}
	r, err := c.Responses.New(t.Context(), q)
	check(t, err)
	equal(t, r.Output[0].Name, "get_weather")
	equal(t, r.Output[0].Arguments.OfString, `{"city":"Paris"}`)
}

func TestJSON(t *testing.T) {
	c, q := client(t), ask("Paris")
	q.Text.Format = responses.ResponseFormatTextConfigParamOfJSONSchema("city", city)
	r, err := c.Responses.New(t.Context(), q)
	check(t, err)
	equal(t, r.OutputText(), answerJSON)
}

func TestWebSearch(t *testing.T) {
	c, q := client(t), ask("News?")
	q.Tools = []responses.ToolUnionParam{responses.ToolParamOfWebSearch(responses.WebSearchToolTypeWebSearch)}
	r, err := c.Responses.New(t.Context(), q)
	check(t, err)
	equal(t, r.Output[0].Type, "web_search_call")
	equal(t, r.Output[1].Content[0].Annotations[0].URL, "https://nasa.gov/news")
}

func TestChat(t *testing.T) {
	c := client(t)
	r, err := c.Chat.Completions.New(t.Context(), chat("Hello"))
	check(t, err)
	equal(t, r.Choices[0].Message.Content, answer)

	stream := c.Chat.Completions.NewStreaming(t.Context(), chat("Hello"))
	var text strings.Builder
	for stream.Next() {
		text.WriteString(stream.Current().Choices[0].Delta.Content)
	}
	check(t, stream.Err())
	equal(t, text.String(), answer)
}

func TestModels(t *testing.T) {
	c := client(t)
	page, err := c.Models.List(t.Context())
	check(t, err)
	if !slices.ContainsFunc(page.Data, func(m openai.Model) bool { return m.ID == "qwen3.5-9b" }) {
		t.Fatal("qwen3.5-9b is missing")
	}
}

func TestRetries(t *testing.T) {
	r, err := client(t).Responses.New(t.Context(), ask("busy"))
	check(t, err)
	equal(t, r.OutputText(), answer)
}

func TestErrors(t *testing.T) {
	client(t)
	wrong := NewClient(option.WithAPIKey("wrong"))
	_, err := wrong.Responses.New(t.Context(), ask("Hello"))
	var e *openai.Error
	if !errors.As(err, &e) {
		t.Fatalf("got %v", err)
	}
	equal(t, e.StatusCode, 401)
	equal(t, e.Code, "invalid_api_key")

	os.Unsetenv("TENSORAI_API_KEY")
	keyless := NewClient()
	if _, err := keyless.Models.List(t.Context()); !errors.Is(err, ErrNoKey) {
		t.Fatalf("got %v", err)
	}
}

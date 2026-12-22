package tensorai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

const (
	message1 = `{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hello 🌊","annotations":[],"logprobs":[]}]}`
	usage1   = `{"input_tokens":5,"input_tokens_details":{"cached_tokens":0},"output_tokens":7,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":12}`
	chatHead = `"id":"chat_1","created":1,"model":"m"`
)

func response(status, output string) string {
	return `{"id":"resp_1","object":"response","created_at":1,"status":"` + status + `","model":"m","error":null,"incomplete_details":null,"output":[` + output + `],"usage":` + usage1 + `}`
}

func delta(text string) string {
	return `data: {"type":"response.output_text.delta","sequence_number":1,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"` + text + `"}` + "\n\n"
}

type request struct {
	Method, Path string
	Header       http.Header
	Body         map[string]any
}

// serve answers each request with the next reply (the last one repeats) and records what was sent.
// A reply is a body, or "429 body" for an error.
func serve(t *testing.T, replies ...string) (*Client, *[]request) {
	t.Helper()
	for name, value := range map[string]string{
		"TENSORAI_API_KEY": "test-key", "OPENAI_API_KEY": "theirs", "OPENAI_ORG_ID": "theirs", "OPENAI_PROJECT_ID": "theirs", "OPENAI_CUSTOM_HEADERS": "X-Secret: theirs", "OPENAI_BASE_URL": "http://127.0.0.1:1",
	} {
		t.Setenv(name, value)
	}
	var sent []request
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		got := request{Method: r.Method, Path: r.URL.EscapedPath(), Header: r.Header}
		json.Unmarshal(data, &got.Body)
		reply := replies[min(len(sent), len(replies)-1)]
		sent = append(sent, got)
		if len(reply) > 4 && reply[3] == ' ' && strings.Trim(reply[:3], "0123456789") == "" {
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(int(reply[0]-'0')*100 + int(reply[1]-'0')*10 + int(reply[2]-'0'))
			reply = reply[4:]
		}
		for i := range len(reply) { // One byte at a time, as a slow network might.
			w.Write([]byte{reply[i]})
			if len(reply) < 2000 {
				w.(http.Flusher).Flush()
			}
		}
	}))
	t.Cleanup(server.Close)
	return NewClient(WithBaseURL(server.URL)), &sent
}

func check1(t *testing.T, err error) {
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

func fails(t *testing.T, err error, status int, code, text string) {
	t.Helper()
	var e *Error
	if !errors.As(err, &e) || e.Status != status || e.Code != code || !strings.Contains(e.Error(), text) {
		t.Fatalf("got %v, want %d %s %q", err, status, code, text)
	}
}

var question = ResponseRequest{Model: "m", Input: "Hello"}

func TestAnswer(t *testing.T) {
	c, sent := serve(t, response("completed", `{"id":"rs_1","type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Hmm"}]},`+message1))
	r, err := c.Responses.Create(t.Context(), ResponseRequest{Model: "m", Input: "Hello", Reasoning: &Reasoning{Effort: "high"}, Temperature: new(0.0), Extra: map[string]any{"top_k": 5}})
	check1(t, err)
	equal(t, r.OutputText(), "Hello 🌊")
	equal(t, r.Output[0].Content[0].Text, "Hmm")
	equal(t, r.Usage.OutputTokensDetails.ReasoningTokens, 3)

	got := (*sent)[0]
	equal(t, got.Method+" "+got.Path, "POST /v1/responses")
	equal(t, got.Header.Get("Authorization"), "Bearer test-key")
	equal(t, got.Header.Get("User-Agent"), "tensorai-go/"+Version)
	body, _ := json.Marshal(got.Body)
	equal(t, string(body), `{"input":"Hello","model":"m","reasoning":{"effort":"high"},"temperature":0,"top_k":5}`)
	for name, values := range got.Header {
		if strings.Contains(name+strings.Join(values, ""), "theirs") || strings.HasPrefix(name, "Openai") {
			t.Fatalf("sent someone's OpenAI settings in %s", name)
		}
	}
}

func TestStream(t *testing.T) {
	end := `data: {"type":"response.completed","sequence_number":3,"response":` + response("completed", message1) + "}\n\n"
	c, sent := serve(t, ": keep-alive\n\nevent: response.output_text.delta\r\n"+delta("Hello ")+delta("🌊")+`data: {"type":"response.new_kind","sequence_number":2,"delta":{"a":1}}`+"\n\n"+end)
	var text, last string
	for event, err := range c.Responses.Stream(t.Context(), question) {
		check1(t, err)
		if event.Type == "response.output_text.delta" {
			text += event.Delta
		}
		last = event.Type
	}
	equal(t, text, "Hello 🌊")
	equal(t, last, "response.completed")
	equal(t, (*sent)[0].Body["stream"], any(true))
}

// vLLM and llama.cpp leave these details out.
func TestLocalEngines(t *testing.T) {
	c, _ := serve(t, `data: {"type":"response.created","response":{"id":"r","object":"response","status":"in_progress"}}`+"\n\n"+
		`data: {"type":"response.completed","response":{"id":"r","object":"response","created_at":1,"model":"m","status":"completed","output":[{"id":"m","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hi","annotations":[],"logprobs":null}]}],"usage":{"input_tokens":5,"input_tokens_details":{},"output_tokens":7,"total_tokens":12}}}`+"\n\n")
	var text string
	for event, err := range c.Responses.Stream(t.Context(), question) {
		check1(t, err)
		text = event.Response.OutputText()
	}
	equal(t, text, "Hi")
}

func TestFunctionCall(t *testing.T) {
	call := `{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}","their_own":1}`
	c, sent := serve(t, response("completed", call), response("completed", message1))
	request := ResponseRequest{Model: "m", Input: []Item{UserMessage("Weather?")}, Tools: []Tool{Function("get_weather", "", map[string]any{"type": "object"})}}
	r, err := c.Responses.Create(t.Context(), request)
	check1(t, err)
	equal(t, len(r.FunctionCalls()), 1)
	equal(t, r.FunctionCalls()[0].Arguments, `{"city":"Paris"}`)

	request.Input = append(append(request.Input.([]Item), r.Output...), FunctionResult("call_1", ""))
	_, err = c.Responses.Create(t.Context(), request)
	check1(t, err)
	body, _ := json.Marshal((*sent)[1].Body["input"])
	want := `[{"content":[{"text":"Weather?","type":"input_text"}],"role":"user","type":"message"},{"arguments":"{\"city\":\"Paris\"}","call_id":"call_1","id":"fc_1","name":"get_weather","status":"completed","their_own":1,"type":"function_call"},{"call_id":"call_1","output":"","type":"function_call_output"}]`
	equal(t, string(body), want)
}

func TestWebSearch(t *testing.T) {
	c, _ := serve(t, response("completed", `{"id":"ws_1","type":"web_search_call","status":"completed","action":{"type":"search"}},{"type":"a_new_kind","status":7},{"id":"m","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"News","annotations":[{"type":"url_citation","start_index":0,"end_index":4,"url":"https://nasa.gov","title":"NASA"}],"logprobs":[]}]}`))
	r, err := c.Responses.Create(t.Context(), ResponseRequest{Model: "m", Input: "News?", Tools: []Tool{WebSearch()}})
	check1(t, err)
	equal(t, r.Output[1].Type, "a_new_kind")
	equal(t, r.Output[2].Content[0].Annotations[0].URL, "https://nasa.gov")
}

func TestChat(t *testing.T) {
	chunk := func(delta string) string {
		return `data: {"object":"chat.completion.chunk",` + chatHead + `,"choices":[{"index":0,"delta":` + delta + `,"finish_reason":null}]}` + "\n\n"
	}
	c, sent := serve(t,
		`{"object":"chat.completion",`+chatHead+`,"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},"logprobs":null,"finish_reason":"tool_calls"}]}`,
		chunk(`{"role":"assistant","content":""}`)+chunk(`{"content":"Hello"}`)+chunk(`{"content":" 🌊"}`)+"data: [DONE]\n\n")
	ask := ChatRequest{Model: "m", Messages: []Message{{Role: "user", Content: "Hello"}}}
	r, err := c.Chat.Completions.Create(t.Context(), ask)
	check1(t, err)
	equal(t, r.Choices[0].Message.ToolCalls[0].Function.Name, "f")
	equal(t, (*sent)[0].Path, "/v1/chat/completions")
	var text string
	for chunk, err := range c.Chat.Completions.Stream(t.Context(), ask) {
		check1(t, err)
		text += chunk.Choices[0].Delta.Content
	}
	equal(t, text, "Hello 🌊")
}

func TestModels(t *testing.T) {
	model := `{"id":"a/b","object":"model","created":1,"owned_by":"us"}`
	c, sent := serve(t, `{"object":"list","data":[`+model+`]}`, model)
	list, err := c.Models.List(t.Context())
	check1(t, err)
	equal(t, list[0].ID, "a/b")
	one, err := c.Models.Get(t.Context(), "a/b")
	check1(t, err)
	equal(t, one.OwnedBy, "us")
	equal(t, (*sent)[1].Path, "/v1/models/a%2Fb")
}

func TestRetries(t *testing.T) {
	busy := `429 {"error":{"message":"Slow down.","type":"x","code":"rate_limit_exceeded","param":null}}`
	c, sent := serve(t, busy, "503 oops", response("completed", message1))
	_, err := c.Responses.Create(t.Context(), question)
	check1(t, err)
	equal(t, len(*sent), 3)

	c, sent = serve(t, busy)
	_, err = c.Responses.Create(t.Context(), question)
	fails(t, err, 429, "rate_limit_exceeded", "Slow down.")
	equal(t, len(*sent), 3)
}

func TestErrors(t *testing.T) {
	c, sent := serve(t, `400 {"error":{"message":"Bad.","type":"x","code":"invalid_value","param":"input"}}`)
	_, err := c.Responses.Create(t.Context(), question)
	fails(t, err, 400, "invalid_value", "Bad.")
	equal(t, len(*sent), 1)

	c, _ = serve(t, "404 page not found")
	for _, err := range c.Responses.Stream(t.Context(), question) {
		fails(t, err, 404, "", "page not found")
	}

	ctx, cancel := context.WithTimeout(t.Context(), time.Nanosecond)
	defer cancel()
	_, err = c.Models.List(ctx)
	fails(t, err, 0, "timeout", "too long")
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	_, err = NewClient(WithBaseURL("http://127.0.0.1:1"), WithMaxRetries(0)).Models.List(t.Context())
	fails(t, err, 0, "connection_failed", "refused")
}

// Whatever breaks the spec is an error, and never an empty answer.
func TestBrokenAnswers(t *testing.T) {
	good := response("completed", message1)
	for reply, want := range map[string]string{
		"<html>": "it isn't JSON",
		"[]":     "the answer should be an object",
		strings.Replace(good, `"text":"Hello 🌊",`, "", 1): "output[0].content[0].text is missing",
		strings.Replace(good, `"Hello 🌊"`, "7", 1):        "output[0].content[0].text should be text",
		strings.Replace(good, `"output":[`, `"out":[`, 1): "output is missing",
		strings.Replace(good, `:12`, `:"12"`, 1):          "usage.total_tokens should be a number",
	} {
		c, _ := serve(t, reply)
		_, err := c.Responses.Create(t.Context(), question)
		fails(t, err, 0, "invalid_response", want)
	}

	c, _ := serve(t, `{"id":"resp_1","object":"response","created_at":1,"status":"failed","model":"m","output":[],"error":{"code":"server_error","message":"Broke."}}`)
	_, err := c.Responses.Create(t.Context(), question)
	fails(t, err, 0, "server_error", "Broke.")

	failed := `data: {"type":"response.failed","sequence_number":2,"response":{"id":"r","object":"response","created_at":1,"status":"failed","model":"m","output":[],"error":{"code":"server_error","message":"Broke."}}}` + "\n\n"
	for reply, want := range map[string][2]string{
		delta("Hel"):          {"stream_ended", "before the answer was complete"},
		delta("Hel") + failed: {"server_error", "Broke."},
		delta("Hel") + `data: {"type":"error","sequence_number":2,"code":"x","message":"Broke.","param":null}` + "\n\n": {"x", "Broke."},
		delta("Hel") + `data: {"error":{"message":"Broke.","code":"y"}}` + "\n\n":                                       {"y", "Broke."},
		delta("Hel") + `data: {"type":"response.output_text.delta","sequence_number":2}` + "\n\n":                       {"invalid_response", "item_id is missing"},
	} {
		c, _ := serve(t, reply)
		var err error
		var text string
		for event, e := range c.Responses.Stream(t.Context(), question) {
			if err = e; e == nil {
				text += event.Delta
			}
		}
		equal(t, text, "Hel")
		fails(t, err, 0, want[0], want[1])
	}
}

func TestAddress(t *testing.T) {
	t.Setenv("TENSORAI_API_KEY", "")
	t.Setenv("TENSORAI_BASE_URL", "")
	_, err := NewClient().Models.List(t.Context())
	fails(t, err, 0, "no_api_key", "TENSORAI_API_KEY")
	_, err = NewClient(WithBaseURL("localhost:8000")).Models.List(t.Context())
	fails(t, err, 0, "invalid_base_url", "http://localhost:8000/v1")

	var got request
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = request{Path: r.URL.Path, Header: r.Header}
		io.WriteString(w, `{"object":"list","data":[]}`)
	}))
	defer server.Close()
	for address, want := range map[string]string{"": "/v1/models", "/": "/v1/models", "/v1/": "/v1/models", "/my/api": "/my/api/models"} {
		t.Setenv("TENSORAI_BASE_URL", server.URL+address)
		_, err := NewClient().Models.List(t.Context())
		check1(t, err)
		equal(t, got.Path, want)
		equal(t, got.Header.Get("Authorization"), "") // A local engine needs no key.
	}
}

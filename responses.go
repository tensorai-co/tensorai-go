package tensorai

import (
	"context"
	"encoding/json"
	"iter"
	"maps"
	"net/http"
	"strings"
)

// Responses is the Responses API: answers, with thinking, tools and web search.
type Responses struct{ api *api }

// ResponseRequest is what you send. Model and Input are required.
//
// Input is a string, or a list of items ([]Item) to continue a conversation or return a function's
// result. For the numbers and booleans that are pointers, use new: Temperature: new(0.2).
type ResponseRequest struct {
	Model             string            `json:"model"`
	Input             any               `json:"input"`
	Instructions      string            `json:"instructions,omitempty"`
	MaxOutputTokens   int               `json:"max_output_tokens,omitempty"`
	MaxToolCalls      int               `json:"max_tool_calls,omitempty"`
	Reasoning         *Reasoning        `json:"reasoning,omitempty"`
	Text              *TextOptions      `json:"text,omitempty"`
	Tools             []Tool            `json:"tools,omitempty"`
	ToolChoice        any               `json:"tool_choice,omitempty"` // "auto", "none", "required", or an object that names a tool.
	ParallelToolCalls *bool             `json:"parallel_tool_calls,omitempty"`
	Temperature       *float64          `json:"temperature,omitempty"`
	TopP              *float64          `json:"top_p,omitempty"`
	TopLogprobs       int               `json:"top_logprobs,omitempty"`
	Include           []string          `json:"include,omitempty"`
	Metadata          map[string]string `json:"metadata,omitempty"`
	Store             *bool             `json:"store,omitempty"`
	Extra             map[string]any    `json:"-"` // Options that aren't in the OpenAI spec, such as vLLM's own.
}

// Reasoning sets how much the model thinks: none, minimal, low, medium, high, xhigh or max.
type Reasoning struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

// TextOptions sets the shape of the answer's text.
type TextOptions struct {
	Format    *Format `json:"format,omitempty"`
	Verbosity string  `json:"verbosity,omitempty"`
}

// Format is a type of text: text, json_object or json_schema.
type Format struct {
	Type        string `json:"type"`
	Name        string `json:"name,omitempty"`
	Description string `json:"description,omitempty"`
	Schema      any    `json:"schema,omitempty"`
	Strict      bool   `json:"strict,omitempty"`
}

// JSONSchema makes the answer JSON that fits a schema.
func JSONSchema(name string, schema any) *TextOptions {
	return &TextOptions{Format: &Format{Type: "json_schema", Name: name, Schema: schema, Strict: true}}
}

// Tool is something the model may use: a function of yours, or web search.
type Tool struct {
	Type              string         `json:"type"`
	Name              string         `json:"name,omitempty"`
	Description       string         `json:"description,omitempty"`
	Parameters        any            `json:"parameters,omitempty"`
	Strict            *bool          `json:"strict,omitempty"`
	SearchContextSize string         `json:"search_context_size,omitempty"`
	Filters           map[string]any `json:"filters,omitempty"`
	UserLocation      map[string]any `json:"user_location,omitempty"`
}

// Function is a function of yours that the model can ask to call. Parameters is a JSON schema.
func Function(name, description string, parameters any) Tool {
	return Tool{Type: "function", Name: name, Description: description, Parameters: parameters, Strict: new(true)}
}

// WebSearch lets the model search the web.
func WebSearch() Tool { return Tool{Type: "web_search"} }

// Response is the answer.
type Response struct {
	ID                string             `json:"id"`
	CreatedAt         float64            `json:"created_at"`
	Status            string             `json:"status"` // completed, incomplete, failed or in_progress.
	Model             string             `json:"model"`
	Output            []Item             `json:"output"`
	Usage             *ResponseUsage     `json:"usage"`
	Error             *ResponseError     `json:"error"`
	IncompleteDetails *IncompleteDetails `json:"incomplete_details"`
}

// OutputText is the answer as plain text, without thinking or calls.
func (r *Response) OutputText() string {
	var text strings.Builder
	for _, item := range r.Output {
		for _, part := range item.Content {
			if item.Type == "message" && part.Type == "output_text" {
				text.WriteString(part.Text)
			}
		}
	}
	return text.String()
}

// FunctionCalls are the calls the model asks for.
func (r *Response) FunctionCalls() []Item {
	var calls []Item
	for _, item := range r.Output {
		if item.Type == "function_call" {
			calls = append(calls, item)
		}
	}
	return calls
}

// ResponseUsage counts tokens.
type ResponseUsage struct {
	InputTokens        int `json:"input_tokens"`
	InputTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokens        int `json:"output_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	TotalTokens int `json:"total_tokens"`
}

// ResponseError says why an answer failed.
type ResponseError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// IncompleteDetails says why an answer was cut short.
type IncompleteDetails struct {
	Reason string `json:"reason"`
}

// Item is one step of an answer or a conversation. Its Type says which fields it has: message,
// reasoning, function_call, function_call_output or web_search_call.
type Item struct {
	Type      string
	ID        string
	Status    string
	Role      string    // message
	Content   []Content // message, reasoning
	Summary   []Content // reasoning
	CallID    string    // function_call, function_call_output
	Name      string    // function_call
	Arguments string    // function_call: JSON
	Output    string    // function_call_output
	raw       json.RawMessage
}

// UserMessage is something the user says.
func UserMessage(text string) Item { return message("user", "input_text", text) }

// SystemMessage is an instruction to the model.
func SystemMessage(text string) Item { return message("system", "input_text", text) }

// FunctionResult returns what a function gave for the call with this ID.
func FunctionResult(callID, output string) Item {
	return Item{Type: "function_call_output", CallID: callID, Output: output}
}

func message(role, kind, text string) Item {
	return Item{Type: "message", Role: role, Content: []Content{{Type: kind, Text: text}}}
}

type itemJSON struct {
	Type      string    `json:"type"`
	ID        string    `json:"id,omitempty"`
	Status    string    `json:"status,omitempty"`
	Role      string    `json:"role,omitempty"`
	Content   []Content `json:"content,omitempty"`
	Summary   []Content `json:"summary,omitempty"`
	CallID    string    `json:"call_id,omitempty"`
	Name      string    `json:"name,omitempty"`
	Arguments string    `json:"arguments,omitempty"`
	Output    string    `json:"output,omitempty"`
}

// UnmarshalJSON also keeps the original, so an item goes back to the server exactly as it came.
func (i *Item) UnmarshalJSON(data []byte) error {
	var kind struct{ Type string }
	if err := json.Unmarshal(data, &kind); err != nil {
		return err
	}
	fields := itemJSON{Type: kind.Type}
	if _, known := spec[kind.Type]; known {
		if err := json.Unmarshal(data, &fields); err != nil {
			return err
		}
	}
	*i = fields.item()
	i.raw = append(json.RawMessage(nil), data...)
	return nil
}

func (f itemJSON) item() Item {
	return Item{f.Type, f.ID, f.Status, f.Role, f.Content, f.Summary, f.CallID, f.Name, f.Arguments, f.Output, nil}
}

// MarshalJSON writes the item as the API expects it.
func (i Item) MarshalJSON() ([]byte, error) {
	if i.raw != nil {
		return i.raw, nil
	}
	if i.Type == "function_call_output" { // The spec wants the output even when it's empty.
		return json.Marshal(map[string]string{"type": i.Type, "call_id": i.CallID, "output": i.Output})
	}
	return json.Marshal(itemJSON{i.Type, i.ID, i.Status, i.Role, i.Content, i.Summary, i.CallID, i.Name, i.Arguments, i.Output})
}

// Content is a part of a message. Its Type is output_text, refusal, reasoning_text or input_text.
type Content struct {
	Type        string       `json:"type"`
	Text        string       `json:"text,omitempty"`
	Refusal     string       `json:"refusal,omitempty"`
	Annotations []Annotation `json:"annotations,omitempty"`
	Logprobs    []Logprob    `json:"logprobs,omitempty"`
}

// Annotation is a source for part of the text, when its Type is url_citation.
type Annotation struct {
	Type       string `json:"type"`
	URL        string `json:"url,omitempty"`
	Title      string `json:"title,omitempty"`
	StartIndex int    `json:"start_index"`
	EndIndex   int    `json:"end_index"`
}

// Logprob says how likely a token was, and which others were.
type Logprob struct {
	Token       string    `json:"token"`
	Logprob     float64   `json:"logprob"`
	TopLogprobs []Logprob `json:"top_logprobs,omitempty"`
}

// ResponseEvent is one step of a streamed answer. Its Type says which fields it has. The one with
// the answer's text is response.output_text.delta.
type ResponseEvent struct {
	Type           string    `json:"type"`
	SequenceNumber int       `json:"sequence_number"`
	Delta          string    `json:"-"`
	Text           string    `json:"text"`
	Arguments      string    `json:"arguments"`
	ItemID         string    `json:"item_id"`
	OutputIndex    int       `json:"output_index"`
	ContentIndex   int       `json:"content_index"`
	Item           *Item     `json:"item"`
	Response       *Response `json:"response"`
	Code           string    `json:"code"`
	Message        string    `json:"message"`
	Param          string    `json:"param"`
}

// UnmarshalJSON reads Delta only when it's text, because some events use another kind.
func (e *ResponseEvent) UnmarshalJSON(data []byte) error {
	type plain ResponseEvent
	var delta struct{ Delta any }
	if err := json.Unmarshal(data, (*plain)(e)); err != nil {
		return err
	}
	if err := json.Unmarshal(data, &delta); err != nil {
		return err
	}
	e.Delta, _ = delta.Delta.(string)
	return nil
}

type streamed struct {
	Stream bool `json:"stream"`
}

// Create returns the whole answer at once.
func (r *Responses) Create(ctx context.Context, request ResponseRequest) (*Response, error) {
	response, err := get[Response](ctx, r.api, http.MethodPost, "/responses", "response", with(request, request.Extra))
	if err != nil {
		return nil, err
	}
	return response, response.failure()
}

// Stream returns the answer as it's written:
//
//	for event, err := range client.Responses.Stream(ctx, request) { … }
func (r *Responses) Stream(ctx context.Context, request ResponseRequest) iter.Seq2[*ResponseEvent, error] {
	body := with(struct {
		ResponseRequest
		streamed
	}{request, streamed{true}}, request.Extra)
	return stream(ctx, r.api, "/responses", "event", body, func(e *ResponseEvent) (bool, error) {
		switch e.Type {
		case "error":
			return true, &Error{Code: e.Code, Param: e.Param, Message: e.Message}
		case "response.failed":
			return true, e.Response.failure()
		}
		return e.Type == "response.completed" || e.Type == "response.incomplete", nil
	})
}

func (r *Response) failure() error {
	if r.Status != "failed" && r.Error == nil {
		return nil
	}
	if r.Error == nil {
		return &Error{Code: "server_error", Message: "the answer failed"}
	}
	return &Error{Code: r.Error.Code, Message: r.Error.Message}
}

// with adds options that aren't in the spec to a request.
func with(request any, extra map[string]any) any {
	if len(extra) == 0 {
		return request
	}
	return merged{request, extra}
}

type merged struct {
	request any
	extra   map[string]any
}

func (m merged) MarshalJSON() ([]byte, error) {
	data, err := json.Marshal(m.request)
	if err != nil {
		return nil, err
	}
	var fields map[string]any
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	maps.Copy(fields, m.extra)
	return json.Marshal(fields)
}

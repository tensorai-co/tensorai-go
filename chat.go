package tensorai

import (
	"context"
	"iter"
	"net/http"
)

// Chat holds Chat Completions, the older format.
type Chat struct{ Completions *Completions }

// Completions is the Chat Completions API.
type Completions struct{ api *api }

// ChatRequest is what you send. Model and Messages are required.
type ChatRequest struct {
	Model               string             `json:"model"`
	Messages            []Message          `json:"messages"`
	ReasoningEffort     string             `json:"reasoning_effort,omitempty"` // none, minimal, low, medium, high, xhigh or max.
	MaxCompletionTokens int                `json:"max_completion_tokens,omitempty"`
	ResponseFormat      *ChatFormat        `json:"response_format,omitempty"`
	Tools               []ChatTool         `json:"tools,omitempty"`
	ToolChoice          any                `json:"tool_choice,omitempty"` // "auto", "none", "required", or an object that names a tool.
	ParallelToolCalls   *bool              `json:"parallel_tool_calls,omitempty"`
	WebSearchOptions    map[string]any     `json:"web_search_options,omitempty"`
	Temperature         *float64           `json:"temperature,omitempty"`
	TopP                *float64           `json:"top_p,omitempty"`
	PresencePenalty     *float64           `json:"presence_penalty,omitempty"`
	FrequencyPenalty    *float64           `json:"frequency_penalty,omitempty"`
	LogitBias           map[string]float64 `json:"logit_bias,omitempty"`
	Logprobs            bool               `json:"logprobs,omitempty"`
	TopLogprobs         int                `json:"top_logprobs,omitempty"`
	Seed                *int64             `json:"seed,omitempty"`
	Stop                []string           `json:"stop,omitempty"`
	StreamOptions       *StreamOptions     `json:"stream_options,omitempty"`
	Extra               map[string]any     `json:"-"` // Options that aren't in the OpenAI spec, such as vLLM's own.
}

// StreamOptions can add the token counts to the end of a stream.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// ChatFormat is the shape of the answer: text, json_object or json_schema.
type ChatFormat struct {
	Type       string      `json:"type"`
	JSONSchema *ChatSchema `json:"json_schema,omitempty"`
}

// ChatSchema is a JSON schema with a name.
type ChatSchema struct {
	Name   string `json:"name"`
	Schema any    `json:"schema"`
	Strict bool   `json:"strict"`
}

// ChatTool is a function of yours that the model can ask to call.
type ChatTool struct {
	Type     string       `json:"type"` // Always "function".
	Function ChatFunction `json:"function"`
}

// ChatFunction describes a function. Parameters is a JSON schema.
type ChatFunction struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
	Strict      bool   `json:"strict,omitempty"`
}

// Message is one turn of a chat. Role is system, developer, user, assistant or tool.
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	Refusal    string     `json:"refusal,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"` // For the tool role: the call this is a result of.
}

// ToolCall is a function the model wants called. Arguments is JSON.
type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// ChatCompletion is the answer.
type ChatCompletion struct {
	ID      string       `json:"id"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []ChatChoice `json:"choices"`
	Usage   *ChatUsage   `json:"usage"`
}

// ChatChoice is one answer. FinishReason is stop, length, tool_calls or content_filter.
type ChatChoice struct {
	Index        int           `json:"index"`
	Message      Message       `json:"message"`
	FinishReason string        `json:"finish_reason"`
	Logprobs     *ChatLogprobs `json:"logprobs"`
}

// ChatLogprobs says how likely each token was.
type ChatLogprobs struct {
	Content []Logprob `json:"content"`
}

// ChatUsage counts tokens.
type ChatUsage struct {
	PromptTokens            int `json:"prompt_tokens"`
	CompletionTokens        int `json:"completion_tokens"`
	TotalTokens             int `json:"total_tokens"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

// ChatChunk is one part of a streamed answer. Choices is empty in the one that only has the usage.
type ChatChunk struct {
	ID      string            `json:"id"`
	Created int64             `json:"created"`
	Model   string            `json:"model"`
	Choices []ChatChunkChoice `json:"choices"`
	Usage   *ChatUsage        `json:"usage"`
}

// ChatChunkChoice is what was added to one answer.
type ChatChunkChoice struct {
	Index        int           `json:"index"`
	Delta        ChatDelta     `json:"delta"`
	FinishReason string        `json:"finish_reason"`
	Logprobs     *ChatLogprobs `json:"logprobs"`
}

// ChatDelta is the new text, or parts of calls.
type ChatDelta struct {
	Role      string         `json:"role"`
	Content   string         `json:"content"`
	Refusal   string         `json:"refusal"`
	ToolCalls []ToolCallPart `json:"tool_calls"`
}

// ToolCallPart is a piece of a call. Join the Arguments of the parts that share an Index.
type ToolCallPart struct {
	Index int `json:"index"`
	ToolCall
}

// Create returns the whole answer at once.
func (c *Completions) Create(ctx context.Context, request ChatRequest) (*ChatCompletion, error) {
	return get[ChatCompletion](ctx, c.api, http.MethodPost, "/chat/completions", "completion", with(request, request.Extra))
}

// Stream returns the answer as it's written.
func (c *Completions) Stream(ctx context.Context, request ChatRequest) iter.Seq2[*ChatChunk, error] {
	body := with(struct {
		ChatRequest
		streamed
	}{request, streamed{true}}, request.Extra)
	return stream(ctx, c.api, "/chat/completions", "chunk", body, func(*ChatChunk) (bool, error) { return false, nil })
}

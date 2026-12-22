package tensorai

import (
	"encoding/json"
	"os"
	"testing"
)

// This one talks to a real server, such as vLLM. The README shows how to start one:
//
//	TENSORAI_BASE_URL=http://localhost:8000/v1 go test -run EndToEnd -v .
func TestEndToEnd(t *testing.T) {
	if os.Getenv("TENSORAI_BASE_URL") == "" {
		t.Skip("set TENSORAI_BASE_URL to run this")
	}
	c := NewClient()
	models, err := c.Models.List(t.Context())
	check1(t, err)
	model := models[0].ID
	city := map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}, "required": []string{"city"}, "additionalProperties": false}

	t.Run("answer", func(t *testing.T) {
		r, err := c.Responses.Create(t.Context(), ResponseRequest{Model: model, Input: "Say hello."})
		check1(t, err)
		if r.OutputText() == "" || r.Usage.OutputTokens == 0 {
			t.Fatalf("%+v", r)
		}
	})
	t.Run("stream", func(t *testing.T) {
		var text string
		var whole *Response
		for event, err := range c.Responses.Stream(t.Context(), ResponseRequest{Model: model, Input: "Count to five."}) {
			check1(t, err)
			if event.Type == "response.output_text.delta" {
				text += event.Delta
			}
			whole = event.Response
		}
		if text == "" || text != whole.OutputText() {
			t.Fatalf("%q, %q", text, whole.OutputText())
		}
	})
	t.Run("thinking", func(t *testing.T) {
		// Qwen3.5's small models only think when asked to, with an option that isn't in the OpenAI spec.
		thinking := map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": true}}
		r, err := c.Responses.Create(t.Context(), ResponseRequest{Model: model, Input: "What is 17 + 25?", Extra: thinking})
		check1(t, err)
		if r.Output[0].Type != "reasoning" || r.Output[0].Content[0].Text == "" || r.OutputText() == "" {
			t.Fatalf("%+v", r.Output)
		}
	})
	t.Run("function call", func(t *testing.T) {
		input := []Item{UserMessage("What's the weather in Paris? Use the tool.")}
		tools := []Tool{Function("get_weather", "Gets the weather in a city.", city)}
		r, err := c.Responses.Create(t.Context(), ResponseRequest{Model: model, Input: input, Tools: tools})
		check1(t, err)
		calls := r.FunctionCalls()
		if len(calls) == 0 || calls[0].Name != "get_weather" || !json.Valid([]byte(calls[0].Arguments)) {
			t.Fatalf("%+v", r.Output)
		}
		input = append(append(input, r.Output...), FunctionResult(calls[0].CallID, "Sunny, 21 degrees"))
		r, err = c.Responses.Create(t.Context(), ResponseRequest{Model: model, Input: input, Tools: tools})
		check1(t, err)
		if r.OutputText() == "" {
			t.Fatalf("%+v", r.Output)
		}
	})
	t.Run("JSON", func(t *testing.T) {
		r, err := c.Responses.Create(t.Context(), ResponseRequest{Model: model, Input: "What is the capital of France?", Text: JSONSchema("city", city)})
		check1(t, err)
		var out struct{ City string }
		check1(t, json.Unmarshal([]byte(r.OutputText()), &out))
		if out.City == "" {
			t.Fatal(r.OutputText())
		}
	})
	t.Run("chat", func(t *testing.T) {
		request := ChatRequest{Model: model, Messages: []Message{{Role: "user", Content: "Say hello."}}}
		r, err := c.Chat.Completions.Create(t.Context(), request)
		check1(t, err)
		var text string
		for chunk, err := range c.Chat.Completions.Stream(t.Context(), request) {
			check1(t, err)
			for _, choice := range chunk.Choices {
				text += choice.Delta.Content
			}
		}
		if r.Choices[0].Message.Content == "" || text == "" {
			t.Fatalf("%+v, %q", r, text)
		}
	})
	t.Run("unknown model", func(t *testing.T) {
		_, err := c.Models.Get(t.Context(), "no-such-model")
		if e, ok := err.(*Error); !ok || e.Status != 404 {
			t.Fatal(err)
		}
	})
}

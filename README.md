# TensorAI Go

The Go library for the [TensorAI](https://tensorai.co) API. It also works with your own server, or an engine on your computer.

> **Coming soon.** The TensorAI API isn't open yet, and this library has no release yet. Until then, you can use a copy of this repo with any other server.

```bash
go get github.com/tensorai-co/tensorai-go
```

Get a key from your TensorAI dashboard, then set it:

```bash
export TENSORAI_API_KEY="your-key"
```

## Ask a question

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/tensorai-co/tensorai-go"
)

func main() {
	client := tensorai.NewClient()

	response, err := client.Responses.Create(context.Background(), tensorai.ResponseRequest{
		Model: "qwen3.5-9b",
		Input: "Write a haiku about the sea.",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(response.OutputText())
}
```

## Stream the answer

```go
request := tensorai.ResponseRequest{Model: "qwen3.5-9b", Input: "Tell me a story."}
for event, err := range client.Responses.Stream(ctx, request) {
	if err != nil {
		return err
	}
	if event.Type == "response.output_text.delta" {
		fmt.Print(event.Delta)
	}
}
```

## Use any server

The API follows the OpenAI API specification, and so do engines such as [vLLM](https://docs.vllm.ai) and [llama.cpp](https://github.com/ggml-org/llama.cpp). Give the client an address, with any domain and port:

```go
client := tensorai.NewClient(tensorai.WithBaseURL("http://localhost:8000/v1"))
```

Or set `TENSORAI_BASE_URL`. A local engine needs no key. If you've set one, it's sent to that address, so only use servers you trust.

## What works

- **Responses**, with streaming, thinking, function calling, JSON and web search
- **Chat completions**, with streaming, thinking, function calling and JSON
- **The model list**

Failed requests give a `*tensorai.Error`, with a `Status` and a `Code`. An answer that breaks the specification is an error too, so you never get half of one. You can also change `WithMaxRetries`, `WithHeader` and `WithHTTPClient`, and send options that only your server has with `Extra`. The [docs](https://tensorai.co/docs) cover the rest.

It needs Go 1.26 or newer. It uses no other packages. It's TensorAI's own library, not a fork of OpenAI's, and it never reads your `OPENAI_` settings.

## Test

```bash
go test .
```

To test against a real model, start one with vLLM. This needs Linux and an NVIDIA GPU:

```bash
pip install vllm
vllm serve Qwen/Qwen3.5-2B --max-model-len 8192 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

On other computers, use llama.cpp:

```bash
llama-server -hf unsloth/Qwen3.5-2B-GGUF --port 8000 --jinja --ctx-size 32768 --reasoning-budget 400
```

Then, in another terminal:

```bash
TENSORAI_BASE_URL=http://localhost:8000/v1 go test -run EndToEnd -v .
```

## License

MIT

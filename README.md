# TensorAI Go

The Go library for the [TensorAI](https://tensorai.co) API: open models, paid by the token.

> **Coming soon.** The TensorAI API isn't open yet and this library isn't released, so the steps below don't work yet.

```bash
go get github.com/tensorai-co/tensorai-go
```

Set your key, which the library finds by itself:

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

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"github.com/tensorai-co/tensorai-go"
)

func main() {
	client := tensorai.NewClient()
	response, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model: "qwen3.5-9b",
		Input: responses.ResponseNewParamsInputUnion{OfString: openai.String("Write a haiku about the sea.")},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(response.OutputText())
}
```

Requests and answers use the types from openai-go, as above.

## Stream the answer

```go
stream := client.Responses.NewStreaming(ctx, params)
for stream.Next() {
	if event := stream.Current(); event.Type == "response.output_text.delta" {
		fmt.Print(event.Delta)
	}
}
if err := stream.Err(); err != nil {
	log.Fatal(err)
}
```

Pass options to change the defaults, for example `tensorai.NewClient(option.WithMaxRetries(5))`.

## What works

- **Responses**, with streaming, thinking, function calling, JSON and web search
- **Chat completions**, with streaming, thinking, function calling and JSON
- **The model list**

The client only has these, so you can't call something the API doesn't support.

The [docs](https://tensorai.co/docs) cover each of these.

## Settings

| Variable | What it does |
|---|---|
| `TENSORAI_API_KEY` | Your key |
| `TENSORAI_BASE_URL` | Another address, for testing |

If you use OpenAI too, your key and settings in `OPENAI_` variables aren't used, and are never sent to TensorAI.

## About the OpenAI format

This is TensorAI's own library. It isn't a fork of OpenAI's, and OpenAI doesn't make or endorse it. The TensorAI API uses the OpenAI format, which many companies share, and this library sends its requests with the open-source [openai-go](https://github.com/openai/openai-go) module.

## Test

The tests talk to [tensorai-test-server](https://github.com/tensorai-co/tensorai-test-server), so they don't use a real key. Start it with `go run .` in its folder, then:

```bash
go test .
```

## License

Apache 2.0

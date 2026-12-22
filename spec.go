package tensorai

import (
	"fmt"
	"strings"
)

// What an answer must contain, from the OpenAI API specification. Each line is a shape and its fields:
//
//	name:kind     must be there
//	name:kind?    must be there, but may be null
//	name?:kind    may be missing or null
//
// A kind is string, number, any, or another shape. [kind] is a list. @ means the shape is named by
// the value's own type, and types that aren't listed here are let through.
//
// A few details that vLLM and llama.cpp leave out may be missing here, though the specification
// requires them. The answer is complete without them.
const shapes = `
response id:string object:string created_at:number status?:string model:string output:[@] usage?:usage error?:failure incomplete_details?:any
message id:string role:string status:string content:[@]
output_text text:string annotations:[@] logprobs:[any]?
refusal refusal:string
reasoning id:string summary:[any] content?:[@]
function_call call_id:string name:string arguments:string
web_search_call id:string status:string action?:any
url_citation url:string title:string start_index:number end_index:number
usage input_tokens:number input_tokens_details:any output_tokens:number output_tokens_details?:any total_tokens:number
failure code:string message:string
event sequence_number?:number
start id:string object:string
response.created response:start
response.in_progress response:start
response.completed response:response
response.incomplete response:response
response.failed response:response
response.output_item.added output_index:number item:@
response.output_item.done output_index:number item:@
response.output_text.delta item_id:string output_index:number content_index:number delta:string
response.output_text.done item_id:string output_index:number content_index:number text:string
response.reasoning_text.delta item_id:string output_index:number content_index:number delta:string
response.function_call_arguments.delta item_id:string output_index:number delta:string
response.function_call_arguments.done item_id:string output_index:number arguments:string
error message:string code:string? param:string?
completion id:string object:string created:number model:string choices:[choice] usage?:chat_usage
choice index:number finish_reason:string message:chat_message
chat_message role:string content:string? refusal?:string tool_calls?:[tool_call]
tool_call id:string type:string function:function
function name:string arguments:string
chat_usage prompt_tokens:number completion_tokens:number total_tokens:number
chunk id:string object:string created:number model:string choices:[chunk_choice] usage?:chat_usage
chunk_choice index:number delta:delta finish_reason?:string
delta content?:string refusal?:string tool_calls?:[call_part]
call_part index:number id?:string function?:any
models object:string data:[model]
model id:string object:string created:number owned_by:string
`

var spec = func() map[string][]string {
	out := map[string][]string{}
	for line := range strings.Lines(strings.TrimSpace(shapes)) {
		fields := strings.Fields(line)
		out[fields[0]] = fields[1:]
	}
	return out
}()

// check says what's wrong with a value, or "" if it has the right shape.
func check(value any, kind, path string) string {
	wrong := func(want string) string {
		return fmt.Sprintf("%s should be %s", strings.TrimPrefix(path, "."), want)
	}
	if path == "" {
		path = "the answer"
	}
	switch {
	case kind == "any":
		return ""
	case kind == "string":
		if _, ok := value.(string); !ok {
			return wrong("text")
		}
		return ""
	case kind == "number":
		if _, ok := value.(float64); !ok {
			return wrong("a number")
		}
		return ""
	case kind[0] == '[':
		list, ok := value.([]any)
		if !ok {
			return wrong("a list")
		}
		for i, item := range list {
			if problem := check(item, kind[1:len(kind)-1], fmt.Sprintf("%s[%d]", path, i)); problem != "" {
				return problem
			}
		}
		return ""
	}
	object, ok := value.(map[string]any)
	if !ok {
		return wrong("an object")
	}
	if path == "the answer" {
		path = ""
	}
	fields := spec[kind]
	if kind == "@" || kind == "event" {
		name, ok := object["type"].(string)
		if !ok {
			return strings.TrimPrefix(path+".type", ".") + " should be text"
		}
		fields = append(fields[:len(fields):len(fields)], spec[name]...)
	}
	for _, field := range fields {
		name, kind, _ := strings.Cut(field, ":")
		name, optional := strings.CutSuffix(name, "?")
		kind, nullable := strings.CutSuffix(kind, "?")
		inner, there := object[name]
		at := path + "." + name
		if !there && !optional {
			return strings.TrimPrefix(at, ".") + " is missing"
		}
		if inner == nil && (optional || nullable) {
			continue
		}
		if problem := check(inner, kind, at); problem != "" {
			return problem
		}
	}
	return ""
}

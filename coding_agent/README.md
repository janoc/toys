# coding-agent

A small coding agent: a ReAct-style loop with file/search/shell tools,
built on [pydantic-ai](https://ai.pydantic.dev) so the LLM backend is
pluggable (Anthropic, OpenAI, or anything else pydantic-ai supports) by
just changing a model string.

## Install

```bash
uv sync
```

## Run

```bash
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY for an openai: model
uv run coding-agent                       # interactive REPL in the cwd
uv run coding-agent "list the Python files and summarize what they do"
uv run coding-agent --model openai:gpt-5 --dir ../some/project
```

### Running against a local model

No API key or external network needed — point the agent at a local model
server instead:

```bash
# Ollama (https://ollama.com) - defaults to http://localhost:11434
ollama pull llama3.2
uv run coding-agent --model ollama:llama3.2

# llama.cpp server / LM Studio / vLLM / text-generation-webui / any other
# OpenAI-compatible endpoint - pass the bare model name plus its base URL
uv run coding-agent --model qwen2.5-coder-7b-instruct --base-url http://localhost:8080/v1
```

`--base-url` is what makes this generic: it's not Ollama-specific, it works
with anything that speaks the OpenAI chat-completions API. Add `--api-key`
if your server actually checks one (most local ones don't).

Tool-calling quality varies a lot by local model/size — a small local model
may ignore tool schemas or hallucinate arguments more than Claude/GPT would;
a coder-tuned model in the 7B+ range (e.g. `qwen2.5-coder`, `llama3.1`) tends
to do noticeably better at this than a generic chat model.

#### Verified with llama.cpp's own server

This was tested end-to-end (write/edit files, run shell commands) with
llama.cpp's native `llama-server` and `Qwen2.5-Coder-3B-Instruct-GGUF`:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cmake -B llama.cpp/build -S llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server -j4

llama.cpp/build/bin/llama-server \
  --model qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --jinja --ctx-size 8192 --host 127.0.0.1 --port 8081

uv run coding-agent --model qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --base-url http://127.0.0.1:8081/v1
```

`--jinja` is required — it tells `llama-server` to render prompts (and parse
tool calls out of the model's reply) using the chat template embedded in the
GGUF, rather than treating the model as plain-text chat.

Two real bugs surfaced while verifying this, worth knowing about if a local
server's tool calls don't seem to actually do anything (the model's JSON
shows up as plain text in the final answer instead of a tool invocation):

- `llama-cpp-python`'s built-in OpenAI-compatible server
  (`python -m llama_cpp.server --chat_format chatml-function-calling`) has a
  bug that mishandles the tool name during parsing, so it never correctly
  returns a `tool_calls` response — don't use it for this.
- The very latest llama.cpp (built from `main`) doesn't yet recognize
  Qwen2.5's `<tool_call>` chat template for tool-call extraction and silently
  falls back to plain text. Building from an established release tag (this
  was verified against `b6500`) fixes it. Check what a server actually
  returns with `curl http://127.0.0.1:PORT/props` — look at
  `default_generation_settings.params.chat_format`; `"Content-only"` means
  tool calls won't be parsed no matter what you send it.

Flags:

- `--model` — a pydantic-ai model string, e.g. `anthropic:claude-sonnet-5-5`
  (default), `openai:gpt-5`, or `ollama:<name>` for a local Ollama model.
- `--base-url` — base URL of a local OpenAI-compatible server; when set,
  `--model` is treated as a bare model name served by that endpoint instead
  of a `provider:model` string.
- `--api-key` — API key for `--base-url`, if that server requires one.
- `--dir` — the directory the agent is sandboxed to. The file tools
  (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`) refuse
  any path that resolves outside this tree. `run_shell` only runs *with*
  this directory as its cwd — the command text itself isn't restricted, so
  it can still touch paths outside the tree (e.g. via absolute paths or
  `cd`). Approving a shell command is the real safety check there, not the
  sandbox.
- `--session` — id used to persist/resume conversation history across runs
  (stored under `~/.coding_agent/sessions/`). Defaults to `"default"`.
- `--new` — ignore saved history and start a fresh conversation.
- `--yes` — auto-approve file writes/edits and shell commands (otherwise
  each is confirmed interactively).
- `--list-sessions` — print saved session ids and exit.

## Architecture

```
coding_agent/
  deps.py         AgentDeps: sandbox root + confirm() hook, injected into every tool call
  tools.py        read_file, write_file, edit_file, list_dir, search_files, run_shell
  models.py       resolve_model(): turns --model/--base-url/--api-key into a model pydantic-ai can run
  agent.py        build_agent(model) -> pydantic_ai.Agent wired up with the system prompt + tools
  persistence.py  save/load conversation history (JSON) so sessions can be resumed
  cli.py          argparse entry point: one-shot run or interactive REPL
```

pydantic-ai's `Agent` already provides the ReAct loop (call the model, run
any tool calls it asks for, feed results back, repeat until it answers in
text) and the multi-provider model abstraction, so this project only needs
to supply the tools, the sandboxing/confirmation policy, and a CLI.

Risky tools (`write_file`, `edit_file`, `run_shell`) call
`ctx.deps.confirm(action, detail)` before doing anything; a decline raises
`ModelRetry`, which pydantic-ai turns into a tool-error result the model
sees and can react to (e.g. explain why it couldn't proceed).

## Tests

```bash
uv run pytest
```

Tests run fully offline: `tests/test_tools.py` exercises the tools
directly against a throwaway `RunContext`, and `tests/test_agent.py` drives
the real `Agent` loop with pydantic-ai's `FunctionModel` — a scripted fake
model — so the agentic loop (tool dispatch, confirmation, history resumption)
is verified without any network call or API key.

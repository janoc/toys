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

Flags:

- `--model` — a pydantic-ai model string, e.g. `anthropic:claude-sonnet-5-5`
  (default) or `openai:gpt-5`.
- `--dir` — the directory the agent is sandboxed to; all file/shell tools
  are confined to this tree.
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

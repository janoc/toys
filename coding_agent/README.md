# coding-agent

A small coding agent: a ReAct-style loop with file/search/shell tools,
built on [pydantic-ai](https://ai.pydantic.dev) so the LLM backend is
pluggable (Anthropic, OpenAI, or anything else pydantic-ai supports) by
just changing a model string.

## Install

```bash
uv sync
```

## Quickstart (local model, one command)

No API key, no manual setup -- this single command builds llama.cpp,
downloads a model, starts the server, and drops you into the agent's REPL:

```bash
uv run coding-agent-quickstart
```

The first run takes a few minutes (compiling llama.cpp, downloading a
~2GB model); every run after that skips straight to starting the server
(a few seconds) since the build and the model are cached in `vendor/` and
`models/`. The server is started with at least 128k tokens of context by
default (`--ctx-size`, see **Context compaction** below), extended with
YaRN rope scaling automatically if the chosen model's own GGUF declares a
smaller trained context than that (as `qwen2.5-coder-3b`'s does) — this
costs several GB of RAM for the KV cache; pass a smaller `--ctx-size` on
a memory-constrained machine. Pass a prompt through for a one-shot run
instead of the REPL,
and anything after the first flag this command doesn't itself recognize
(or after a literal `--`) goes straight to `coding-agent`:

```bash
uv run coding-agent-quickstart --yes "list the Python files and summarize what they do"
uv run coding-agent-quickstart -- --dir ../some-project --yes
uv run coding-agent-quickstart --model-alias qwen2.5-coder-7b   # bigger/slower, better tool-calling
```

This is `coding-agent-setup-llama-cpp` + `coding-agent-download-model` +
starting `llama-server` + `coding-agent --base-url ...`, wired together
(see "Running against a local model" and "Running against llama.cpp"
below for what each of those pieces does on its own, and for other local
servers -- Ollama, LM Studio, vLLM -- this quickstart doesn't cover). The
llama-server process it starts is stopped automatically when you exit.
Verified for real, repeatedly, including the from-scratch path (delete
`vendor/` and `models/` and it rebuilds/redownloads both) and the fast
path (everything already present).

## Run

Using Claude or another hosted API instead of a local model:

```bash
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY for an openai: model
uv run coding-agent                       # interactive REPL in the cwd
uv run coding-agent "list the Python files and summarize what they do"
uv run coding-agent --model openai:gpt-5 --dir ../some/project
```

The REPL has ordinary shell-style line editing and history (arrow keys,
Ctrl-A/E, etc., via the standard library's `readline`) — Up/Down recalls
previous prompts, and that history persists across runs in
`~/.coding_agent/repl_history` (distinct from `--session`'s conversation
history; one shared input history across all sessions, like a shell's).
Where `readline` isn't available (e.g. a stock Windows Python), `input()`
still works, just without editing/recall.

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

`uv run coding-agent-quickstart` (above) does all of this for you in one
command. The rest of this section is what it's doing under the hood, for
when you want more control over any individual step.

This was tested end-to-end (write/edit files, run shell commands) with
llama.cpp's native `llama-server` and `Qwen2.5-Coder-3B-Instruct-GGUF`.
Two helper scripts handle the setup so getting there is just:

```bash
uv run coding-agent-setup-llama-cpp          # clone + build llama-server, once
uv run coding-agent-download-model qwen2.5-coder-3b   # -> models/qwen2.5-coder-3b-instruct-q4_k_m.gguf
```

Then start the server and point the agent at it (the second command above
prints these two lines with the exact path filled in, so you can just copy
them):

```bash
vendor/llama.cpp/build/bin/llama-server \
  --model models/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --jinja --ctx-size 131072 --host 127.0.0.1 --port 8081 \
  --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768

uv run coding-agent --model models/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --base-url http://127.0.0.1:8081/v1 --max-context-tokens 131072
```

`--ctx-size 131072` is 128k tokens; `Qwen2.5-Coder-3B-Instruct` was only
*trained* on 32768, so `--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx
32768` (`4 = 131072 / 32768`) extends it there via YaRN rather than just
running past the trained length unscaled, which degrades output quality
instead of erroring. `coding-agent-quickstart` works this out per-model
automatically (see **Context compaction** below) — this manual version is
specific to this one model's own trained context, so if you swap in a
model with a different native context length, recompute `--rope-scale`
accordingly (or drop the three `--rope-*` flags entirely for a model
whose own native context already covers what you ask for).
128k of context costs several GB of RAM for the KV cache alone (~4.6GB
for this 3B model) — pass a smaller `--ctx-size` on a memory-constrained
machine.

`coding-agent-setup-llama-cpp` clones llama.cpp into `vendor/llama.cpp` and
builds just the `llama-server` target there (needs `git`, `cmake` and a C++
toolchain already on your system — it doesn't install those). It's pinned
to a specific tag rather than `main` — see why in the bugs below — and is a
no-op if `vendor/llama.cpp/build/bin/llama-server` already exists (remove
that directory to rebuild against a different `--tag`).
`coding-agent-download-model` downloads a known small/medium
Qwen2.5-Coder GGUF (`--list` to see the aliases, or `--repo`/`--file` for
any other Hugging Face GGUF repo) into `models/`, skipping the download if
it's already there. Neither `models/` nor `vendor/` is committed to this
repo (see `.gitignore`) — each developer builds/downloads their own copy.

`--jinja` is required when starting `llama-server` yourself — it tells it
to render prompts (and parse tool calls out of the model's reply) using the
chat template embedded in the GGUF, rather than treating the model as
plain-text chat.

Two real bugs surfaced while building this, worth knowing about if a local
server's tool calls don't seem to actually do anything (the model's JSON
shows up as plain text in the final answer instead of a tool invocation):

- `llama-cpp-python`'s built-in OpenAI-compatible server
  (`python -m llama_cpp.server --chat_format chatml-function-calling`) has a
  bug that mishandles the tool name during parsing, so it never correctly
  returns a `tool_calls` response — don't use it for this.
- The very latest llama.cpp (built from `main`) doesn't yet recognize
  Qwen2.5's `<tool_call>` chat template for tool-call extraction and silently
  falls back to plain text. Building from an established release tag fixes
  it — `coding-agent-setup-llama-cpp` defaults to `b6500`, the one this was
  verified against, rather than `main`, for exactly this reason. Check what
  a server actually returns with `curl http://127.0.0.1:PORT/props` — look
  at `default_generation_settings.params.chat_format`; `"Content-only"`
  means tool calls won't be parsed no matter what you send it.
- Some chat templates are strict about there being exactly one `system`
  message, at the very start of the conversation, and reject a server
  request outright (`Jinja Exception: System message must be at the
  beginning`) if there's a second one anywhere else -- which is what you
  get if you register more than one `system_prompt` source with
  pydantic-ai's `Agent` (each becomes its own separate message; see
  `agent.py`'s `_full_system_prompt`, which merges them into one for
  exactly this reason). Qwen2.5's own template tolerates a second one
  fine, which is how this went unnoticed until testing against a model
  with a stricter template (see "Other local models" below). A `--session`
  saved from before this fix still has the old two-message shape baked
  into its history; start a fresh one with `--new` rather than resuming it
  against a model with a strict template.

#### Other local models (ternary/BitNet-style quantization)

Not every local model's own GGUF works with the official llama.cpp build
above. `uv run coding-agent-quickstart --model-alias bonsai-2.5-27b` runs
[PrismML's Ternary Bonsai 2.5
27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) -- a 27B
model at ~1.76 bits/weight (~5.9GB), using a genuinely different weight
format (`PTQ1_0`) than a standard GGUF k-quant. The model card's own words:
stock llama.cpp "rejects \[PTQ1_0/PQ2_0\] as unknown types" -- it needs
[PrismML's own ternary-kernel llama.cpp
fork](https://github.com/PrismML-Eng/llama.cpp), pinned in
`download_model.py`'s `ModelSpec` to the exact release this project
verified end-to-end against (build, server start, a real tool-calling
turn), same reasoning as pinning the official repo's own tag above.
`coding-agent-quickstart` builds the right llama.cpp for whichever
`--model-alias` you pick automatically, into its own `vendor/` directory
(never the official build's) -- see `ModelSpec`'s `llama_cpp_repo_url`/
`llama_cpp_tag`/`llama_cpp_vendor_dir`/`llama_cpp_cmake_args` fields if you
want to add another model needing a non-default build. Sampling
parameters and a conservative default context size (16k, not this
project's usual 128k default -- a 27B model is a meaningfully bigger
resource footprint) come from the model card and the fork's own reference
launch script
([PrismML-Eng/bonsai-demo](https://github.com/PrismML-Eng/bonsai-demo)),
not guessed.

One real build issue surfaced getting this working: the fork's default
(`LLAMA_USE_PREBUILT_UI=ON`) downloads and hash-verifies a prebuilt web UI
bundle this project never uses anyway (the OpenAI-compatible API this
agent talks to doesn't need it); at the pinned tag that verification
failed with an asset/manifest mismatch unrelated to anything this project
controls, and that alone made the `llama-server` build fail outright.
Fixed by passing `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF`
(`ModelSpec.llama_cpp_cmake_args`, passed through to
`coding-agent-setup-llama-cpp --cmake-arg` if you want to build this fork
by hand instead of through quickstart).

Flags:

- `--model` — a pydantic-ai model string, e.g. `anthropic:claude-sonnet-5-5`
  (default), `openai:gpt-5`, or `ollama:<name>` for a local Ollama model.
- `--base-url` — base URL of a local OpenAI-compatible server; when set,
  `--model` is treated as a bare model name served by that endpoint instead
  of a `provider:model` string.
- `--api-key` — API key for `--base-url`, if that server requires one.
- `--dir` — the directory the agent is sandboxed to. The file tools
  (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`) refuse
  any path that resolves outside this tree. `run_shell` is sandboxed too,
  via an actual OS mechanism when one is available on the host — see
  **Shell sandboxing** below — not just by path-string checking.
- `--no-sandbox` — don't OS-sandbox `run_shell` (the file tools are always
  confined to `--dir` regardless of this flag). Useful if the sandbox tool
  misbehaves in your environment, or you deliberately need a command to
  reach outside the working directory.
- `--skills-dir` — directory of [Claude Code
  skills](https://docs.claude.com/en/docs/claude-code/skills) to make
  available (default: `~/.claude/skills`) — see **Skills** below.
- `--session` — id used to persist/resume conversation history across runs
  (stored under `~/.coding_agent/sessions/`). Defaults to `"default"`.
- `--new` — ignore saved history and start a fresh conversation.
- `--yes` — auto-approve file writes/edits and shell commands (otherwise
  each is confirmed interactively).
- `--list-sessions` — print saved session ids and exit.
- `--max-context-tokens`, `--compact-trigger-fraction`, `--compact-keep-turns`,
  `--no-compact` — see **Context compaction** below.

## Context compaction

Every turn resends the whole conversation history, so a long REPL session
or a resumed `--session` eventually either overflows the server's context
window or, worse, gets silently truncated by it (observed for real against
llama.cpp's `llama-server`, which can report success on a request it
actually served with early turns dropped from its KV cache). To avoid
that, once the most recent turn's reported input-token usage crosses
`--compact-trigger-fraction` (default `0.75`) of `--max-context-tokens`
(default `131072`, i.e. 128k — `coding-agent-quickstart` passes its own
`--ctx-size` through here automatically, so the two stay in sync; a bare
`coding-agent` run against a server you started yourself has no way to
know its actual `--ctx-size`, so set this to match it), everything except
the most recent `--compact-keep-turns` turns (default `2`) is replaced by
a single summary message. The summary itself comes from a plain,
tool-free call to the same model with a built-in prompt asking it to
capture key facts, decisions, and file/task state concisely.

A "turn" here means one user prompt and everything the model did in
response to it (including any tool calls) — not one request to the model,
since a single turn can involve several of those. This is derived from
the messages' own structure (a new turn starts at a message carrying the
user's prompt, as opposed to a tool result), so it works the same whether
the history was built up during this run or just loaded from a persisted
`--session` file.

`--no-compact` disables this entirely. Compaction only ever triggers
between turns, never mid-turn, and needs more history than
`--compact-keep-turns` turns to have anything to compact away.

## Shell sandboxing

`run_shell` confines the command's *writes* to `--dir` using a real OS
mechanism, not a string check on the command text:

- **Linux**: [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`)
  — a mount namespace where the whole filesystem is mounted read-only except
  the working directory. `apt install bubblewrap` / `dnf install bubblewrap`
  / etc. if it's not already on your system.
- **macOS**: `sandbox-exec` (Seatbelt), built in. Unlike the Linux path,
  there's no mount-namespace equivalent, so there's no isolated scratch
  `/tmp` either — a command that needs to write somewhere other than
  `--dir` simply can't on macOS, full stop (that's intentional: an earlier
  version of this allowed writes to the real `/private/tmp`, which
  contradicted the guarantee below). This path is implemented from
  documented Seatbelt syntax but — unlike the Linux path, which has tests
  exercising it — hasn't been run against a real macOS `sandbox-exec`
  during this project's development, so treat it as best-effort.
- **Neither available**: the command runs unsandboxed, and its output is
  prefixed with a `[warning: ...]` line saying so — the human sees this at
  *approval* time too (the confirmation prompt itself says "NOT
  OS-sandboxed"), not just after the fact. The agent is told to take that
  warning seriously, but nothing stops a command from reaching outside the
  working directory in that case.

What this does *not* do: restrict reads (most commands need to read system
libraries/binaries to run at all) or restrict network access. A command can
still read secrets elsewhere on disk or exfiltrate data over the network; it
just can't write/delete/overwrite anything outside `--dir`. On Linux, the
sandbox also gives the command a private, empty `/tmp` (so it can
scratch-write without touching the host's shared `/tmp`), so a path under
`/tmp` other than the working directory is invisible inside the sandbox too,
not merely read-only — worth knowing if `--dir` itself happens to live under
`/tmp`. macOS has no equivalent.

Because this is enforced by the kernel's mount namespace (Linux) rather than
by inspecting the command string, it isn't defeated by `cd ..`, absolute
paths, or a symlink inside the working directory that points elsewhere —
unlike naive Python-level path checks, which a symlink could confuse. The
file tools (`list_dir` included) and the skill-resource tools filter every
path they report or touch through the same containment check
(`deps.path_is_within`), so a symlink pointing outside the sandbox is
neither followed nor disclosed there either, even though they're enforced
in Python rather than by a mount namespace.

The user's per-command approval (unless `--yes`) is still the primary
safety check — the sandbox is a second, independent layer, not a
replacement for reviewing what a command does before approving it.

## Skills

The agent can load [Claude Code
skills](https://docs.claude.com/en/docs/claude-code/skills): packaged
instructions for a specific kind of task, each a directory with a
`SKILL.md` file —

```
~/.claude/skills/
  my-skill/
    SKILL.md
```

```markdown
---
name: my-skill
description: One or two sentences describing when this applies.
allowed-tools: read_file, list_dir      # optional
---

Full instructions in Markdown, loaded into context when the agent uses
this skill.
```

At startup, every `SKILL.md` under `--skills-dir` (default
`~/.claude/skills`) — directly in a subdirectory, or one level deeper under
a namespace directory, see below — is scanned for `name` and `description`
in its YAML frontmatter (both required, as non-empty strings). The agent
gets four tools:

- `list_skills` — the name + description of every discovered skill, a
  short catalog, not the full instructions.
- `use_skill(name)` — loads that skill's full body as a tool result, and
  makes it the *active* skill for the rest of the conversation (see
  `allowed-tools` below). The system prompt tells the model to check
  `list_skills` before improvising an approach to a task.
- `list_skill_files(name, path=".")` / `read_skill_file(name, path)` — list
  and read a skill's *other* bundled files (`scripts/`, `references/`,
  `assets/`, ...) by path relative to the skill's own directory — separate
  from `use_skill`'s own instructions text, and separate from `--dir`'s
  sandbox (these are always confined to that one skill's own directory,
  via the same containment check `deps.py` uses for `--dir`).

**Running a skill directly**: type `/<skill-name>` (Claude Code's own
convention), e.g. `/review-and-refactor` or `/review-and-refactor focus on
error handling`. This is handled by the CLI itself, not left to the model
to figure out: `/<name>` is rewritten into an explicit "use this skill and
carry out its instructions" sentence before it's sent — a small local
model reliably fails to make that connection from a bare slash command on
its own. A bare `/` or `/help` lists the available skills without using
the model at all, same as the list the REPL prints at startup; an
unmatched `/<name>` says so immediately, instead of spending a model turn
on input that was never going to resolve to anything. In the REPL, Tab
after `/` completes a skill's name.

**`allowed-tools`** (optional YAML list or comma-separated string): once
`use_skill` activates a skill that declares it, the model is only offered
that skill's listed tools for the rest of the run — plus `list_skills`,
`use_skill`, `list_skill_files` and `read_skill_file`, which stay available
so the model isn't stranded. This is enforced by not offering the excluded
tools to the model at all (a pydantic-ai `prepare` hook, see `agent.py`),
not by telling the model no after it tries. There's currently no way to
*deactivate* a restrictive skill mid-conversation short of activating a
different, less restrictive one — each CLI run/`--new` starts with no
active skill.

**Namespaced (`plugin:skill`) names**: a directory under `--skills-dir`
with no `SKILL.md` of its own is treated as a namespace and searched one
level deeper (not recursively further than that); a skill found there is
addressed as `<namespace>:<name>` everywhere (`list_skills`, `use_skill`,
...). This project has no actual plugin system (no install/versioning/
marketplace) — "namespace" here is just a directory name, matching Claude
Code's naming convention without claiming its full plugin semantics.

A `SKILL.md` missing `name`/`description`, with a non-string value for
either (e.g. an unquoted `name: no`, which YAML parses as the boolean
`False`, not the string `"no"`), or that fails to parse (including with
CRLF line endings — tolerated) is skipped with a warning on stderr rather
than failing startup.

Skills live outside `--dir`'s sandbox — `--skills-dir` is a separate,
explicitly user-configured location, not subject to the file-tool or
shell-sandbox boundary described above.

## Running in Docker

```bash
docker build -t coding-agent .

docker run --rm -it \
  -e ANTHROPIC_API_KEY \
  -v "$PWD/some-project":/workspace \
  coding-agent "list the Python files and summarize what they do"
```

The image is `ubuntu:24.04` + Python 3.12 (Ubuntu's own, not a separate
download) + `uv`, with `bubblewrap`, `git` and `ca-certificates` installed.
`ENTRYPOINT` is `coding-agent --dir /workspace`, so:

- **Mount your project at `/workspace`** (`-v "$PWD/some-project":/workspace`)
  — that's the sandbox root inside the container, same as `--dir` outside one.
- **Pass API keys as environment variables**, never bake them into the
  image: `-e ANTHROPIC_API_KEY` (reads it from your shell's own env) or
  `-e ANTHROPIC_API_KEY=sk-...`.
- **Session history** (`--session`) lives under `$HOME/.coding_agent` inside
  the container (`$HOME` is `/root`, since the image runs as root) — mount
  that too (`-v coding-agent-sessions:/root/.coding_agent`) if you want it to
  survive `--rm`.
- **Skills** (`--skills-dir`, default `~/.claude/skills`): mount your real
  one read-only, e.g. `-v ~/.claude/skills:/root/.claude/skills:ro`.
- Extra CLI args go after the image name, same as the bare `coding-agent`
  command (e.g. `coding-agent --model openai:gpt-5 "..."` becomes
  `docker run ... coding-agent --model openai:gpt-5 "..."`).

**A local model server** (Ollama, llama.cpp's own `llama-server`, ...)
running on your host isn't reachable at `127.0.0.1` from inside the
container by default — that's the container's own loopback, not the
host's. Either run the container with `--network host` (Linux; simplest:
then `127.0.0.1:PORT` means what you'd expect) or, on Docker
Desktop (macOS/Windows), use `http://host.docker.internal:PORT` in place
of `127.0.0.1:PORT` for `--base-url`/`OLLAMA_BASE_URL`.

**`run_shell`'s OS sandbox (bubblewrap) needs extra flags to actually work
inside a container.** `bwrap` is installed, but Docker's default seccomp
profile blocks the namespace creation it needs — `shutil.which("bwrap")`
would find the binary, but it would fail at runtime. This project checks
for that (see `sandbox.py`'s `_bubblewrap_works`), so a plain `docker run`
with no extra flags correctly falls back to the documented "no sandbox
tool available, run unsandboxed with a warning" behavior rather than
failing outright — the agent still works, just without bubblewrap's extra
write-confinement guarantee on top of Docker's own container boundary. To
get the real bubblewrap sandboxing *inside* the container too, add:

```bash
docker run --rm -it \
  --cap-add SYS_ADMIN --security-opt seccomp=unconfined \
  -e ANTHROPIC_API_KEY \
  -v "$PWD/some-project":/workspace \
  coding-agent "..."
```

`seccomp=unconfined` is a real loosening of the container's own isolation
from the host (it disables syscall filtering entirely, not just the one or
two syscalls bubblewrap needs) in exchange for being able to nest a second
sandbox inside the first — a known, inherent tension with nested
sandboxing in general, not something this project's own code can route
around. If that tradeoff isn't worth it for your use case, the default
(no extra flags) is a reasonable choice too: you're relying on Docker's
own container boundary instead of bubblewrap's tighter, path-scoped one.

This was all verified for real in this project's own development
(built the image, ran it both with and without those flags, against a real
local model server on the host, with a real file write landing in the
host-mounted `/workspace`) -- not just reasoned about.

## Architecture

```
coding_agent/
  Dockerfile           see "Running in Docker"
  deps.py              AgentDeps: sandbox root + confirm() hook + skills/active_skill, shared path_is_within()
  tools.py             read_file, write_file, edit_file, list_dir, search_files, run_shell,
                       list_skills, use_skill, list_skill_files, read_skill_file
  sandbox.py           wrap_command(): wraps a shell command in bwrap/sandbox-exec for run_shell
  skills.py            discover_skills(): scans a directory for (optionally namespaced) SKILL.md files
  models.py            resolve_model(): turns --model/--base-url/--api-key into a model pydantic-ai can run
  agent.py             build_agent(model) -> pydantic_ai.Agent; also the allowed-tools gating hook
  persistence.py       save/load conversation history (JSON) so sessions can be resumed
  cli.py               argparse entry point: one-shot run or interactive REPL (readline editing/history)
  download_model.py    coding-agent-download-model: fetches a GGUF into models/
  setup_llama_cpp.py   coding-agent-setup-llama-cpp: clones+builds llama-server into vendor/
  quickstart.py        coding-agent-quickstart: wires the above two + starting the server + coding-agent into one command
```

pydantic-ai's `Agent` already provides the ReAct loop (call the model, run
any tool calls it asks for, feed results back, repeat until it answers in
text), the multi-provider model abstraction, and a per-tool `prepare` hook
(used for `allowed-tools` gating), so this project only needs to supply the
tools, the sandboxing/confirmation policy, and a CLI.

Risky tools (`write_file`, `edit_file`, `run_shell`) call
`ctx.deps.confirm(action, detail)` before doing anything; a decline raises
`ModelRetry`, which pydantic-ai turns into a tool-error result the model
sees and can react to (e.g. explain why it couldn't proceed). Every tool
error the model could plausibly act on (bad path, bad argument, permission
denied, a binary file where text was expected, ...) raises `ModelRetry`
rather than letting the underlying exception escape -- pydantic-ai's tool
dispatch only catches `ModelRetry`, so anything else crashes the whole run;
the REPL also wraps each turn in a last-resort `try`/`except` so a bug
surfacing some other way still doesn't kill the whole interactive session.

## Tests

```bash
uv run pytest
```

Tests run fully offline (no network, no API key, no Docker/container
runtime of their own): `tests/test_tools.py` exercises the tools directly
against a throwaway `RunContext` — including the sandbox tests, which run
real `bwrap`/`sandbox-exec` subprocesses and are skipped automatically on a
host with neither — `tests/test_sandbox.py` covers `sandbox.py`'s own
logic, including the regression this project hit running inside Docker:
`bwrap` can be installed but still unable to create namespaces (e.g. no
extra capabilities granted to the container), which used to be
misdetected as "available" and fail outright instead of falling back to
the documented unsandboxed-with-warning behavior. `tests/test_skills.py`
exercises skill discovery/parsing
(including namespacing, `allowed-tools`, CRLF, and the YAML
boolean-coercion edge case) against real temp `SKILL.md` files,
`tests/test_cli.py` covers the confirmation prompt, argument parsing, and
the REPL history persistence round-trip (the readline editing itself was
verified separately, driving the real REPL inside a pty, since it needs an
actual terminal -- not part of the automated suite),
`tests/test_download_model.py`/`tests/test_setup_llama_cpp.py`/
`tests/test_quickstart.py` cover those scripts' pure logic and early-exit
paths (not an actual download/clone/build/server-start, which
`coding-agent-download-model`/`coding-agent-setup-llama-cpp`/
`coding-agent-quickstart` were instead run for real, repeatedly, to verify
end-to-end — see git history), and `tests/test_agent.py` drives the real `Agent` loop with pydantic-ai's
`FunctionModel` — a scripted fake model — so the agentic loop (tool
dispatch, confirmation, history resumption, skill loading, `allowed-tools`
gating) is verified without any network call or API key.

# Kanerva for OpenCode

Long-term memory for OpenCode. Notes from earlier sessions come back when they matter, under a hard token budget, with no LLM calls and no data leaving your machine.

Tested on OpenCode 1.19 and 2.2. Needs [uv](https://docs.astral.sh/uv/) or `python3` with NumPy.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/katolikov/kanerva/main/install.sh | sh -s -- opencode
```

The script clones Kanerva to `~/.kanerva/src` and adds a small loader to `~/.config/opencode/plugins/`. Restart OpenCode and you are done. To update, run it again. To remove it, delete `~/.config/opencode/plugins/kanerva.ts`.

On V2 you can also install it as a package:

```bash
opencode plugin add 'github:katolikov/kanerva#main::path:plugins/opencode'
```

Or point your config at a checkout:

```jsonc
// opencode.jsonc (V2)
{ "plugins": ["/path/to/kanerva/plugins/opencode"] }
```

## What you get

- **Context on every request.** Notes from earlier sessions are added to the system prompt, for the session and for each prompt.
- **Notes about files.** When a session first reads or edits a file, notes that name it are held for the next model request. Run on 2.2.4 with a stub model, where they arrive one request after the file is read.
- **Automatic capture.** Edits, test commands and compaction summaries are stored as you work. Secrets are redacted first.
- **A session without memory.** Ask for one in a prompt, with `kanerva off` or in your own words, and the notes held for the session are dropped at once. `kanerva on` brings them back. See the [main README](../../README.md#a-session-without-memory).
- **New work from new results.** A prompt that asks for a benchmark, a measurement or research gets the notes on how the work is done here, and not the results of the last time. See the [main README](../../README.md#new-work-from-new-results). Run on 2.2.4 with a small real model behind a local bridge, eight sessions a case: asked for a research session, the results of earlier work reached the new report in 6 of 8 sessions on 0.8.1 and in none of 8 on this version, and a request to compare with them got them in 8 of 8 on both.
- **One memory a project.** OpenCode 2 serves every project from one background service, and tells each project's plugin about the sessions of all of them. The plugin acts on the sessions of its own project and on no others. Run on 2.2.4 with two projects under one service.
- **Ten tools.** `memory_search`, `memory_remember`, `memory_expand`, `memory_edit`, `memory_forget`, `memory_restore`, `memory_feedback`, `memory_pause`, `memory_maintain` and `memory_stats` are available to the model with no MCP setup.

## How the model learns to use it

The model is told without any setup: a few lines come with the notes of a session's start, and say to ask memory before searching the project, to check a note against the code, to produce the results of new work fresh and to fix a note that proves wrong. `KANERVA_GUIDE=0` leaves them out. The whole guide is one page at `~/.kanerva/USAGE.md`, if you want it in your config as well:

```jsonc
// opencode.json
{ "instructions": ["~/.kanerva/USAGE.md"] }
```

## Configuration

| Variable | Default | What it does |
|---|---|---|
| `KANERVA_EMBEDDER` | `minilm` | `off` stays lexical and downloads nothing. `multilingual` and `static` use other models. See the [main README](../../README.md#minilm). |
| `KANERVA_PROMPT_BUDGET` | `600` | Tokens injected per prompt. |
| `KANERVA_SESSION_BUDGET` | `400` | Tokens injected at session start. |
| `KANERVA_FILE_BUDGET` | `150` | Tokens of notes when a session first touches a file. `0` turns this off. |
| `KANERVA_INJECT` | on | Set to `0` to give no session any notes. Notes are still saved, and the tools still answer. |
| `KANERVA_GUIDE` | on | Set to `0` to leave out the lines that tell the model how to use memory. |
| `KANERVA_GATE` | on | Set to `0` to inject even when the store looks unable to answer a prompt. |
| `KANERVA_HOME` | `~/.kanerva` | Where the database lives. |
| `KANERVA_WRAPUP` | on | Set to `0` to stop asking the model for a note when a session with real work ends. It arrives as one synthetic message. `opencode run` exits before it starts, so this needs the TUI or a server. |
| `KANERVA_COMMAND` | auto | Command that starts Kanerva, such as `uvx kanerva`. |
| `KANERVA_TIMEOUT_MS` | `20000` | Give up on a memory call after this long. |

The plugin looks for `KANERVA_COMMAND`, then a `kanerva` command on your `PATH`, then runs its bundled copy through `uv` or `python3`. If memory ever fails, OpenCode carries on without it.

## Troubleshooting

- **`opencode run` hangs in a script.** Without a terminal it waits for the end of stdin, with or without this plugin. Add `< /dev/null`.
- **The first session has no `memory_*` tools.** The MCP server is still starting. They are there from the next model call.

## Development

```bash
npm test
npm run typecheck
```

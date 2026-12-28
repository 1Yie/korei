# korei

A small, product-neutral runtime for LLM agents: it drives a model through tool
calls and knows nothing about your workspace, sandbox or UI. You bring the
tools and the rules; korei runs the loop.

## Crates

Directories under `crates/` use short names. The [workspace manifest](Cargo.toml)
declares the paths for dependencies between crates. Cargo consumers keep the
`agent-*` package names and the corresponding `agent_*` Rust imports.

| Package                                   | Responsibility                                                          |
| ----------------------------------------- | ----------------------------------------------------------------------- |
| [`agent-kernel`](crates/kernel/README.md) | Agent loop, tool dispatch, permissions, compaction, hooks and subagents |
| [`agent-llm-core`](crates/llm-core/)      | `LlmProvider`, messages, streaming chunks, retries and sampling         |
| [`agent-tool`](crates/tool/)              | Tool contract including `ToolSpec`, `ToolContext` and `Commit`          |
| [`agent-ipc`](crates/ipc/)                | Events, commands and wire codec                                         |
| [`agent-testkit`](crates/testkit/)        | Scripted provider for tests                                             |

## Extending it

The kernel exposes a few seams instead of features: `TurnPolicy`,
`PluginRouter`, `SubagentHost`, `TodoStorage` and `BatchProfile`. Provider
implementations, tool packages and sandboxing live outside the kernel; see
[korei-ext](https://github.com/1Yie/korei-ext) for ready-made tools.

The [documentation map](docs/README.md) locates package contracts and project
documents.

## License

MIT

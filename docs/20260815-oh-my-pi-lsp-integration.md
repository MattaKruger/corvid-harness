# Oh My Pi LSP integration

Oh My Pi exposes LSP as the discoverable `lsp` agent tool. The implementation entry point is
`packages/coding-agent/src/lsp/index.ts`; registration and feature gating are in
`packages/coding-agent/src/tools/index.ts`; the model-facing instructions are in
`packages/coding-agent/src/prompts/tools/lsp.md`. The authoritative module map is in the
[OMP LSP tool reference](omp://tools/lsp.md).

## Agent contract and admission

The tool accepts `action` values for diagnostics, navigation (`definition`, `references`,
`hover`, `type_definition`, `implementation`), symbols, renames, code actions, status,
reload, capabilities, and raw requests. Position-based calls take a 1-indexed `line` and an
optional `symbol`; `symbol` can be `name#N` to select the Nth same-line occurrence. `request`
uses `query` as the LSP method and accepts a JSON `payload`, while `rename` and `rename_file`
require `new_name`. The full input and output schema is documented in
[OMP LSP tool reference, Inputs and Outputs](omp://tools/lsp.md).

`createTools()` registers `lsp: LspTool.createIf`; it is omitted if `session.enableLsp === false`
or `lsp.enabled` is false. Restricted sessions disable LSP by default, and an explicitly
re-enabled restricted session remains read-only. The tool requests read approval for inspection
operations and write approval for `rename`, `rename_file`, `code_actions`, `reload`, and raw
`request`, even where the immediate call happens to be non-mutating. SDK embedders enable LSP by
default, but can set `enableLsp: false`; `restrictToolNames: true` also disables ambient LSP
unless it is deliberately enabled. [OMP LSP tool reference, Flow and Outputs](omp://tools/lsp.md)
and [OMP SDK, Built-ins and filtering](omp://sdk.md#tools-and-extension-integration).

Use a concrete file for file-scoped actions. `file: "*"` has workspace meaning only for
diagnostics, symbols, and reload; `status` ignores `file`. For definition, references, and
rename against a project-aware server, providing `line` without `symbol` is rejected. The raw
request form chooses the primary non-linter server for its file, or the first configured
non-linter server without a file; a supplied `payload` is sent verbatim, so callers own its LSP
method parameters. [OMP LSP tool reference, Modes / Variants and Notes](omp://tools/lsp.md).

## Configuration, discovery, and selection

`packages/coding-agent/src/lsp/config.ts` builds `LspConfig` from
`packages/coding-agent/src/lsp/defaults.json` plus JSON or YAML overrides. It searches home,
plugin, user-agent, project configuration-directory, and project-root locations, with the
project root highest precedence. The normal project-specific file is
`<cwd>/.omp/lsp.json`; user-wide preferences belong in the active agent directory's `lsp.json`.
Overrides are shallow per server, and an object field such as `settings` or `initOptions`
replaces the lower-precedence object rather than being deep-merged. [OMP LSP configuration,
Config file locations](omp://lsp-config.md#config-file-locations).

With no non-empty server override, OMP auto-detects built-ins only when both conditions hold:
a configured `rootMarkers` entry exists directly in the cwd and the configured executable
resolves from supported project-local bin locations or `PATH`. Detection does not walk parent
directories. A custom server must provide `command`, `fileTypes`, and `rootMarkers`; optional
fields include `args`, `languageId`, handshake `initOptions`, post-initialize `settings`,
`disabled`, `isLinter`, and server-specific capability flags. Invalid definitions and unreadable
or malformed config files are ignored while the loader continues. [OMP LSP configuration,
Auto-detection](omp://lsp-config.md#auto-detection) and [ServerConfig fields](omp://lsp-config.md#serverconfig-fields).

For a file, `getServersForFile()` matches extension or exact basename and puts primary servers
before linters. `LspTool` excludes linter-only/custom-client servers from navigation and refactor
routes through `getLspServersForFile()` and `getLspServerForFile()`. Diagnostics alone queries
both ordinary LSP servers and custom linter clients. `status` distinguishes configured-but-not-
started servers from live clients, while `capabilities` starts selected non-linter servers and
prints their negotiated capability objects. [OMP LSP tool reference, Flow and Modes / Variants](omp://tools/lsp.md).

## Startup, transport, and requests

`getConfig()` caches the configuration per cwd and sets the idle-client policy. Workspace
`reload` clears this cache and rebuilds it; a file-specific reload keeps the cached server list.
`getOrCreateClient()` caches clients by `command:cwd`. Its normal shared path asks the broker
project mux for a transport, then falls back to a private `ptree.spawn()` process if the mux is
unavailable. An installed external `lspmux` wrapper takes precedence. The client starts its
reader, sends `initialize`, stores server capabilities, and then sends `initialized`.
`packages/coding-agent/src/lsp/client.ts` owns this JSON-RPC lifecycle; `lspmux.ts` and
`mux/daemon.ts` own the multiplexed path. [OMP LSP tool reference, Flow](omp://tools/lsp.md).

The reader resolves responses, stores `publishDiagnostics`, tracks `$/progress` while a project
loads, replies to `workspace/configuration`, and routes server-originated `workspace/applyEdit`
through `applyWorkspaceEdit()`. File-scoped requests call `ensureFileOpen()` first. `sendRequest()`
assigns JSON-RPC ids and sends `$/cancelRequest` when the action signal aborts. Tool timeouts
default to 20 seconds and are clamped to 5–300 seconds; the client request default is 30 seconds.
[OMP LSP tool reference, Flow and Limits & Caps](omp://tools/lsp.md).

The SDK exposes discovered servers as `lspServers` only for UI sessions. With the default
`lsp.lazy: true`, UI startup discovers applicable servers but reports them as `available` without
spawning them; the first LSP request or matching edit/write cold-starts the server. Warmup needs
`enableLsp`, `hasUI`, and `lsp.lazy: false`; print, script, RPC, and ACP sessions skip it.
[OMP SDK, Startup performance](omp://sdk.md#startup-performance).

## Reads, mutations, and safe use

Read actions return ordinary text results and `LspToolDetails`; empty navigation results are
marked `useless` for compaction. Many validation and availability failures are text results with
`success: false`, while caller aborts remain aborts. A missing server, invalid raw JSON payload,
missing required fields, or an invalid symbol location must therefore be handled from the result,
not assumed to throw. [OMP LSP tool reference, Outputs and Errors](omp://tools/lsp.md).

`rename` and `rename_file` apply by default. Pass `apply: false` to inspect a formatted
`WorkspaceEdit` before changing files. `code_actions` lists by default; application requires both
`apply: true` and a non-empty `query` selecting a zero-based action index or a case-insensitive
title substring. In list mode, `query` instead becomes the server-side `context.only` kind
filter. [OMP LSP tool reference, rename, rename_file, and code_actions](omp://tools/lsp.md).

`packages/coding-agent/src/lsp/edits.ts` applies `WorkspaceEdit` objects for direct rename/code-
action paths and for server `workspace/applyEdit` requests. A code action can first be resolved,
then apply its edit and run its optional `workspace/executeCommand`; a bare command only runs the
command. File rename is broader: it sends `workspace/willRenameFiles` to every matching
non-linter server, coalesces returned edits, renames the filesystem path, closes affected open
documents, and sends `workspace/didRenameFiles`. It rejects identical paths, a missing source,
an existing destination, and oversized directory renames. [OMP LSP tool reference, Flow,
rename_file, Side Effects, and Errors](omp://tools/lsp.md).

Safe agent usage follows from those rules: inspect `status` or `capabilities` when availability
is uncertain; run a read action or a preview first for an unfamiliar server; make an explicit
symbol selection for definition/references/rename; and use `apply: false` before a rename or
file rename whose full workspace impact has not been reviewed. A configuration change requires
workspace `reload` (omit `file` or use `"*"`) before the new discovery and routing rules take
effect. [OMP LSP tool reference, status, capabilities, rename, rename_file, and reload](omp://tools/lsp.md).

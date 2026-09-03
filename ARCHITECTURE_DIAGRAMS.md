# Architecture Diagrams Design Document

**Audience:** Solo developer (Corvid Harness harness)  
**Tooling:** Mermaid (text-based, version-control friendly)  
**Purpose:** Provide clear, maintainable visual references for harness architecture, data flow, and runtime behavior.

---

## 1. Overview

This document defines how to create, maintain, and evolve architecture diagrams for the Corvid Harness harness. Diagrams are:
- **Embedded in Markdown** — live in the codebase, versioned with code.
- **Text-based** — Mermaid syntax, no external files or tools needed.
- **Minimal but precise** — show structure and relationships; hide implementation detail.
- **Single-author** — no collaboration overhead; clarity for future handoff.

---

## 2. Diagram Types & When to Use Them

### 2.1 System Context Diagram
**Purpose:** Show the harness as a black box and its external dependencies.

**When to use:**
- Onboarding new readers (or future you).
- Clarifying what the harness *is* vs. what it *isn't* (§8 of SOUL).
- Documenting integration points with PydanticAI, the workspace, the shell.

**Scope:** Harness, users, external systems (PydanticAI runtime, file system, shell), data flowing between them.

**Example use:** README or architecture overview section.

---

### 2.2 Container Diagram
**Purpose:** Show major components (containers) of the harness and how they communicate.

**When to use:**
- Explaining the runtime structure (PydanticAI agent + tool harness + state + event log).
- Showing which pieces handle tool dispatch, state persistence, history management.
- Clarifying the separation between runtime and tools.

**Scope:** Major logical containers (e.g., Agent Runtime, Tool Registry, State Manager, Event Logger), their responsibilities, and sync/async communication.

**Example use:** Architecture README, design docs for subsystems.

---

### 2.3 Component Diagram
**Purpose:** Zoom into a single container and show its internal structure.

**When to use:**
- Documenting how the tool registry works (registration, lookup, execution).
- Explaining state machine transitions or history truncation logic.
- Breaking down the event log structure and replay semantics.

**Scope:** Internal modules, classes, or logical units within a container, plus their dependencies.

**Example use:** Detailed design docs for complex subsystems.

---

### 2.4 Sequence Diagram
**Purpose:** Show the flow of a specific interaction over time.

**When to use:**
- Documenting a user request → tool call → result → response flow.
- Explaining error handling paths (retry, adaptation, boundary enforcement).
- Clarifying asynchronous interactions (background commands, check/stop cycles).

**Scope:** Participants (user, agent, tool, runtime), messages, decisions, state changes.

**Example use:** Troubleshooting guides, implementation docs for tricky flows.

---

### 2.5 State Machine Diagram
**Purpose:** Show states and valid transitions.

**When to use:**
- Documenting tool lifecycle (ready, executing, succeeded, failed).
- Explaining background command states (running, stopped, terminated).
- Clarifying session or request state transitions.

**Scope:** States, transitions (triggers), guard conditions, entry/exit actions.

**Example use:** Behavior contracts, reliability design docs.

---

### 2.6 Data Flow Diagram
**Purpose:** Show how data moves through the harness.

**When to use:**
- Documenting how tool results flow back to the agent.
- Clarifying state updates and persistence.
- Showing where data validation, truncation, or filtering happens.

**Scope:** Data sources, transformations, stores, sinks.

**Example use:** Data integrity docs, caching/persistence strategy.

---

## 3. Best Practices

### 3.1 Clarity & Abstraction

- **One diagram, one story.** If a diagram tries to show everything, it shows nothing.
- **Hide implementation detail.** A component box should not list internal functions; it should label its responsibility.
- **Label edges with intent, not mechanism.** "Dispatches tool call" (intent) not "calls execute_tool()" (mechanism).
- **Use consistent terminology.** "Tool call," "result," "agent," "runtime" — define once, use consistently.

### 3.2 Naming & Orientation

- **Title:** Short, active: "Tool Dispatch & Error Handling Flow" not "System."
- **Nodes:** Use nouns for entities, labels for relationships.
- **Color:** Mermaid default is fine; do not invent a palette. Rely on box shape (rect = component, circle = actor, diamond = decision).

### 3.3 Maintenance

- **Keep diagrams close to code.** If a component moves or a flow changes, update the diagram immediately.
- **Version with commits.** Mermaid source is text; treat it like code.
- **Validate against reality.** Before committing a diagram, walk through the actual code path it claims to show.
- **Refresh cadence:** Review diagrams during refactors. If you change a subsystem significantly, re-diagram it.

### 3.4 Example Anchoring

- Use realistic names and labels from the actual codebase (file names, function names, component names).
- Show data shapes where it matters (e.g., "tool result: {success, output, error}").
- Avoid made-up examples; if you diagram something, ground it in what the harness actually does.

---

## 4. Mermaid Syntax Guidelines

### 4.1 General Rules

- Use **Markdown fenced code blocks** with `mermaid` language tag.
- **Embed in doc files** (README, design docs, architecture sections).
- Keep diagram width reasonable; break long flows into multiple diagrams if needed.
- Use `graph TD` (top-down) or `graph LR` (left-right) based on flow direction.

### 4.2 Node & Edge Conventions

**Nodes:**
- Rectangles (default): components, actors, systems.
- Circles: start/end points, actors.
- Diamonds: decisions, gates.
- Boxes with double brackets `[[text]]`: external systems.

**Edges:**
- Solid lines: synchronous, direct.
- Dashed lines: asynchronous, conditional, or error paths.
- Arrows: show direction of primary flow.
- Labels on edges: describe the interaction or data.

### 4.3 Example Structure

```mermaid
graph TD
    User["User Request"]
    Agent["Agent Runtime"]
    ToolReg["Tool Registry"]
    Tool["Tool Execution"]
    Result["Tool Result"]
    
    User -->|Request| Agent
    Agent -->|Dispatch| ToolReg
    ToolReg -->|Lookup & Call| Tool
    Tool -->|Result| Agent
    Agent -->|Response| User
```

---

## 5. Diagram Inventory

This section grows as you diagram the harness. Each entry should link to the diagram location and describe what it covers.

| Diagram | File | Type | Scope |
|---------|------|------|-------|
| (To be added) | | | |

---

## 6. Document Structure for Architecture

When documenting a subsystem or feature, use this structure:

1. **Overview** — one sentence: what is this, why does it exist?
2. **Responsibilities** — what does it do; what does it not do?
3. **Architecture Diagram** — visual structure (container or component level).
4. **Key Behaviors** — sequence diagrams or state machines for critical flows.
5. **Data Flow** — how data moves in and out.
6. **Error Handling** — what can go wrong; how is it handled?
7. **Implementation Notes** — file paths, key functions, trade-offs.

---

## 7. How to Iterate

### First Draft
- Sketch the diagram in Mermaid in a code block.
- Render locally or in a Markdown preview.
- Validate against actual code; refine.

### Integration
- Move the diagram into a relevant doc file (README, subsystem doc, design doc).
- Add a caption and link to related sections.
- Commit with the code changes it documents.

### Evolution
- When you refactor a component, update its diagram in the same commit.
- Add a note in the diagram's caption if it reflects a recent change ("Updated after [commit/PR]").

---

## 8. Quick Checklist: Before Committing a Diagram

- [ ] Diagram has a clear title (one story).
- [ ] Every node has a meaningful label.
- [ ] Every edge is labeled with intent, not mechanism.
- [ ] Diagram matches the actual code structure (spot-checked against files).
- [ ] Terminology is consistent with the harness docs (e.g., SOUL, codebase).
- [ ] Layout is readable; no crossings unless unavoidable.
- [ ] If it's a sequence diagram, the flow is realistic and complete.
- [ ] Diagram is embedded in a doc file, not a separate image.

---

## 9. Examples (To Be Created)

As you create diagrams, document them here with a brief description and link to the file where they live.

### Example 1: System Context
- **File:** (TBD)
- **Description:** The harness, user, PydanticAI runtime, workspace, and shell.
- **Diagram Type:** System Context

### Example 2: Tool Dispatch & Error Handling
- **File:** (TBD)
- **Description:** How a user request becomes a tool call; how errors surface and adapt.
- **Diagram Type:** Sequence

### Example 3: Tool Registry Structure
- **File:** (TBD)
- **Description:** How tools are registered, looked up, and executed.
- **Diagram Type:** Component

### Example 4: State & History Management
- **File:** (TBD)
- **Description:** How session state, history, and the event log interact.
- **Diagram Type:** Data Flow

---

## 10. Governance (Solo Dev Edition)

- **Review:** You review diagrams when you refactor; refactoring is when diagrams drift.
- **Update cadence:** Diagrams are updated in the same commit that changes the thing they describe.
- **Versioning:** Mermaid source is stored in Markdown; Git history is the audit trail.
- **Handoff:** If this harness changes hands, diagrams are the first thing the new author reads.

---

## Appendix: Mermaid Resources

- [Mermaid Documentation](https://mermaid.js.org/)
- [Mermaid Live Editor](https://mermaid.live/)
- Supported diagram types: flowchart, sequence, class, state, entity-relationship, user journey, git, and more.


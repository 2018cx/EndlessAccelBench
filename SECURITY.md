# Security & Benchmark Integrity Policy

EndlessAccelBench executes candidate Python solvers inside single-CPU air-gapped Harbor containers (`allow_internet = false`) and an AST-restricted subprocess sandbox (`eab.sandbox`).

## Reporting Sandbox Escapes or Certificate Loopholes

- **Sandbox or container escape vulnerabilities** (e.g., bypassing AST import/attribute restrictions, spawning hidden worker threads, or reading `/tests` during agent execution): Please report privately to **Halley-Lab** (`halleylab.ai@gmail.com`) rather than posting a public exploit PR. We will patch the verifier and credit your disclosure.
- **Task mathematical certificate loopholes or baseline defects** (e.g., an approximation shortcut that passes `verify()` without solving the underlying mathematical problem, or a hidden textbook one-liner): Open a **[Certificate / Task Challenge Issue](../../issues/new?template=certificate_challenge.yml)** so maintainers can audit and either tighten/supersede (`v2`) or `eab void` the affected task.

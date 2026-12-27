# No Unnecessary Comments

A strict guideline to keep code, config, and workflow files clean and self-documenting by removing unnecessary comments and never introducing new ones.

> **How to Apply This Rule (Required)**
>
> - **Never add new comments** that restate what the code or config already says (e.g., `# Local build & test`, `// Get user`, `# Install dependencies`).
> - **Remove existing unnecessary comments** whenever you touch or audit a file.
> - **Prefer self-documenting code** — clear names, small functions, and explicit types over explanatory comments.

---

## Remove (Unnecessary Comments)

- Restating the obvious or describing _what_ the next line does (`// increment counter`, `# Expose port`).
- Section dividers and banners (`// === Helpers ===`, `# --- Config ---`).
- Commented-out dead code, old snippets, or disabled config blocks (use Git history instead).
- Auto-generated or redundant JSDoc/TSDoc that just repeats parameter or return types.
- Notes explaining routine structure that filenames, variable names, or schemas already convey.

## Keep (Only When Truly Needed)

- **Why**, not _what_ — non-obvious invariants, workarounds for upstream bugs, or subtle race/ordering constraints.
- Required tool/runtime directives (e.g., `// @ts-expect-error`, `# eslint-disable-next-line`, shebangs `#!/usr/bin/env sh`, license headers).
- Security, performance, or deployment gotchas that cannot be expressed in code alone.

## Checklist

1. Scan modified files (and the target repo when auditing) for redundant, divider, or commented-out code comments.
2. Delete every unnecessary comment without changing behavior.
3. Verify the change doesn't break directives, shebangs, or builds/lint/tests.
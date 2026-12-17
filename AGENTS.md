cat << 'EOF' > Agents.md Antigravity.md
# Project: LLM From Scratch (Interactive Visualizer)
- Stack: Next.js (App Router), TypeScript (strict), Tailwind CSS. 100% client-side computation (no backend APIs).
- Pedagogical Anchor: Follows Sebastian Raschka's "Build a Large Language Model (From Scratch)" (Chapters 2, 3, and 5).
- Strict Rules:
  1. All math in `src/lib/transformer.ts` must be real, deterministic matrix/vector operations (dot products, scaling, causal masking, temperature softmax). Never hardcode fake attention weights.
  2. Keep UI fast, tactile, and intuitive for high school/middle school learners, with an optional toggle to inspect the corresponding PyTorch code.
  3. Build and verify one file at a time.
EOF


<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

<!-- BEGIN:nextjs-agent-upgrade -->

## Next.js upgrade reminders

Upgrade reminders emitted by this project's installed Next.js CLI during `next dev` or `next build` are part of the `experimental.agentUpgrade` workflow. Follow these reminders' instructions while respecting user instructions declining upgrades.

<!-- END:nextjs-agent-upgrade -->

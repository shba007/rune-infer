# Minimal Monochrome UI/UX Icon Guideline

A reusable rule ensuring every app interface stays crisp, consistent, and accessible by eliminating emojis and using minimal, filled, monochrome vector icons.

> **How to Apply This Rule (Required)**
>
> - **Zero emojis in app UI/UX:** Never use Unicode emojis (`🌙`, `☀️`, `🔔`, `✅`, `⚠️`, `🚀`, etc.) in UI buttons, labels, headers, toggles, empty states, toasts, or status badges.
> - **Filled, minimal, monochrome icons only:** Replace every emoji with a clean, solid-filled SVG icon using `fill="currentColor"` so it automatically adapts to light/dark themes.
> - **Match the brand geometry:** Follow the project's monochrome `#000000` / `#FFFFFF` design language with strictly **sharp corners** or **fully rounded (circular)** silhouettes — avoid half-rounded clutter or multi-color icon packs.

---

## 1. Icon Requirements

- **ViewBox & sizing:** Use a uniform square `viewBox="0 0 24 24"` and size via CSS utility classes (`w-4 h-4`, `w-5 h-5`, etc.) with `shrink-0`.
- **Single-color fill:** Use `fill="currentColor"` (no hardcoded multi-color fills, no gradients, no drop shadows).
- **Accessibility:** Add `aria-hidden="true"` to decorative icons paired with visible text labels; for icon-only buttons, always provide a descriptive `aria-label` and `title`.
- **Consistent optical weight:** Keep icons solid/filled and geometrically simple so they remain legible at `16px–24px`.

---

## 2. Example Replacements

|  Instead of Emoji  | Use Minimal Filled SVG Icon (`viewBox="0 0 24 24"`)            |
| :----------------: | :------------------------------------------------------------- |
| `☀️` (Light mode)  | Solid sun circle with short crisp rays (`fill="currentColor"`) |
|  `🌙` (Dark mode)  | Solid crescent moon (`fill="currentColor"`)                    |
|   `🔔` (Notify)    | Solid minimal bell (`fill="currentColor"`)                     |
| `✅` / `❌` / `⚠️` | Solid check, cross, or triangle glyph (`fill="currentColor"`)  |

```vue
<!-- Good: filled minimal monochrome icon with accessible label -->
<button type="button" class="inline-flex items-center gap-2">
  <svg
    viewBox="0 0 24 24"
    fill="currentColor"
    aria-hidden="true"
    class="w-4 h-4 shrink-0"
  >
    <path d="M12 2a6 6 0 0 0-6 6v3.586l-1.707 1.707A1 1 0 0 0 5 15h14a1 1 0 0 0 .707-1.707L18 11.586V8a6 6 0 0 0-6-6Zm0 20a3 3 0 0 0 2.816-2H9.184A3 3 0 0 0 12 22Z" />
  </svg>
  <span>Notify</span>
</button>
```

---

## 3. UI/UX Consistency Rules

- Prefer pure black (`#000000`) and pure white (`#FFFFFF`) high-contrast surfaces where monochrome styling is adopted.
- Follow Nuxt-style restrained rounding for UI elements: `rounded-sm` (`4px`) for micro-badges/version chips, `rounded-md` (`6px`) for buttons, inputs, and CLI bars, `rounded-lg` (`8px`) for cards and bento containers, and `rounded-full` for announcement pills. _(Keep brand marks/logos strictly sharp or circular per `rules/SYNC-LOGO.md`.)_
- Never mix emojis and SVG icons inside the same view or component.

---

## 4. Verification Checklist

- [ ] No Unicode emojis remain in `src/` templates, components, or UI strings.
- [ ] All UI icons are filled, minimal, monochrome (`fill="currentColor"`).
- [ ] Decorative icons include `aria-hidden="true"`; icon-only buttons include `aria-label` and `title`.
- [ ] Icons render crisply in both light and dark modes.
- [ ] `bun run lint`, `bun run test:unit`, and `bun run build` all pass.
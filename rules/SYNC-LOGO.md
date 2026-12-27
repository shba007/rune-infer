# Single-Source-of-Truth Logo & Icon Guideline

A reusable rule for managing a single canonical brand logo and generating every web, PWA, desktop, and mobile icon from it so nothing ever drifts or conflicts across the codebase.

> **How to Apply This Rule (Required)**
>
> - **One canonical file only:** `public/logo.svg` is the **sole source of truth**. Never hand-edit any generated PNG, ICO, ICNS, or copy of `logo.svg`.
> - **Every derived file must be generated from `public/logo.svg`**, including `app/assets/icons/logo.svg`, `public/logo.png`, `public/favicon.ico`, `public/pwa/icon-*.png`, and (if present) `src-tauri/icons/*` and Android mipmaps.
> - **Verify zero stale/conflicting logos** remain (e.g., template marks, mismatched colors, or old `favicon.ico` files).
> - **Always update the `svg` first, then run the sync steps below** whenever the brand mark changes.

---

## 1. Canonical Logo & Brand Geometry Requirements (`public/logo.svg`)

Keep the source SVG simple, clean, and generator-friendly:

- **Square canvas:** `width="512" height="512" viewBox="0 0 512 512"` (or `128×128` — always `1:1` aspect ratio).
- **Safe padding:** Leave ~6–10% transparent padding around the mark so rounded corners, maskable PWA icons, and iOS/Android launchers never clip it.
- **No external dependencies:** No `<image>` links, web fonts, or `<filter>` effects that break in headless rasterizers (`sharp`, `tauri icon`, SVG icon bundlers).
- **Pure monochrome palette:** Use strictly `#000000` (black) and `#FFFFFF` (white) — no gradients, neon accents, or muddy near-black borders. For standalone marks on dark surfaces, invert cleanly via CSS (`dark:invert`) or generate an inverted white variant where a solid dark background is required (such as maskable PWA icons).
- **Strict logo geometry (no half-rounded squircles):** For **brand marks / logos**, choose **either** razor-sharp corners (zero border radius, crisp architectural polygons) **or** fully rounded geometry (true circles / pills). _(UI components follow the restrained Nuxt-style radius system documented in `rules/UI-ICONS.md`.)_
- **Explicit fills:** Use clean vector `<path>` / `<polygon>` / `<circle>` elements with explicit hex fills (`#000000` or `#FFFFFF`) so both light and dark surfaces render predictably.

---

## 2. File Ownership Map (What Lives Where)

| Path                                                      | Role                                                                 | Source / How It's Updated                                                    |
| :-------------------------------------------------------- | :------------------------------------------------------------------- | :--------------------------------------------------------------------------- |
| **`public/logo.svg`**                                     | **Canonical source of truth**                                        | Edited directly by hand / designer                                           |
| `app/assets/icons/logo.svg`                               | Local icon collection (`@nuxt/icon`) & `AppInstallPrompt`            | Copied verbatim from `public/logo.svg`                                       |
| `public/logo.png`                                         | Raster fallback (`<img>`, README, OG fallback)                       | Generated (`512×512` PNG) from `public/logo.svg`                             |
| `public/favicon.ico`                                      | Browser tab icon                                                     | Generated from `public/logo.svg` (or copied from `src-tauri/icons/icon.ico`) |
| `public/pwa/icon-{48,72,96,128,192,384,512}.png`          | Standard PWA manifest icons (`purpose: 'any'`)                       | Generated from `public/logo.svg` (transparent bg)                            |
| `public/pwa/icon-maskable-{48,72,96,128,192,384,512}.png` | Maskable PWA icons (`purpose: 'maskable'`)                           | Generated from `public/logo.svg` (~20% padding on solid brand/theme bg)      |
| `src-tauri/icons/*`                                       | Desktop (`32`, `64`, `128`, `128@2x`, `icon.ico`, `icon.icns`, Appx) | Generated via `bunx @tauri-apps/cli icon ./public/logo.svg`                  |
| `src-tauri/icons/ios/*`                                   | iOS launcher icons                                                   | Generated via `bunx @tauri-apps/cli icon ./public/logo.svg`                  |
| `src-tauri/gen/android/app/src/main/res/mipmap-*/*`       | Android launcher icons (standard, round, foreground)                 | Generated via `bunx @tauri-apps/cli icon ./public/logo.svg`                  |

---

## 3. Sync Workflow (Run After Any Logo Change)

### Step 1: Copy canonical SVG to `app/assets/icons/logo.svg`

```bash
cp ./public/logo.svg ./app/assets/icons/logo.svg
```

### Step 2: Generate Tauri Desktop, iOS & Android Icons (if `src-tauri/` exists)

```bash
bunx @tauri-apps/cli icon ./public/logo.svg
cp ./src-tauri/icons/icon.ico ./public/favicon.ico
```

### Step 3: Generate `public/logo.png` and All PWA Icons (Using `sharp`)

Run a small script (already available via `@nuxt/image` / `sharp` in `node_modules`):

```js
import sharp from 'sharp'
import { copyFileSync, mkdirSync } from 'node:fs'

const SRC = 'public/logo.svg'
const THEME_BG = '#00A5E9' // match pwa.manifest.background_color in nuxt.config.ts
const SIZES = [48, 72, 96, 128, 192, 384, 512]

mkdirSync('public/pwa', { recursive: true })

// 1. Keep app/assets/icons/logo.svg in sync
copyFileSync(SRC, 'app/assets/icons/logo.svg')

// 2. Raster public/logo.png (512x512)
await sharp(SRC).resize(512, 512).png().toFile('public/logo.png')

// 3. Standard PWA icons (transparent background)
for (const size of SIZES) {
  await sharp(SRC).resize(size, size).png().toFile(`public/pwa/icon-${size}.png`)
}

// 4. Maskable PWA icons (padded to 65% inside solid theme background)
for (const size of SIZES) {
  const inner = Math.round(size * 0.65)
  const mark = await sharp(SRC).resize(inner, inner).png().toBuffer()
  await sharp({
    create: { width: size, height: size, channels: 4, background: THEME_BG },
  })
    .composite([{ input: mark, gravity: 'center' }])
    .png()
    .toFile(`public/pwa/icon-maskable-${size}.png`)
}

console.log('Logo & PWA icons synced from', SRC)
```

> **Tip:** Save this as `scripts/sync-logo.mjs` and add `"logo:sync": "node scripts/sync-logo.mjs"` to `package.json` if you expect frequent brand updates.

---

## 4. Codebase Usage Rules (Prevent Conflicts)

- **In Vue/Nuxt templates:**
  - Prefer `<NuxtIcon name="local:logo" />` (reads `app/assets/icons/logo.svg`) for inline UI marks, or `<img src="/logo.svg" alt="App logo" />` when you want a static vector URL.
  - Use `/logo.png` only where a raster image is strictly required (e.g., emails, legacy OG consumers, or README fallbacks).
- **In `nuxt.config.ts`:**
  - `pwa.manifest.theme_color` and `background_color` should match the maskable icon background (`THEME_BG` above).
  - Never list icon sizes in `pwa.manifest.icons` that weren't generated in Step 3.
  - Set `app.head.link` / `useHead` favicon strictly to `/favicon.ico` (plus optional `<link rel="icon" type="image/svg+xml" href="/logo.svg">`).
- **In `README.md`:**
  - Point the header logo to `https://raw.githubusercontent.com/<owner>/<repo>/main/public/logo.svg` (or `public/logo.png`).
- **In `AppInstallPrompt.vue`:**
  - Import from `~/assets/icons/logo.svg` (which is synced from `public/logo.svg`).

---

## 5. Verification Checklist

- [ ] `public/logo.svg` and `app/assets/icons/logo.svg` are byte-for-byte identical.
- [ ] `public/logo.png` visually matches `public/logo.svg` (no old template mark).
- [ ] `public/favicon.ico` matches the brand mark.
- [ ] Every file listed in `pwa.manifest.icons` exists in `public/pwa/` and matches the brand mark (both `any` and `maskable`).
- [ ] Every icon under `src-tauri/icons/` and `src-tauri/gen/android/.../mipmap-*` matches `public/logo.svg` (if `src-tauri/` exists).
- [ ] No stale template logos remain anywhere in `public/`, `app/assets/`, or `src-tauri/`.
- [ ] After rebuilding (`bun run build` / `docker compose up -d --build`), verify the browser tab favicon, header/landing logo, and PWA manifest icons all match.
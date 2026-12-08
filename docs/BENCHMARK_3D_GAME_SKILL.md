# WarpGrid Standard 3D Game Benchmark Skill (`WarpRunner 3D`)

Build a single-file, zero-dependency, playable 3D arcade runner game called **WarpRunner 3D** inside ONE complete `<!DOCTYPE html>` document (HTML + CSS + inline JS only; NO external URLs, CDNs, fonts, or libraries).

## 1. Visual & 3D Rendering Requirements
- Full-viewport `<canvas id="game">` rendered at 60 FPS via `requestAnimationFrame` with clamped `dt = Math.min(rawDt, 0.05)`.
- Real 3D perspective projection (3D camera space → 2D screen space) using explicit camera FOV, aspect ratio, and near-plane guard (`z > near`, never divide by zero or render behind camera).
- Render a 3D perspective grid track (3 lanes: `x ∈ {-2, 0, +2}`), a 3D player craft (wireframe or shaded 3D prism/box), and incoming 3D cuboid obstacles moving toward the camera (`z` decreasing toward `0`), depth-sorted back-to-front.
- Minimal HUD showing: Score, Speed, FPS, Game Over overlay, and Restart hint (`R` or `Space`).

## 2. Controls & Gameplay
- `ArrowLeft` / `KeyA`: move left 1 lane (clamped to `[-2, +2]`).
- `ArrowRight` / `KeyD`: move right 1 lane (clamped to `[-2, +2]`).
- `Space` / `ArrowUp` / `KeyW`: jump with gravity (`y >= 0`, `vy` impulse, ground clamp at `y = 0`).
- `KeyP`: toggle pause.
- `KeyR` (or `Space` when `gameOver`): cleanly reset score, position, obstacles, and speed.

## 3. Mandatory Deterministic Verification API (`window.WG3D`)
Expose `window.WG3D` with these exact methods so automated math/functional benchmarks can verify the engine headlessly:
- `project3D(x, y, z, width, height)` → returns `{ sx, sy, scale, visible }` (`visible: false` if `z <= near`, finite numbers otherwise).
- `checkAABB(a, b)` → exact 3D axis-aligned bounding-box intersection test for `{ x, y, z, hw, hh, hd }` (center + half-extents), returning `boolean`.
- `reset(seed)` → deterministic PRNG reset (`seed` integer), sets `score = 0`, `gameOver = false`, `paused = false`, `player = { lane: 0, x: 0, y: 0, vy: 0 }`, clears/seeds obstacles, returns `getState()`.
- `step(dt, input)` → advances physics, obstacle motion/spawning, 3D AABB collision, and scoring by `dt` seconds (`input` optional `{ left, right, jump }`), returning `getState()`.
- `getState()` → returns `{ score, speed, time, gameOver, paused, player: { lane, x, y, vy }, obstacles: [...] }`.

## 4. Output Format
Return ONLY the complete single-file HTML wrapped in a single ```html ... ``` code block.

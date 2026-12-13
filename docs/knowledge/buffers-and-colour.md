---
sources:
  - cpu_rasteriser/src/grid.rs
  - cpu_rasteriser/src/framebuffer.rs
  - cpu_rasteriser/src/depthbuffer.rs
  - cpu_rasteriser/src/colour.rs
  - cpu_rasteriser/src/renderer.rs
  - cpu_rasteriser/src/tile.rs
  - cpu_rasteriser/src/graphics/fragment.rs
verified: 15526e2
---

# Buffers, colour and blending

## `FrameBuffer` and `DepthBuffer`

- **Visibility:** both are crate-private. The microbenchmarks reach them through the `internals` feature, which lifts the `expect(dead_code)` on accessors its re-exports make reachable; `blit_from` is `pub` so that the benches can call it through `internals`; the types are crate-private, so that gives users no access.
- **Layout:** both wrap a crate-private `Grid<T>` (`grid.rs`): a row-major `Vec` with a padded stride (see `simd.md` for the invariant), row access, a row-wise region copy (`blit_from`) and in-place `resize`. `FrameBuffer` stores `Colour`, so its layout is an array of structs (AoS). `DepthBuffer` stores `f32`.
- **Shared layout:** stride, indexing, `fill`, `resize` and region copies live once in `Grid`. The `*8_unchecked` accessors stay in each buffer, because they depend on the element type.
- **Planned layout change:** `FrameBuffer` carries a TODO to move to a struct-of-arrays layout (separate channel `Vec`s) for SIMD loads and stores. A shared abstraction must not block that. `Grid` is generic over its element, so a struct-of-arrays `FrameBuffer` can hold one `Grid<f32>` per channel.
- **Accessor families:**
  - Bounds-checked `get_pixel`/`set_pixel`. These ignore out-of-range writes and return `None` on out-of-range reads.
  - `index_unchecked`, plus `unsafe` single-element and 8-wide accessors.
  - `DepthBuffer::get`/`set_depth` panic outside the buffer, in every build. They check the logical size themselves, because the row padding is inside the allocation and `Grid::index` only `debug_assert`s the position.
- **Positions:** pixel positions are integers. `Fragment` and `FragmentSimd` carry signed screen positions, as `Rect` does, and `TileTarget`'s accessors subtract the tile's origin to give the buffers unsigned ones.
- **Dead accessors:** `set8_{r,g,b}_unchecked(_with_mask)` and `get8_{r,g,b}_unchecked` are used nowhere outside `framebuffer.rs`. The `g` and `b` setters write into the red channel ([#23](https://github.com/costott/cpu_rasteriser/issues/23)).
- **Resizing:** `resize` reuses the allocation where it is large enough and recomputes the stride. Existing contents become meaningless.
- **Reading pixels back:** `pixels_compact` and `pixels_u32` strip the padding into a new `Vec` on every call. `write_pixels` and `write_pixels_u32` write into the caller's slice without allocating; `write_pixels_u32` packs eight pixels at a time. Its clamp uses `f32x8::max` rather than `fast_max`, because only `max` picks the non-NaN operand on every target, so NaN becomes 0 as in `Colour::to_u32`.

## `RenderTarget`

A `RenderTarget<D>` is a `FrameBuffer`, plus a `DepthBuffer` when its attachment `D` is `Depth` (`with_depth()`) rather than `NoDepth`, the default. It is the only public way to get pixels out.

- **Depth attachment:** `D` is a marker in a `PhantomData`, and the buffer is an `Option` that is `Some` exactly when `D` is `Depth`, because only `new` and `with_depth` build a target. `DepthAttachment` is sealed by a private supertrait, which turns a pass's depth load operation into a `LoadOp<f32>`. `NoDepth`'s load operation is `Infallible`, so `Some` can't be written for it.
- **The sealed trait names no private type.** rustc counts a type in its signatures as reachable from outside the crate, so `DepthBuffer` there would leave its `expect(dead_code)`s unfulfilled.

## `Colour`

- **Format:** four `f32` channels, unclamped. HDR values are deliberate (commit `55bfb21`). Clamping happens only in `to_u32`, which packs `0xAARRGGBB` for minifb and softbuffer.
- **Arithmetic keeps the left-hand operand's alpha.** `Add`, `Sub`, `Mul<Colour>`, `Mul<f32>` and `Div<f32>` combine only r, g and b, and the result takes `self.a`. The comment in `colour.rs` says this is intended for blending. `scale_all` and `lerp` do touch alpha.
- **Byte order:** `from_u32` reads red from the **low** byte, so it is not the inverse of `to_u32` ([#22](https://github.com/costott/cpu_rasteriser/issues/22)).
- **`ColourSimd`:** a struct of four `f32x8` (r, g, b, a), with `splat` and `lerp`.

## Blending (`BlendState`, `BlendFactor`, `BlendOp`)

- **Formula:** `result = op(src · src_factor, dst · dst_factor)`. There are 10 factors and 5 operations. A pipeline without a blend state overwrites the destination.
- **Presets:** `BlendState::ALPHA_BLEND` and `ADDITIVE`. `ALPHA_BLEND` carries the comment `TODO: currently broken`.
- **The two paths disagree on alpha:**
  - Scalar `apply` uses `Colour` arithmetic, so its factors and the `Add`, `Subtract` and `ReverseSubtract` results follow the left-hand-alpha rule above. `Colour::WHITE - src` yields alpha 1 rather than `1 − src.a`. `Min` and `Max` take all four channels component-wise.
  - `apply_simd` computes all four channels arithmetically.
  - `blend_factor_resolve` and `blend_state_reverse_subtract` pin the arithmetic interpretation and currently fail against the scalar path ([#18](https://github.com/costott/cpu_rasteriser/issues/18)).
  - **Inferred:** this alpha handling is why `ALPHA_BLEND` is marked broken.
- **Destination with blending:** the scalar path reads the tile's current pixel (`unwrap_or(Colour::BLACK)`). The SIMD path reads 8 pixels unchecked.

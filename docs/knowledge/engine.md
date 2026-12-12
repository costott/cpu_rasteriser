---
sources:
  - engine/src/app.rs
  - engine/src/engine.rs
  - engine/src/input.rs
  - engine/src/components/camera.rs
  - engine/src/components/model.rs
  - engine/src/components/mesh.rs
  - engine/src/components/material.rs
  - engine/src/components/texture.rs
  - engine/src/loaders/values.rs
  - engine/src/loaders/obj.rs
  - engine/src/loaders/mtl.rs
verified: dbf2f0e
---

# Engine crate

The user-facing API is described in `engine/README.md`. This document covers internals.

## Backends (`engine.rs`)

- **Common interface:** `EngineBackend::run(app)` is implemented by `WinitEngine` (winit with a softbuffer surface) and `MinifbEngine`. Each backend owns the `Renderer` and a presentation `RenderTarget<Depth>`.
- **Frame flow:** compute `dt`, call `app.update(dt)`, then `app.render(&mut RenderContext)`, then `presentation_target.write_pixels_u32` packs the pixels straight into the window buffer without allocating.
- **Winit specifics:**
  - The presentation target starts at 640×360 whatever the window attributes say. It is resized on `resumed` and `Resized`. Zero-size resizes are ignored.
  - Rendering is driven by `RedrawRequested`, and `about_to_wait` requests the next redraw.
  - Raw `DeviceEvent::MouseMotion` supplies `InputEvent::MouseMotion`.
- **Minifb specifics:**
  - The loop runs at 60 FPS (`set_target_fps(60)`).
  - Input comes from polling. Key and button state is compared with the previous frame to synthesise press and release events.
  - The resize check runs every frame.
- **Input mapping:** both backends map only a fixed set of keys (arrows, WASD, Space, LeftShift, Escape) and mouse buttons to `InputKey`/`MouseButton`. Adding a key needs a change in both mappers.
- **Window state:** `Application::window_state` is applied every frame (cursor visibility and grab). Minifb ignores cursor grab.
- **Errors:** `run` returns an `EngineError`. A failure during startup is returned directly. winit reports failures inside its callbacks (creating the window, creating or resizing the surface, presenting a frame), which can't return errors: the backend stores the first one, asks the event loop to exit, and `WinitEngine::run` returns it once the loop has ended.

## `RenderContext` and `PresentedFrame` (`app.rs`)

`Application::render` must return a `PresentedFrame`. Only `PresentationPass::finish` can construct one (it has a private field). This is a compile-time proof that the presentation target was rendered.

The default `render` implementation does construct one without rendering. **Inferred:** it is a convenience for apps that don't render.

## Models, meshes and materials

- **`Model<V>`:** holds meshes and a `ModelTransform` (translation × rotation × scale).
- **Material ownership:** each `Mesh` holds its material as an `Option<Arc<Material>>`, so meshes can share one and a mesh can't name a material that doesn't exist. There is no model-wide material list.
- **Drawing:** `draw_calls` maps each mesh to a `DrawCall`, with per-mesh fragment uniforms from a closure. `draw_to_render_pass(_simd)` submits those draw calls and clones the vertex uniforms for each mesh.
- **Shading:** the engine ships no shaders. Examples define their own (Gouraud, Phong, post-processing, bloom).

## Textures (`texture.rs`)

- **Storage:** `Texture` holds `Arc<[Colour]>` in image row order. Row 0 is the top of the image.
- **UV mapping:** `TextureSampler` maps `v` to a row with `(1 − v)`, so the UV origin is the bottom-left.
- **Wrap modes:** `Repeat` uses `fract()`, which doesn't wrap negative coordinates ([#24](https://github.com/costott/cpu_rasteriser/issues/24)), and `Clamp` clamps to [0, 1].
- **Scalar sampling:** `sample` dispatches on wrap and filter mode at run time. The specialised `sample_linear_clamp` and `sample_nearest_clamp` skip that dispatch, and `sample_linear_clamp` reads texels unchecked.
- **SIMD sampling:** `sample_linear_clamp_simd` and `sample_nearest_clamp_simd` clamp, then gather 8 texels with scalar unchecked loads. The bilinear variant also clamps its `x1`/`y1` to the edge.
- **Why the unchecked reads are sound:** `Texture::new` panics unless both dimensions are between 1 and 2^24 and `pixels` holds exactly `width * height` texels. The upper limit keeps `width - 1` and `height - 1` exact in `f32`, so a UV clamped to [0, 1] never maps past the last texel. `Texture`'s fields are private and every size is set through `new`, and a `TextureSampler` holds a `Texture`, so sampling needs no check of its own. `from_image` tests the size first, to return `TextureError::UnsupportedSize` rather than panic.
- **Render targets as textures:** `Texture::from_render_target` copies a target's pixels into a texture, and `Texture::update_from` refills it with `write_pixels`. This is how multipass post-processing samples an earlier pass. `update_from` overwrites the storage in place only when the size is unchanged and `Arc::get_mut` shows no clone or sampler shares it, so a live sampler's pixels never change; otherwise new storage replaces it. Reuse across frames therefore needs one app-held `Texture` per place a target is sampled, with that place's samplers dropped before the next update: bloom samples `bloom_half` twice per frame and holds two. Engine-owned storage, so apps hold nothing, is [#32](https://github.com/costott/cpu_rasteriser/issues/32).

## Loaders

`load_obj` and `load_mtl` are hand-written parsers. They produce `Model<ObjVertex>` and `Vec<Material>`.

- **Errors:** `ObjError` and `MtlError` carry the 1-based line number of the failing statement and chain their causes through `source()`. A failed `mtllib` becomes `ObjError::MaterialLibrary`, which names the library that failed, over a boxed `MtlError` (unboxed, the error would exceed clippy's `result_large_err` limit), and a failed texture map becomes `MtlError::Texture` over the `TextureError`.
- **Unsupported statements** are skipped with a warning on stderr. A `usemtl` naming an unknown material warns too, and leaves the faces that follow without a material.
- **Materials in OBJ files:** names from every library share one namespace, in which the first definition of a name wins, following the specification's search order. The material in force belongs to the mesh being built and carries over to the next one, so only `usemtl` changes it.
- **Face vertices** must have all three indices (`v/vt/vn`). OBJ indices count from 1, so index 0 is reported as out of bounds.

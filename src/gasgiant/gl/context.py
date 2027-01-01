"""GL context acquisition and shader loading.

Headless (CLI, tests) and windowed (GUI attaches to the GLFW-created context)
modes produce the same GpuContext; everything above this layer is identical in
both. Kernels target #version 430 — nothing in the project needs more, and 430
is what Mesa llvmpipe in CI guarantees.

On macOS (whose OpenGL has no compute shaders) ``GpuContext.ctx`` is a
``gasgiant.gl.metal.MetalContext`` instead: same handles, native Metal
underneath, the same GLSL files translated at load time.
"""

from __future__ import annotations

import logging
import re
import sys
from importlib import resources

import moderngl
import numpy as np

from gasgiant.diagnostics import SourceMap, format_glsl_error

log = logging.getLogger(__name__)

GL_REQUIRE = 430

_INCLUDE_RE = re.compile(r'^\s*#include\s+"(?P<name>[^"]+)"\s*$')


class ShaderError(RuntimeError):
    pass


def gpu_backend() -> str:
    """"metal" on macOS, "opengl" everywhere else."""
    return "metal" if sys.platform == "darwin" else "opengl"


if gpu_backend() == "metal":
    from gasgiant.gl.metal import MetalContext, MetalError

    _COMPILE_ERRORS: tuple[type[Exception], ...] = (moderngl.Error, MetalError)
else:
    _COMPILE_ERRORS = (moderngl.Error,)


_FULLSCREEN_VS = """#version 430
out vec2 v_uv;
void main() {
    vec2 pos = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""


class FullscreenPass:
    """A fragment shader over a fullscreen triangle, rendered into an FBO."""

    def __init__(self, gpu: GpuContext, package: str, frag_name: str) -> None:
        source, smap = _load_flattened(package, frag_name, {})
        try:
            self.prog = gpu.ctx.program(vertex_shader=_FULLSCREEN_VS, fragment_shader=source)
        except _COMPILE_ERRORS as exc:
            raise ShaderError(
                f"compile failed for {package}/{frag_name}:\n{format_glsl_error(str(exc), smap)}"
            ) from exc
        self._vao = gpu.ctx.vertex_array(self.prog, [])

    def render(self, fbo: moderngl.Framebuffer) -> None:
        fbo.use()
        self._vao.render(moderngl.TRIANGLES, vertices=3)

    def release(self) -> None:
        self._vao.release()
        self.prog.release()


class GpuContext:
    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        # Compiled compute shaders are immutable and finite — cache them by
        # (package, name, defines) so repeated calls (e.g. the per-step run_*
        # helpers in a long sim loop) reuse one program instead of leaking a
        # fresh GL program object every dispatch.
        self._compute_cache: dict[tuple, moderngl.ComputeShader] = {}

    @classmethod
    def headless(cls) -> GpuContext:
        if gpu_backend() == "metal":
            ctx = MetalContext()
        else:
            ctx = moderngl.create_standalone_context(require=GL_REQUIRE)
        log.info(
            "headless GPU context: %s | %s",
            ctx.info.get("GL_VENDOR", "?"),
            ctx.info.get("GL_RENDERER", "?"),
        )
        return cls(ctx)

    @classmethod
    def attach(cls) -> GpuContext:
        """Attach to the current (window-owned) GL context."""
        window = moderngl.get_context()
        if gpu_backend() == "metal":
            return cls(MetalContext(window=window))
        return cls(window)

    # -- resources ---------------------------------------------------------

    def texture2d(
        self,
        size: tuple[int, int],
        components: int = 4,
        dtype: str = "f4",
        data: np.ndarray | None = None,
        linear: bool = False,
    ) -> moderngl.Texture:
        raw = data.tobytes() if data is not None else None
        tex = self.ctx.texture(size, components, data=raw, dtype=dtype)
        # Sim kernels read via texelFetch; default to NEAREST so accidental
        # hardware filtering (8-bit fractional weights) can't sneak in.
        # linear=True is for fields where filtering is correct (velocity,
        # one-shot derive sampling).
        mode = moderngl.LINEAR if linear else moderngl.NEAREST
        tex.filter = (mode, mode)
        tex.repeat_x = True
        tex.repeat_y = False
        return tex

    def ssbo(self, data: np.ndarray, binding: int) -> moderngl.Buffer:
        buf = self.ctx.buffer(np.ascontiguousarray(data, dtype=np.float32).tobytes())
        buf.bind_to_storage_buffer(binding)
        return buf

    def framebuffer(self, color_tex: moderngl.Texture) -> moderngl.Framebuffer:
        return self.ctx.framebuffer(color_attachments=[color_tex])

    def make_current(self) -> None:
        """Make this GL context current on the thread. Needed when other code
        created its own context in the meantime (e.g. an in-process CLI run):
        moderngl routes calls to whichever context is current, not to the one
        that owns the object."""
        self.ctx.mglo.__enter__()

    def clone_texture(self, src: moderngl.Texture) -> moderngl.Texture:
        """GPU-side copy (export snapshots: no CPU round-trip)."""
        dst = self.ctx.texture(src.size, src.components, dtype=src.dtype)
        dst.filter = src.filter
        dst.repeat_x = src.repeat_x
        dst.repeat_y = src.repeat_y
        fbo_src = self.ctx.framebuffer(color_attachments=[src])
        fbo_dst = self.ctx.framebuffer(color_attachments=[dst])
        self.ctx.copy_framebuffer(fbo_dst, fbo_src)
        fbo_src.release()
        fbo_dst.release()
        return dst

    def fullscreen_pass(self, package: str, frag_name: str) -> FullscreenPass:
        return FullscreenPass(self, package, frag_name)

    def lut_texture(self, lut: np.ndarray) -> moderngl.Texture:
        """(N, 4) or (rows, N, 4) float32 LUT -> Nx1 / NxROWS linear-filtered,
        clamped texture."""
        data = lut.astype(np.float32).tobytes()
        size = (lut.shape[0], 1) if lut.ndim == 2 else (lut.shape[1], lut.shape[0])
        tex = self.ctx.texture(size, 4, data=data, dtype="f4")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        return tex

    def read_texture(self, tex: moderngl.Texture) -> np.ndarray:
        """Texture -> (H, W, C) float32 array (synchronous; fine for one-shot export)."""
        dtype = {"f4": np.float32, "f2": np.float16}[tex.dtype]
        raw = np.frombuffer(tex.read(), dtype=dtype)
        h, w = tex.height, tex.width
        return raw.reshape(h, w, tex.components).astype(np.float32, copy=False)

    # -- shaders -----------------------------------------------------------

    def compute(
        self, package: str, name: str, defines: dict[str, str] | None = None
    ) -> moderngl.ComputeShader:
        """Load a compute shader from package data, expanding #include lines.

        Programs are cached by (package, name, defines): compiled shaders are
        immutable, so a long step loop reuses one program per kernel variant
        instead of compiling (and leaking) a new GL program on every dispatch.
        """
        key = (package, name, tuple(sorted((defines or {}).items())))
        cached = self._compute_cache.get(key)
        if cached is not None:
            return cached
        source, smap = _load_flattened(package, name, defines or {})
        try:
            prog = self.ctx.compute_shader(source)
        except _COMPILE_ERRORS as exc:
            raise ShaderError(
                f"compile failed for {package}/{name}:\n{format_glsl_error(str(exc), smap)}"
            ) from exc
        self._compute_cache[key] = prog
        return prog

    def release(self) -> None:
        self._compute_cache.clear()
        self.ctx.release()


def _load_flattened(package: str, name: str, defines: dict[str, str]) -> tuple[str, SourceMap]:
    smap = SourceMap()
    out: list[str] = []

    def canon(inc_name: str) -> tuple[str, str]:
        """Canonical (package, file) identity of an include target, matching
        _read_source's resolution ('pkg:file' is cross-package; a bare name
        resolves against the root package)."""
        if ":" in inc_name:
            pkg, base = inc_name.split(":", 1)
            return (pkg, base)
        return (package, inc_name)

    # Include-once guard (A2-7): the flattener had no include-guards or cycle
    # detection, so a circular include recursed forever and a duplicate include
    # (direct or diamond) emitted its text twice (redefining every symbol -> a
    # confusing compile error). Each file is emitted once; repeats are skipped
    # with a source-map span so later error lines still resolve correctly.
    seen: set[tuple[str, str]] = {canon(name)}

    def emit(lines: list[str], source_name: str) -> None:
        i = 0
        while i < len(lines):
            line = lines[i]
            m = _INCLUDE_RE.match(line)
            if m:
                inc_name = m.group("name")
                key = canon(inc_name)
                if key not in seen:
                    seen.add(key)
                    inc_text = _read_source(package, inc_name)
                    emit(inc_text.splitlines(), inc_name)
                smap.add_span(len(out) + 1, source_name, i + 2)  # resume after include
                i += 1
                continue
            if line.startswith("#version") and source_name == name and defines:
                out.append(line)
                smap.add_span(len(out) + 1, name, i + 2)
                for key, value in defines.items():
                    out.append(f"#define {key} {value}")
                i += 1
                continue
            out.append(line)
            i += 1

    smap.add_span(1, name, 1)
    emit(_read_source(package, name).splitlines(), name)
    return "\n".join(out) + "\n", smap


def _read_source(package: str, name: str) -> str:
    # Cross-package includes: #include "gasgiant.sim.kernels:noise3d.glsl"
    if ":" in name:
        package, name = name.split(":", 1)
    ref = resources.files(package) / name
    if not ref.is_file():
        raise ShaderError(f"shader source not found: {package}/{name}")
    return ref.read_text(encoding="utf-8")

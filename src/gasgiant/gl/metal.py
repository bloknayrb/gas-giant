"""Metal backend: the slice of the ModernGL API this project uses, on Metal.

macOS stops at OpenGL 4.1, which has no compute shaders, so the GL 4.3 path can
never run there. ``MetalContext`` stands in for ``moderngl.Context`` instead:
same texture/buffer/program handles, same unit-binding model, so nothing above
``gasgiant.gl`` knows which backend it is on. Shaders come from the same GLSL
files through ``gasgiant.gl.msl``.

Semantics worth knowing:

- Commands are recorded into a serial compute encoder on hazard-tracked
  resources, so each dispatch sees the previous one's writes;
  ``memory_barrier()`` therefore has nothing to do.
- Any CPU read or overwrite of GPU-visible memory first drains the queue
  (``finish``), which is what GL does implicitly. Whole-buffer writes swap in
  fresh storage instead, so the per-step SSBO updates never stall.
- The GUI window is still composited by the OS's own OpenGL (imgui-bundle's
  macOS wheels ship no Metal renderer). ``Texture.glo`` copies a texture into
  that window context when its contents have changed.
"""

from __future__ import annotations

import contextlib
import itertools
import struct
from types import SimpleNamespace

import Metal
import moderngl
import numpy as np
import objc

from gasgiant.gl.msl import (
    ROWS_SLOT,
    UNIFORM_SLOT,
    Translation,
    TranslationError,
    Uniform,
    translate,
)


class MetalError(RuntimeError):
    pass


_NUMPY = {"f4": np.float32, "f2": np.float16, "f1": np.uint8}
_FORMATS = {
    ("f4", 1): Metal.MTLPixelFormatR32Float,
    ("f4", 2): Metal.MTLPixelFormatRG32Float,
    ("f4", 4): Metal.MTLPixelFormatRGBA32Float,
    ("f2", 1): Metal.MTLPixelFormatR16Float,
    ("f2", 2): Metal.MTLPixelFormatRG16Float,
    ("f2", 4): Metal.MTLPixelFormatRGBA16Float,
    ("f1", 1): Metal.MTLPixelFormatR8Unorm,
    ("f1", 2): Metal.MTLPixelFormatRG8Unorm,
    ("f1", 4): Metal.MTLPixelFormatRGBA8Unorm,
}

# macOS resets the GPU (failing every process using it) when one command buffer
# runs for seconds. So a buffer holds at most _BATCH commands or _BATCH_THREADS
# threads, and a larger dispatch is split into bands of rows: the heaviest sim
# kernel needs ~0.2 s for that many on an M3 Pro.
_BATCH = 32
_BATCH_THREADS = 8 << 20
_MAX_IN_FLIGHT = 4


class Texture:
    _ids = itertools.count(1)

    def __init__(self, ctx: MetalContext, size, components: int, data, dtype: str) -> None:
        self._ctx = ctx
        self.size = (int(size[0]), int(size[1]))
        self.components = components
        self.dtype = dtype
        self.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.repeat_x = True
        self.repeat_y = True
        # Metal has no 3-component formats: store RGB as RGBA with opaque alpha.
        self._stored = 4 if components == 3 else components
        desc = Metal.MTLTextureDescriptor.alloc().init()
        desc.setPixelFormat_(_FORMATS[dtype, self._stored])
        desc.setWidth_(self.width)
        desc.setHeight_(self.height)
        desc.setUsage_(Metal.MTLTextureUsageShaderRead | Metal.MTLTextureUsageShaderWrite
                       | Metal.MTLTextureUsageRenderTarget)
        desc.setStorageMode_(Metal.MTLStorageModeShared)
        self._mtl = ctx.device.newTextureWithDescriptor_(desc)
        if self._mtl is None:
            raise MetalError(f"could not allocate a {self.size} x{components} {dtype} texture")
        self._id = next(self._ids)
        self._version = 0
        self._mirror: moderngl.Texture | None = None
        self._mirrored = -1
        if data is not None:
            self._upload(data)

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    @property
    def _row_bytes(self) -> int:
        return self.width * self._stored * np.dtype(_NUMPY[self.dtype]).itemsize

    def _upload(self, data) -> None:
        arr = np.frombuffer(data, dtype=_NUMPY[self.dtype])
        expected = self.width * self.height * self.components
        if arr.size != expected:
            raise MetalError(f"texture data has {arr.size} values, expected {expected}")
        if self.components == 3:
            rgba = np.full((arr.size // 3, 4), 255 if self.dtype == "f1" else 1, arr.dtype)
            rgba[:, :3] = arr.reshape(-1, 3)
            arr = rgba
        self._mtl.replaceRegion_mipmapLevel_withBytes_bytesPerRow_(
            Metal.MTLRegionMake2D(0, 0, *self.size), 0, memoryview(arr).cast("B"),
            self._row_bytes)
        self._version += 1

    def write(self, data) -> None:
        self._ctx.finish()
        self._upload(data)

    def read(self) -> bytes | bytearray:
        self._ctx.finish()
        out = bytearray(self._row_bytes * self.height)
        self._mtl.getBytes_bytesPerRow_fromRegion_mipmapLevel_(
            out, self._row_bytes, Metal.MTLRegionMake2D(0, 0, *self.size), 0)
        if self.components == 3:
            return np.frombuffer(out, _NUMPY[self.dtype]).reshape(-1, 4)[:, :3].tobytes()
        return out

    def use(self, location: int = 0) -> None:
        self._ctx.texture_units[location] = self

    def bind_to_image(self, unit: int, read: bool = True, write: bool = True) -> None:
        # Access comes from the shader's own declaration.
        self._ctx.image_units[unit] = self

    @property
    def glo(self) -> int:
        """GL texture name in the window context, for imgui. Headless there is
        no window to draw into, so this is just a unique id."""
        window = self._ctx.window
        if window is None:
            return self._id
        if self._mirrored != self._version:
            if self._mirror is None:
                self._mirror = window.texture(self.size, self.components, dtype=self.dtype)
                self._mirror.filter = self.filter
                self._mirror.repeat_x = self.repeat_x
                self._mirror.repeat_y = self.repeat_y
            self._mirror.write(self.read())
            self._mirrored = self._version
        return self._mirror.glo

    def release(self) -> None:
        self._mtl = None
        if self._mirror is not None:
            self._mirror.release()
            self._mirror = None


class Buffer:
    def __init__(self, ctx: MetalContext, data=None, reserve: int = 0) -> None:
        self._ctx = ctx
        self.size = len(data) if data is not None else reserve
        self._allocate()
        if data is not None:
            self.write(data)

    def _allocate(self) -> None:
        self._mtl = self._ctx.device.newBufferWithLength_options_(
            max(self.size, 16), Metal.MTLResourceStorageModeShared)
        if self._mtl is None:
            raise MetalError(f"could not allocate a {self.size}-byte buffer")

    def _bytes(self) -> memoryview:
        return memoryview(self._mtl.contents().as_buffer(self._mtl.length())).cast("B")

    def write(self, data, offset: int = 0) -> None:
        data = memoryview(data).cast("B")
        if offset + len(data) > self.size:
            raise MetalError(f"write of {len(data)} bytes at {offset} overruns {self.size}")
        if offset == 0 and len(data) == self.size:
            self._allocate()  # queued commands keep the old storage
        else:
            self._ctx.finish()
        self._bytes()[offset:offset + len(data)] = data

    def read(self) -> bytes:
        self._ctx.finish()
        return bytes(self._bytes()[:self.size])

    def orphan(self, size: int = -1) -> None:
        if size >= 0:
            self.size = size
        self._allocate()

    def bind_to_storage_buffer(self, binding: int = 0) -> None:
        self._ctx.buffer_units[binding] = self

    def release(self) -> None:
        self._mtl = None


class _UniformHandle:
    def __init__(self, program: _Program, info: Uniform) -> None:
        self._data = program.uniform_data
        self._info = info

    @property
    def value(self):
        u = self._info
        items = [struct.unpack_from(f"<{u.components}{u.scalar}", self._data,
                                    u.offset + i * u.stride) for i in range(u.count)]
        if u.components == 1:
            items = [x[0] for x in items]
        return items if u.is_array else items[0]

    @value.setter
    def value(self, value) -> None:
        u = self._info
        flat = np.asarray(value).reshape(-1)
        if flat.size != u.components * u.count:
            raise MetalError(f"uniform {u.name}: got {flat.size} values, "
                             f"expected {u.components * u.count}")
        self.write(flat.astype({"f": np.float32, "i": np.int32, "I": np.uint32}[u.scalar]))

    def write(self, data) -> None:
        """Tightly packed data, as glUniform*v takes it."""
        u = self._info
        data = memoryview(data).cast("B")
        tight = 4 * u.components
        if len(data) != tight * u.count:
            raise MetalError(f"uniform {u.name}: got {len(data)} bytes, "
                             f"expected {tight * u.count}")
        for i in range(u.count):
            at = u.offset + i * u.stride
            self._data[at:at + tight] = data[i * tight:(i + 1) * tight]


class _SamplerHandle:
    def __init__(self, program: _Program, name: str) -> None:
        self._units = program.sampler_units
        self._name = name

    @property
    def value(self) -> int:
        return self._units[self._name]

    @value.setter
    def value(self, unit: int) -> None:
        self._units[self._name] = int(unit)


class _Program:
    def __init__(self, ctx: MetalContext, source: str, stage: str) -> None:
        self._ctx = ctx
        try:
            self.info: Translation = translate(source, stage)
        except TranslationError as exc:
            raise MetalError(f"GLSL to Metal translation failed: {exc}") from exc
        options = Metal.MTLCompileOptions.alloc().init()
        # IEEE behaviour: the kernels rely on NaN/inf comparisons, and fast math
        # could reassociate a default program and its no-op variant differently.
        options.setMathMode_(Metal.MTLMathModeSafe)
        # Precise functions: kernels call pow() with negative bases and acos() near
        # 1, where the fast variants are undefined or coarse (costs ~15%).
        options.setMathFloatingPointFunctions_(Metal.MTLMathFloatingPointFunctionsPrecise)
        library, error = ctx.device.newLibraryWithSource_options_error_(
            self.info.source, options, None)
        if library is None:
            raise MetalError(str(error.localizedDescription()))
        self._library = library
        self.uniform_data = bytearray(self.info.uniform_bytes)
        # An unassigned sampler reads unit 0, as in GL.
        self.sampler_units = dict.fromkeys(self.info.samplers, 0)
        self._handles = {n: _UniformHandle(self, u) for n, u in self.info.uniforms.items()}
        self._handles |= {n: _SamplerHandle(self, n) for n in self.info.samplers}

    def __getitem__(self, name: str):
        return self._handles[name]

    def __setitem__(self, name: str, value) -> None:
        self._handles[name].value = value

    def __contains__(self, name: str) -> bool:
        return name in self._handles

    def __iter__(self):
        return iter(self._handles)

    def get(self, name: str, default=None):
        return self._handles.get(name, default)

    def release(self) -> None:
        self._library = None


class ComputeShader(_Program):
    def __init__(self, ctx: MetalContext, source: str) -> None:
        super().__init__(ctx, source, "compute")
        fn = self._library.newFunctionWithName_(self.info.entry)
        self._pipeline, error = ctx.device.newComputePipelineStateWithFunction_error_(fn, None)
        if self._pipeline is None:
            raise MetalError(str(error.localizedDescription()))
        # Heavy kernels can be limited to fewer threads per group than GLSL asked
        # for. No kernel uses shared memory or barriers, so the group shape is
        # only a scheduling hint and can shrink freely.
        group = list(self.info.local_size)
        while group[0] * group[1] * group[2] > self._pipeline.maxTotalThreadsPerThreadgroup():
            i = group.index(max(group))
            group[i] = (group[i] + 1) // 2
        self._group = Metal.MTLSizeMake(*group)

    def run(self, group_x: int = 1, group_y: int = 1, group_z: int = 1) -> None:
        width, height, depth = (g * n for g, n in zip(
            (group_x, group_y, group_z), self.info.local_size, strict=True))
        stride = 2 if self.info.diagonal_in_place else 1
        band = max(_BATCH_THREADS // (width * depth), 1)
        for phase in range(stride):
            rows = (height - phase + stride - 1) // stride
            for first in range(0, rows, band):
                self._dispatch(phase + first * stride, stride,
                               (width, min(band, rows - first), depth))

    def _dispatch(self, first_row: int, stride: int, grid: tuple[int, int, int]) -> None:
        with objc.autorelease_pool():
            enc = self._ctx.compute_encoder()
            enc.setComputePipelineState_(self._pipeline)
            if self.uniform_data:
                enc.setBytes_length_atIndex_(
                    bytes(self.uniform_data), len(self.uniform_data), UNIFORM_SLOT)
            for name, slot in self.info.samplers.items():
                tex, state = self._ctx.resolve_sampler(self.sampler_units[name])
                enc.setTexture_atIndex_(tex, slot)
                enc.setSamplerState_atIndex_(state, slot)
            for image in self.info.images:
                target = self._ctx.image_units.get(image.binding)
                if target is None or target._mtl is None:
                    raise MetalError(f"no texture bound to image unit {image.binding} "
                                     f"({image.name})")
                enc.setTexture_atIndex_(target._mtl, image.slot)
                if image.writes:
                    target._version += 1
            for binding in self.info.buffers:
                buf = self._ctx.buffer_units.get(binding)
                live = buf is not None and buf._mtl is not None
                enc.setBuffer_offset_atIndex_(
                    buf._mtl if live else self._ctx.null_buffer._mtl, 0, binding)
            enc.setBytes_length_atIndex_(struct.pack("<2I", first_row, stride), 8, ROWS_SLOT)
            enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(*grid), self._group)
            self._ctx.dispatched(grid[0] * grid[1] * grid[2])

    def release(self) -> None:
        super().release()
        self._pipeline = None


class RenderProgram(_Program):
    """A fullscreen-triangle fragment program (the only raster use here)."""

    def __init__(self, ctx: MetalContext, fragment_shader: str) -> None:
        super().__init__(ctx, fragment_shader, "fragment")
        self._pipelines: dict[int, object] = {}

    def _pipeline(self, pixel_format: int):
        if pixel_format not in self._pipelines:
            desc = Metal.MTLRenderPipelineDescriptor.alloc().init()
            desc.setVertexFunction_(self._library.newFunctionWithName_("gg_fullscreen"))
            desc.setFragmentFunction_(self._library.newFunctionWithName_(self.info.entry))
            desc.colorAttachments().objectAtIndexedSubscript_(0).setPixelFormat_(pixel_format)
            state, error = self._ctx.device.newRenderPipelineStateWithDescriptor_error_(
                desc, None)
            if state is None:
                raise MetalError(str(error.localizedDescription()))
            self._pipelines[pixel_format] = state
        return self._pipelines[pixel_format]

    def draw(self, target: Texture) -> None:
        with objc.autorelease_pool():
            desc = Metal.MTLRenderPassDescriptor.renderPassDescriptor()
            color = desc.colorAttachments().objectAtIndexedSubscript_(0)
            color.setTexture_(target._mtl)
            color.setLoadAction_(Metal.MTLLoadActionDontCare)
            color.setStoreAction_(Metal.MTLStoreActionStore)
            pipeline = self._pipeline(target._mtl.pixelFormat())
            enc = self._ctx.command_buffer().renderCommandEncoderWithDescriptor_(desc)
            enc.setRenderPipelineState_(pipeline)
            if self.uniform_data:
                enc.setFragmentBytes_length_atIndex_(
                    bytes(self.uniform_data), len(self.uniform_data), UNIFORM_SLOT)
            for name, slot in self.info.samplers.items():
                tex, state = self._ctx.resolve_sampler(self.sampler_units[name])
                enc.setFragmentTexture_atIndex_(tex, slot)
                enc.setFragmentSamplerState_atIndex_(state, slot)
            enc.drawPrimitives_vertexStart_vertexCount_(Metal.MTLPrimitiveTypeTriangle, 0, 3)
            enc.endEncoding()
            target._version += 1
            self._ctx.dispatched()


class VertexArray:
    def __init__(self, ctx: MetalContext, program: RenderProgram) -> None:
        self._ctx = ctx
        self._program = program

    def render(self, mode=None, vertices: int = 3) -> None:
        if self._ctx.bound_framebuffer is None:
            raise MetalError("no framebuffer bound")
        self._program.draw(self._ctx.bound_framebuffer.texture)

    def release(self) -> None:
        pass


class Framebuffer:
    def __init__(self, ctx: MetalContext, texture: Texture) -> None:
        self._ctx = ctx
        self.texture = texture
        self.size = texture.size

    def use(self) -> None:
        self._ctx.bound_framebuffer = self

    def read(self, components: int = 3, dtype: str = "f1") -> bytes:
        tex = self.texture
        if dtype != tex.dtype or components > tex.components:
            raise MetalError(f"cannot read {components}x{dtype} from {tex.components}x{tex.dtype}")
        arr = np.frombuffer(tex.read(), _NUMPY[dtype]).reshape(-1, tex.components)
        return arr[:, :components].tobytes()

    def release(self) -> None:
        if self._ctx.bound_framebuffer is self:
            self._ctx.bound_framebuffer = None


class MetalContext:
    # The feature level callers gate on (`version_code < 430`): everything the
    # project needs from GL 4.3 is available here.
    version_code = 430

    def __init__(self, window: moderngl.Context | None = None) -> None:
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise MetalError("no Metal device available")
        if not (self.device.hasUnifiedMemory()
                and self.device.supports32BitFloatFiltering()
                and self.device.readWriteTextureSupport() >= Metal.MTLReadWriteTextureTier2):
            raise MetalError(f"{self.device.name()} is not supported: an Apple silicon GPU "
                             "with 32-bit float filtering is required")
        self.window = window
        self.info = {"GL_VENDOR": "Apple", "GL_RENDERER": f"{self.device.name()} (Metal)"}
        self.screen = SimpleNamespace(use=self._use_screen)
        self.mglo = contextlib.nullcontext()  # Metal has no current-context state
        self.texture_units: dict[int, Texture] = {}
        self.image_units: dict[int, Texture] = {}
        self.buffer_units: dict[int, Buffer] = {}
        self.bound_framebuffer: Framebuffer | None = None
        self._queue = self.device.newCommandQueue()
        self._commands = None
        self._encoder = None
        self._pending = 0
        self._pending_threads = 0
        self._in_flight: list = []
        self._samplers: dict[tuple, object] = {}
        # What an unbound unit reads: zeros, like an incomplete GL texture.
        self._null_texture = Texture(self, (1, 1), 4, bytes(16), "f4")
        self.null_buffer = Buffer(self, bytes(65536))

    # -- ModernGL-shaped factory methods ------------------------------------

    def texture(self, size, components: int, data=None, *, dtype: str = "f1") -> Texture:
        return Texture(self, size, components, data, dtype)

    def buffer(self, data=None, *, reserve: int = 0) -> Buffer:
        return Buffer(self, data, reserve)

    def framebuffer(self, color_attachments) -> Framebuffer:
        (texture,) = color_attachments
        return Framebuffer(self, texture)

    def compute_shader(self, source: str) -> ComputeShader:
        return ComputeShader(self, source)

    def program(self, *, vertex_shader: str, fragment_shader: str) -> RenderProgram:
        # The vertex stage is always the fullscreen triangle; msl.py emits it.
        return RenderProgram(self, fragment_shader)

    def vertex_array(self, program: RenderProgram, content) -> VertexArray:
        return VertexArray(self, program)

    def copy_framebuffer(self, dst: Framebuffer, src: Framebuffer) -> None:
        with objc.autorelease_pool():
            enc = self.command_buffer().blitCommandEncoder()
            enc.copyFromTexture_toTexture_(src.texture._mtl, dst.texture._mtl)
            enc.endEncoding()
            dst.texture._version += 1
            self.dispatched()

    def memory_barrier(self) -> None:
        """Nothing to do: see the module docstring."""

    def _use_screen(self) -> None:
        self.bound_framebuffer = None
        if self.window is not None:
            self.window.screen.use()

    # -- command stream -------------------------------------------------------

    def compute_encoder(self):
        if self._encoder is None:
            commands = self.command_buffer()
            self._encoder = commands.computeCommandEncoder()
        return self._encoder

    def command_buffer(self):
        """The open command buffer, with no encoder active on it."""
        self._end_encoder()
        if self._commands is None:
            self._commands = self._queue.commandBuffer()
        return self._commands

    def _end_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder.endEncoding()
            self._encoder = None

    def dispatched(self, threads: int = 0) -> None:
        self._pending += 1
        self._pending_threads += threads
        if self._pending >= _BATCH or self._pending_threads >= _BATCH_THREADS:
            self.flush()

    def flush(self) -> None:
        if self._commands is None:
            return
        self._end_encoder()
        self._commands.commit()
        self._in_flight.append(self._commands)
        self._commands = None
        self._pending = self._pending_threads = 0
        while len(self._in_flight) > _MAX_IN_FLIGHT:
            self._wait_oldest()

    def finish(self) -> None:
        """Run everything recorded so far to completion."""
        self.flush()
        while self._in_flight:
            self._wait_oldest()

    def _wait_oldest(self) -> None:
        commands = self._in_flight.pop(0)
        commands.waitUntilCompleted()
        if commands.error() is not None:
            raise MetalError(f"GPU execution failed: {commands.error().localizedDescription()}")

    # -- binding resolution ----------------------------------------------------

    def resolve_sampler(self, unit: int):
        tex = self.texture_units.get(unit)
        if tex is None or tex._mtl is None:
            tex = self._null_texture
        key = (tex.filter[0] == moderngl.LINEAR, bool(tex.repeat_x), bool(tex.repeat_y))
        if key not in self._samplers:
            linear, repeat_x, repeat_y = key
            desc = Metal.MTLSamplerDescriptor.alloc().init()
            mode = (Metal.MTLSamplerMinMagFilterLinear if linear
                    else Metal.MTLSamplerMinMagFilterNearest)
            desc.setMinFilter_(mode)
            desc.setMagFilter_(mode)
            address = {True: Metal.MTLSamplerAddressModeRepeat,
                       False: Metal.MTLSamplerAddressModeClampToEdge}
            desc.setSAddressMode_(address[repeat_x])
            desc.setTAddressMode_(address[repeat_y])
            self._samplers[key] = self.device.newSamplerStateWithDescriptor_(desc)
        return tex._mtl, self._samplers[key]

    def __del__(self) -> None:
        # Metal aborts the process if an encoder is deallocated while open, which
        # a context dropped without release() (e.g. by an exception) would do.
        if getattr(self, "_encoder", None) is not None:
            self._end_encoder()

    def release(self) -> None:
        self.finish()
        self.texture_units.clear()
        self.image_units.clear()
        self.buffer_units.clear()
        self.bound_framebuffer = None

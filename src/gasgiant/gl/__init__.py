"""GPU layer. The ONLY package allowed to import moderngl (or Metal, on macOS).

Owns context acquisition (windowed-attach or headless), all GL object creation,
and the shader loader. Higher layers receive and use handle objects from here
but never create raw GL resources.
"""

from gasgiant.gl.context import FullscreenPass, GpuContext, ShaderError, gpu_backend

__all__ = ["FullscreenPass", "GpuContext", "ShaderError", "gpu_backend"]

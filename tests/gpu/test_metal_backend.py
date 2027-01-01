"""Contracts of the Metal stand-in for ModernGL (macOS only)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal backend is macOS-only"),
]

_HEAD = "#version 430\nlayout(local_size_x = 1) in;\n"


def _run(gpu, body: str, n: int = 8, decls: str = "", setup=None) -> np.ndarray:
    prog = gpu.ctx.compute_shader(
        _HEAD + decls + "layout(std430, binding = 7) buffer Out { float r[]; };\n"
        "void main() {\n" + body + "\n}\n")
    buf = gpu.ctx.buffer(reserve=4 * n)
    buf.bind_to_storage_buffer(7)
    if setup:
        setup(prog)
    prog.run()
    return np.frombuffer(buf.read(), np.float32)


def test_glsl_builtin_semantics(gpu):
    got = _run(gpu, """
        r[0] = mod(-1.0, 3.0);            // floored, unlike fmod
        r[1] = atan(1.0, -1.0);
        r[2] = pow(-3.0, 2.0);            // the kernels square signed offsets this way
        mat3 m = mat3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
        r[3] = (m * vec3(1.0, 0.0, 0.0)).y;   // column-major
        r[4] = float(-7 % 4);
        r[5] = radians(180.0);
        vec4 w = vec4(0.0); w[2] = 5.0; r[6] = w.z;
        r[7] = inversesqrt(4.0);
    """)
    np.testing.assert_allclose(
        got, [2.0, 3 * np.pi / 4, 9.0, 2.0, -3.0, np.pi, 5.0, 0.5], rtol=1e-6)


@pytest.mark.parametrize("repeat, expected", [(True, 2.5), (False, 1.0)])
def test_linear_filter_and_wrap(gpu, repeat, expected):
    tex = gpu.texture2d((4, 1), 1, data=np.array([1, 2, 3, 4], np.float32), linear=True)
    tex.repeat_x = repeat
    tex.use(location=3)

    def setup(prog):
        prog["u_t"].value = 3

    got = _run(gpu, "r[0] = texture(u_t, vec2(0.0, 0.5)).r;", 4, "uniform sampler2D u_t;\n", setup)
    assert got[0] == pytest.approx(expected)
    tex.release()


@pytest.mark.parametrize("components", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", ["f4", "f2", "f1"])
def test_texture_round_trip(gpu, components, dtype):
    np_type = {"f4": np.float32, "f2": np.float16, "f1": np.uint8}[dtype]
    data = np.arange(5 * 3 * components).astype(np_type)
    tex = gpu.ctx.texture((5, 3), components, data=data.tobytes(), dtype=dtype)
    assert bytes(tex.read()) == data.tobytes()
    tex.write(data[::-1].tobytes())
    assert bytes(tex.read()) == data[::-1].tobytes()
    tex.release()


def test_buffer_rewrite_does_not_disturb_queued_work(gpu):
    """The solver rewrites its vortex SSBO every step while earlier dispatches
    that read it are still queued."""
    prog = gpu.ctx.compute_shader(
        _HEAD + "uniform int u_i;\n"
        "layout(std430, binding = 6) readonly buffer In { float s[]; };\n"
        "layout(std430, binding = 7) buffer Out { float r[]; };\n"
        "void main() { r[u_i] = s[0] * 10.0 + float(u_i); }\n")
    src, dst = gpu.ctx.buffer(reserve=16), gpu.ctx.buffer(reserve=4 * 200)
    src.bind_to_storage_buffer(6)
    dst.bind_to_storage_buffer(7)
    for i in range(200):  # crosses several command-buffer boundaries
        src.write(np.full(4, i, np.float32))
        prog["u_i"].value = i
        prog.run()
    np.testing.assert_array_equal(np.frombuffer(dst.read(), np.float32), np.arange(200) * 11.0)


def test_partial_buffer_write_keeps_the_rest(gpu):
    buf = gpu.ctx.buffer(np.arange(8, dtype=np.float32).tobytes())
    buf.write(np.float32([50]).tobytes(), offset=12)
    assert np.frombuffer(buf.read(), np.float32).tolist() == [0, 1, 2, 50, 4, 5, 6, 7]


def test_fullscreen_pass_row_order(gpu):
    """Texture row 0 must come out as row 0: GL's offscreen convention."""
    rows = np.zeros((4, 2, 4), np.float32)
    rows[..., 0] = np.array([0.1, 0.2, 0.3, 0.4])[:, None]
    src = gpu.texture2d((2, 4), 4, data=rows)
    dst = gpu.texture2d((2, 4), 4)
    pass_ = gpu.fullscreen_pass("gasgiant.app.shaders", "view_transform.frag")
    src.use(location=0)
    pass_.prog["u_image"].value = 0
    pass_.render(gpu.framebuffer(dst))
    np.testing.assert_allclose(gpu.read_texture(dst)[:, 0, 0], [0.1, 0.2, 0.3, 0.4], atol=1e-6)


def test_compile_error_names_the_glsl_line(gpu, monkeypatch):
    from gasgiant.gl import ShaderError, context

    monkeypatch.setattr(context, "_read_source", lambda pkg, name: {
        "a.comp": '#version 430\n#include "b.glsl"\n\nvoid main() {\n  float x = f() + nope;\n}\n',
        "b.glsl": "// one\nfloat f() {\n    return 1.0;\n}\n",
    }[name])
    with pytest.raises(ShaderError, match=r"a\.comp:5:.*nope"):
        gpu.compute("pkg", "a.comp")


def test_in_place_stencil_is_reproducible(gpu):
    """The polar SOR stencil reads same-colour diagonals of the image it is
    writing; unordered, that race amplifies into visibly different storms."""
    n = 768
    rng = np.random.default_rng(3)
    omega = gpu.texture2d((n, n), 1, data=rng.normal(size=(n, n)).astype(np.float32))
    start = rng.normal(size=(n, n)).astype(np.float32)
    psi = gpu.texture2d((n, n), 1)
    sweeps = [gpu.compute("gasgiant.sim.kernels", "poisson_sor.comp",
                          {"DOMAIN": "1", "COLOR": c}) for c in "01"]
    results = []
    for _ in range(3):
        psi.write(start.tobytes())
        omega.use(location=0)
        psi.bind_to_image(0)
        for _ in range(20):
            for prog in sweeps:
                prog["u_omega_rel"].value = 0
                prog["u_size"].value = (n, n)
                prog["u_sor_omega"].value = 1.7
                prog["u_rho_max"].value = 0.6
                prog.run(n // 16, n // 16, 1)
        results.append(gpu.read_texture(psi))
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


def test_large_dispatch_is_split_but_covers_every_pixel(gpu, monkeypatch):
    from gasgiant.gl import metal

    monkeypatch.setattr(metal, "_BATCH_THREADS", 64 * 10)
    out = gpu.texture2d((64, 64), 1)
    prog = gpu.ctx.compute_shader(
        "#version 430\nlayout(local_size_x = 16, local_size_y = 16) in;\n"
        "layout(r32f, binding = 0) writeonly uniform image2D o;\n"
        "void main() { ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n"
        "  imageStore(o, p, vec4(float(p.x + 64 * p.y + 1))); }\n")
    out.bind_to_image(0)
    prog.run(4, 4, 1)
    np.testing.assert_array_equal(
        gpu.read_texture(out)[..., 0], np.arange(1, 64 * 64 + 1).reshape(64, 64))


def test_context_dropped_mid_encode_does_not_abort(gpu):
    import gc

    from gasgiant.gl import GpuContext

    other = GpuContext.headless()
    other.ctx.compute_encoder()
    del other
    gc.collect()  # aborted the whole process before MetalContext.__del__

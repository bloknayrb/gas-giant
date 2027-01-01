"""GLSL -> Metal translation (pure text processing: no Metal, runs everywhere)."""

from __future__ import annotations

import pytest

from gasgiant.gl.context import _load_flattened
from gasgiant.gl.msl import TranslationError, preprocess, translate

_HEAD = "#version 430\nlayout(local_size_x = 16, local_size_y = 8) in;\n"


def test_conditionals_macros_and_line_numbers():
    out = preprocess(
        "#define N 3\n"
        "#if defined(N) && N >= 2 && !defined(M)\n"
        "a = N;  // N\n"
        "#elif N == 3\n"
        "b;\n"
        "#else\n"
        "c;\n"
        "#endif\n"
        "#ifndef N\n"
        "#if GARBAGE(\n"  # inside a dead branch: never evaluated
        "#endif\n"
        "#endif\n"
        "d; /* x\n y */ e;"
    ).split("\n")
    assert out[2].strip() == "a = 3;"
    assert out[12].strip() == "d;" and out[13].strip() == "e;"
    assert "".join(out).split() == ["a", "=", "3;", "d;", "e;"]


def test_macro_does_not_touch_members_or_exponents():
    assert preprocess("#define e 9\nv.e + 1.0e5 + e").split("\n")[1] == "v.e + 1.0e5 + 9"


def test_uniform_layout_follows_msl_alignment():
    t = translate(_HEAD + "uniform float a; uniform vec3 b; uniform float c;\n"
                          "uniform vec2 d[3]; uniform ivec2 e;\n"
                          "void main() { float x = a + b.x + c + d[0].x + float(e.x); }\n")
    assert t.local_size == (16, 8, 1)
    offsets = {n: u.offset for n, u in t.uniforms.items()}
    # Metal's float3 occupies 16 bytes, so c starts a new slot at 32.
    assert offsets == {"a": 0, "b": 16, "c": 32, "d": 40, "e": 64}
    assert t.uniform_bytes == 80


def test_uniforms_unreachable_from_main_are_pruned():
    """Callers depend on KeyError for uniforms a GL driver would drop."""
    t = translate(_HEAD + "uniform float u_live; uniform float u_dead; uniform sampler2D u_tex;\n"
                          "float live() { return u_live; }\n"
                          "float dead() { return u_dead + texture(u_tex, vec2(0.0)).r; }\n"
                          "void main() { float x = live(); }\n")
    assert set(t.uniforms) == {"u_live"}
    assert not t.samplers
    assert "dead" not in t.source


def test_resources_and_out_parameters():
    t = translate(_HEAD +
                  "layout(rgba32f, binding = 1) writeonly uniform image2D dst;\n"
                  "layout(r32f, binding = 0) uniform image2D rw;\n"
                  "layout(std430, binding = 2) readonly buffer In { vec4 src[]; };\n"
                  "layout(std430, binding = 3) writeonly buffer Out { float res[]; };\n"
                  "void f(vec2 p, out vec4 lo, inout float k) { lo = vec4(k); }\n"
                  "void main() { vec4 a; float k = src[0].x; f(vec2(0.0), a, k); res[0] = k;\n"
                  "  imageStore(dst, ivec2(0), a + imageLoad(rw, ivec2(0))); }\n")
    assert {(i.name, i.binding, i.writes) for i in t.images} == {("dst", 1, True), ("rw", 0, True)}
    assert t.buffers == {2: False, 3: True}
    assert "thread vec4& lo" in t.source and "thread float& k" in t.source
    assert "access::read_write" in t.source and "const device vec4* src" in t.source


@pytest.mark.parametrize("domain, diagonal", [("0", False), ("1", True), ("2", True)])
def test_racy_sor_stencil_is_detected_in_the_shipped_kernel(domain, diagonal):
    """Missing it makes polar solves irreproducible; flagging the equirect
    5-point stencil too would double the cost of the hottest solver loop."""
    source, _ = _load_flattened(
        "gasgiant.sim.kernels", "poisson_sor.comp", {"DOMAIN": domain, "COLOR": "0"})
    assert translate(source).diagonal_in_place is diagonal


@pytest.mark.parametrize("decl", [
    "uniform samplerCube u_c;",
    "shared float s[4];",
    "layout(std430, binding = 2) buffer B { vec3 v[]; };",
    "#define F(x) x",
])
def test_unsupported_constructs_fail_loudly(decl):
    with pytest.raises(TranslationError):
        translate(_HEAD + decl + "\nvoid main() {}\n")

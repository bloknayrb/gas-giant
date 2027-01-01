"""GLSL 430 -> Metal Shading Language translation for the macOS backend.

The GLSL kernels stay the ONLY shader source in the project; this module
rewrites a flattened kernel (``#include`` already expanded, defines injected) at
load time. It is a translator for the subset the project actually uses, not a
general GLSL front end -- anything it does not recognize at file scope raises
``TranslationError`` rather than guessing:

- compute shaders (``local_size``, float uniforms/samplers, ``image2D``, std430
  blocks holding one runtime-sized array) and fullscreen fragment shaders;
- object-like macros and ``#if`` arithmetic (no function-like macros).

How it maps: a GLSL shader's globals are visible to every function, which MSL
does not allow. So the whole shader becomes the body of one MSL ``struct`` whose
members are the uniforms, textures and buffers; GLSL functions become member
functions, and a small entry point builds the struct and calls ``main``. Function
bodies pass through textually, so expression order (and hence rounding) is the
author's. ``#line`` directives keep compiler errors on GLSL line numbers.

Uniforms are pruned the way a GL driver does: one that ``main`` cannot reach is
not reported, because callers rely on ``KeyError`` for absent uniforms.

Pure text processing: no Metal import, unit-testable on any platform.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


class TranslationError(ValueError):
    pass


# Buffer slots for the uniform block and the dispatched row range (see
# ``Translation.diagonal_in_place``). SSBO bindings are used verbatim as slots
# 0..28; 30 is the last one Metal allows.
UNIFORM_SLOT = 30
ROWS_SLOT = 29

# GLSL type -> (scalar code, components, MSL size, MSL alignment)
UNIFORM_TYPES = {
    "float": ("f", 1, 4, 4), "vec2": ("f", 2, 8, 8),
    "vec3": ("f", 3, 16, 16), "vec4": ("f", 4, 16, 16),
    "int": ("i", 1, 4, 4), "ivec2": ("i", 2, 8, 8),
    "ivec3": ("i", 3, 16, 16), "ivec4": ("i", 4, 16, 16),
    "uint": ("I", 1, 4, 4), "uvec2": ("I", 2, 8, 8),
}

_PRELUDE = """#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)
typedef float2 vec2; typedef float3 vec3; typedef float4 vec4;
typedef int2 ivec2; typedef int3 ivec3; typedef int4 ivec4;
typedef uint2 uvec2; typedef uint3 uvec3; typedef uint4 uvec4;
typedef bool2 bvec2; typedef bool3 bvec3; typedef bool4 bvec4;
typedef float2x2 mat2; typedef float3x3 mat3; typedef float4x4 mat4;
struct sampler2D { texture2d<float, access::sample> t; sampler s; };
struct image2D_w { texture2d<float, access::write> t; };
struct image2D_rw { texture2d<float, access::read_write> t; };
inline vec4 texture(sampler2D s, vec2 uv) { return s.t.sample(s.s, uv, level(0.0)); }
inline vec4 textureLod(sampler2D s, vec2 uv, float l) { return s.t.sample(s.s, uv, level(l)); }
inline vec4 texelFetch(sampler2D s, ivec2 p, int l) { return s.t.read(uint2(p), uint(l)); }
inline ivec2 textureSize(sampler2D s, int l) {
    return ivec2(int(s.t.get_width(uint(l))), int(s.t.get_height(uint(l))));
}
inline vec4 imageLoad(image2D_rw i, ivec2 p) { return i.t.read(uint2(p)); }
inline void imageStore(image2D_w i, ivec2 p, vec4 v) { i.t.write(v, uint2(p)); }
inline void imageStore(image2D_rw i, ivec2 p, vec4 v) { i.t.write(v, uint2(p)); }
template <typename T> inline T mod(T x, T y) { return x - y * floor(x / y); }
inline vec2 mod(vec2 x, float y) { return x - y * floor(x / y); }
inline vec3 mod(vec3 x, float y) { return x - y * floor(x / y); }
inline vec4 mod(vec4 x, float y) { return x - y * floor(x / y); }
inline float atan(float y, float x) { return atan2(y, x); }
inline vec2 atan(vec2 y, vec2 x) { return atan2(y, x); }
inline float inversesqrt(float x) { return rsqrt(x); }
inline vec3 inversesqrt(vec3 x) { return rsqrt(x); }
inline vec4 inversesqrt(vec4 x) { return rsqrt(x); }
inline float radians(float d) { return d * 0.017453292519943295; }
inline float degrees(float r) { return r * 57.29577951308232; }
"""


@dataclass
class Uniform:
    name: str
    type: str
    count: int      # 1 for a plain uniform
    is_array: bool
    offset: int

    @property
    def scalar(self) -> str:
        return UNIFORM_TYPES[self.type][0]

    @property
    def components(self) -> int:
        return UNIFORM_TYPES[self.type][1]

    @property
    def stride(self) -> int:
        return UNIFORM_TYPES[self.type][2]


@dataclass
class Image:
    name: str
    binding: int
    slot: int
    writes: bool


@dataclass
class Translation:
    source: str
    entry: str
    local_size: tuple[int, int, int]
    uniforms: dict[str, Uniform] = field(default_factory=dict)
    uniform_bytes: int = 0
    samplers: dict[str, int] = field(default_factory=dict)  # name -> texture/sampler slot
    images: list[Image] = field(default_factory=list)
    buffers: dict[int, bool] = field(default_factory=dict)  # binding -> writable
    # The kernel updates an image in place while reading DIAGONAL neighbours of
    # it: the polar patches' 9-point red-black SOR. The checkerboard protects the
    # 4 direct neighbours, but diagonals share the cell's colour and race. They
    # always lie on rows of the other parity, so the backend dispatches even
    # rows, then odd rows, to fix the order.
    diagonal_in_place: bool = False


# -- preprocessing ------------------------------------------------------------

_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_IDENT_RE = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_COND_SAFE_RE = re.compile(r"^[\d\s()<>=!+\-*/%]*$")


def _eval_condition(expr: str, macros: dict[str, str]) -> bool:
    expr = re.sub(r"\bdefined\s*(?:\(\s*(\w+)\s*\)|(\w+))",
                  lambda m: "1" if (m.group(1) or m.group(2)) in macros else "0", expr)
    expr = _IDENT_RE.sub("0", _expand(expr, macros))
    if not _COND_SAFE_RE.match(expr.replace("&&", "").replace("||", "")):
        raise TranslationError(f"unsupported #if expression: {expr!r}")
    expr = re.sub(r"!(?!=)", " not ", expr.replace("&&", " and ").replace("||", " or "))
    return bool(eval(expr.strip(), {"__builtins__": {}}))  # noqa: S307 - digits/operators only


def _expand(text: str, macros: dict[str, str]) -> str:
    for _ in range(16):
        new = _IDENT_RE.sub(lambda m: macros.get(m.group(0), m.group(0)), text)
        if new == text:
            return text
        text = new
    raise TranslationError("recursive macro expansion")


def preprocess(source: str) -> str:
    """Strip comments, resolve conditionals and expand macros, keeping every
    surviving line at its original line number."""
    source = _COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n") or " ", source)
    macros: dict[str, str] = {}
    out: list[str] = []
    # Each entry: [this branch active, some branch already taken, parent active]
    stack: list[list[bool]] = []
    for number, line in enumerate(source.split("\n"), 1):
        active = all(s[0] for s in stack)
        m = re.match(r"\s*#\s*(\w+)\s*(.*?)\s*$", line)
        if m is None:
            out.append(_expand(line, macros) if active else "")
            continue
        out.append("")
        directive, rest = m.groups()
        if directive in ("if", "ifdef", "ifndef"):
            if not active:
                taken = False
            elif directive == "if":
                taken = _eval_condition(rest, macros)
            else:
                taken = (rest.split()[0] in macros) == (directive == "ifdef")
            stack.append([taken, taken, active])
        elif directive in ("elif", "else", "endif"):
            if not stack:
                raise TranslationError(f"line {number}: #{directive} without #if")
            if directive == "endif":
                stack.pop()
                continue
            top = stack[-1]
            take = top[2] and not top[1] and (
                directive == "else" or _eval_condition(rest, macros))
            top[0] = take
            top[1] = top[1] or take
        elif not active or directive in ("version", "extension", "line", "pragma"):
            continue
        elif directive == "define":
            dm = re.match(r"(\w+)(\()?\s*(.*)$", rest)
            if dm is None or dm.group(2):
                raise TranslationError(f"line {number}: unsupported #define {rest!r}")
            macros[dm.group(1)] = dm.group(3)
        elif directive == "undef":
            macros.pop(rest, None)
        else:
            raise TranslationError(f"line {number}: unsupported directive #{directive}")
    if stack:
        raise TranslationError("unterminated #if")
    return "\n".join(out)


# -- file-scope parsing ---------------------------------------------------------

_FUNC_RE = re.compile(r"^(\w+)\s+(\w+)\s*\(([^)]*)\)\s*(\{.*\})$", re.DOTALL)
_BLOCK_RE = re.compile(
    r"^layout\s*\(([^)]*)\)\s*((?:\w+\s+)*)buffer\s+\w+\s*"
    r"\{\s*(\w+)\s+(\w+)\s*\[\s*\]\s*;\s*\}$", re.DOTALL)
_IMAGE_RE = re.compile(r"^layout\s*\(([^)]*)\)\s*((?:\w+\s+)*)image2D\s+(\w+)$")
_LOCAL_RE = re.compile(r"^layout\s*\(([^)]*)\)\s*in$")
_UNIFORM_RE = re.compile(r"^uniform\s+(\w+)\s+(.+)$", re.DOTALL)
_DECLARATOR_RE = re.compile(r"^(\w+)\s*(?:\[\s*(\d+)\s*\])?$")
_IO_RE = re.compile(r"^(in|out)\s+(\w+)\s+(\w+)$")
_CONST_RE = re.compile(r"^const\s+(\w+)\s+(\w+)\s*=\s*(.+)$", re.DOTALL)


@dataclass
class _Function:
    line: int
    ret: str
    name: str
    params: str
    body: str


def _top_level(text: str):
    """Yield (line, chunk) for each file-scope declaration or function."""
    start, depth = 0, 0
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            # A function ends at its brace; an interface block at the ';' after.
            if depth == 0 and not text[start:i].lstrip().startswith("layout"):
                yield _chunk(text, start, i + 1)
                start = i + 1
        elif ch == ";" and depth == 0:
            yield _chunk(text, start, i)
            start = i + 1
    if depth or text[start:].strip():
        raise TranslationError("unterminated declaration at end of shader")


def _chunk(text: str, start: int, end: int) -> tuple[int, str]:
    raw = text[start:end]
    lead = len(raw) - len(raw.lstrip())
    return text.count("\n", 0, start + lead) + 1, raw.strip()


def _layout_ints(args: str) -> dict[str, int]:
    return {k: int(v) for k, v in re.findall(r"(\w+)\s*=\s*(\d+)", args)}


def _params(params: str) -> str:
    out = []
    for raw in filter(None, (p.strip() for p in params.split(","))):
        words = raw.split()
        by_ref = words[0] in ("out", "inout")
        if words[0] in ("in", "out", "inout"):
            words = words[1:]
        if words == ["void"]:
            continue
        out.append(f"thread {words[-2]}& {words[-1]}" if by_ref else " ".join(words))
    return ", ".join(out)


def translate(source: str, stage: str = "compute") -> Translation:
    """Translate one flattened GLSL shader (``stage``: compute | fragment)."""
    declared: list[tuple[str, str, int, bool]] = []     # uniforms
    samplers: list[str] = []
    images: list[tuple[str, int, bool, bool]] = []       # name, binding, reads, writes
    blocks: list[tuple[str, str, int, bool]] = []        # name, type, binding, writes
    consts: list[tuple[int, str, str, str]] = []
    varyings: dict[str, tuple[str, str]] = {}
    functions: list[_Function] = []
    local_size = (1, 1, 1)

    for line, chunk in _top_level(preprocess(source)):
        if not chunk:
            continue
        if m := _FUNC_RE.match(chunk):
            functions.append(_Function(line, *m.groups()))
        elif m := _LOCAL_RE.match(chunk):
            dims = _layout_ints(m.group(1))
            local_size = tuple(dims.get(f"local_size_{a}", 1) for a in "xyz")
        elif m := _BLOCK_RE.match(chunk):
            args, quals, elem, name = m.groups()
            # vec3/scalar-mixed blocks differ between std430 and MSL packing.
            if elem not in ("float", "int", "uint", "vec2", "vec4"):
                raise TranslationError(f"line {line}: unsupported buffer element {elem}")
            binding = _layout_ints(args)["binding"]
            if binding >= ROWS_SLOT:
                raise TranslationError(f"line {line}: buffer binding {binding} out of range")
            blocks.append((name, elem, binding, "readonly" not in quals.split()))
        elif m := _IMAGE_RE.match(chunk):
            args, quals, name = m.groups()
            q = quals.split()
            images.append((name, _layout_ints(args).get("binding", 0),
                           "writeonly" not in q, "readonly" not in q))
        elif m := _CONST_RE.match(chunk):
            consts.append((line, *m.groups()))
        elif m := _IO_RE.match(chunk):
            varyings[m.group(1)] = (m.group(2), m.group(3))
        elif m := _UNIFORM_RE.match(chunk):
            utype, rest = m.groups()
            for decl in rest.split(","):
                dm = _DECLARATOR_RE.match(decl.strip())
                if dm is None:
                    raise TranslationError(f"line {line}: cannot parse uniform {chunk!r}")
                name, count = dm.group(1), dm.group(2)
                if utype == "sampler2D" and count is None:
                    samplers.append(name)
                elif utype in UNIFORM_TYPES:
                    declared.append((name, utype, int(count or 1), count is not None))
                else:
                    raise TranslationError(f"line {line}: unsupported uniform type {utype}")
        else:
            raise TranslationError(f"line {line}: unsupported declaration {chunk[:80]!r}")

    # Reachability from main: prunes functions, then resources nothing uses.
    by_name: dict[str, list[_Function]] = {}
    for fn in functions:
        by_name.setdefault(fn.name, []).append(fn)
    if "main" not in by_name:
        raise TranslationError("shader has no main()")
    used: set[str] = set()
    todo = ["main"]
    reached: set[str] = set()
    while todo:
        name = todo.pop()
        if name in reached:
            continue
        reached.add(name)
        for fn in by_name[name]:
            idents = set(_IDENT_RE.findall(fn.body))
            used |= idents
            todo.extend(idents & by_name.keys())

    bodies = "\n".join(fn.body for fn in functions if fn.name in reached)
    result = Translation("", f"gg_{stage}", local_size)
    result.diagonal_in_place = any(
        reads and writes and any(
            re.search(r"\.x\s*[+-]", load) and re.search(r"\.y\s*[+-]", load)
            for load in re.findall(rf"\bimageLoad\s*\(\s*{name}\b[^;]*;", bodies))
        for name, _, reads, writes in images)
    offset = 0
    fields: list[str] = []
    for name, utype, count, is_array in declared:
        if name not in used or name in result.uniforms:
            continue
        _, _, size, align = UNIFORM_TYPES[utype]
        offset = (offset + align - 1) // align * align
        result.uniforms[name] = Uniform(name, utype, count, is_array, offset)
        offset += size * count
        fields.append(f"    {utype} {name}{f'[{count}]' if is_array else ''};")
    result.uniform_bytes = (offset + 15) // 16 * 16

    members: list[str] = []
    args: list[str] = []
    inits: list[str] = []
    if fields:
        members.append("    constant Uniforms& _u;")
        args.append(f"constant Uniforms& _u [[buffer({UNIFORM_SLOT})]]")
        inits.append("_u")
    slot = 0
    for name in samplers:
        if name not in used:
            continue
        result.samplers[name] = slot
        members.append(f"    sampler2D {name};")
        args.append(f"texture2d<float, access::sample> _t{slot} [[texture({slot})]]")
        args.append(f"sampler _s{slot} [[sampler({slot})]]")
        inits.append(f"{{_t{slot}, _s{slot}}}")
        slot += 1
    for name, binding, reads, writes in images:
        if name not in used:
            continue
        kind, access = ("image2D_rw", "read_write") if reads else ("image2D_w", "write")
        result.images.append(Image(name, binding, slot, writes))
        members.append(f"    {kind} {name};")
        args.append(f"texture2d<float, access::{access}> _t{slot} [[texture({slot})]]")
        inits.append(f"{{_t{slot}}}")
        slot += 1
    for name, elem, binding, writes in blocks:
        if name not in used:
            continue
        result.buffers[binding] = writes
        space = "device" if writes else "const device"
        members.append(f"    {space} {elem}* {name};")
        args.append(f"{space} {elem}* _b{binding} [[buffer({binding})]]")
        inits.append(f"_b{binding}")

    if stage == "compute":
        members.append("    uint3 gl_GlobalInvocationID;")
        args.append(f"constant uint2& _rows [[buffer({ROWS_SLOT})]]")
        args.append("uint3 _pos [[thread_position_in_grid]]")
        inits.append("uint3(_pos.x, _rows.x + _rows.y * _pos.y, _pos.z)")
        entry = (f"kernel void {result.entry}({', '.join(args)}) {{\n"
                 f"    Shader _shader{{{', '.join(inits)}}};\n    _shader.glsl_main();\n}}\n")
    else:
        (in_type, in_name), (out_type, out_name) = varyings["in"], varyings["out"]
        members += [f"    {in_type} {in_name};", f"    {out_type} {out_name};"]
        args.insert(0, "FullscreenOut _in [[stage_in]]")
        inits += ["_in.uv", f"{out_type}(0.0)"]
        # Row 0 of a texture is v_uv.y = 0 in GL's offscreen convention. Metal's
        # NDC is flipped relative to texture rows, hence the negated y.
        entry = ("vertex FullscreenOut gg_fullscreen(uint id [[vertex_id]]) {\n"
                 "    vec2 uv = vec2(float((id << 1) & 2), float(id & 2));\n"
                 "    return {vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv};\n}\n"
                 f"fragment vec4 {result.entry}({', '.join(args)}) {{\n"
                 f"    Shader _shader{{{', '.join(inits)}}};\n    _shader.glsl_main();\n"
                 f"    return _shader.{out_name};\n}}\n")

    def rewrite(body: str) -> str:
        return _IDENT_RE.sub(
            lambda m: f"_u.{m.group(0)}" if m.group(0) in result.uniforms else m.group(0), body)

    parts = [_PRELUDE]
    if fields:
        parts.append("struct Uniforms {\n" + "\n".join(fields) + "\n};\n")
    if stage == "fragment":
        parts.append("struct FullscreenOut { vec4 pos [[position]]; vec2 uv; };\n")
    parts += [f"#line {ln}\nconstant {t} {n} = {v};\n" for ln, t, n, v in consts]
    parts.append("struct Shader {\n" + "\n".join(members) + "\n")
    for fn in functions:
        if fn.name in reached:
            name = "glsl_main" if fn.name == "main" else fn.name
            parts.append(f"#line {fn.line}\n{fn.ret} {name}({_params(fn.params)}) "
                         f"{rewrite(fn.body)}\n")
    parts.append("};\n" + entry)
    result.source = "".join(parts)
    return result

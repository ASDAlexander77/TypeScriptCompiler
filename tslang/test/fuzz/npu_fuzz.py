#!/usr/bin/env python3
"""Random npuRun graphs, their results against the same computed here (docs/npu.md).

The compiler in the NPU's driver gave wrong numbers for some graphs, with no error (#1572, #1592). This makes graphs
of every operation, alone, fed by others and followed by others, and compares each element. It needs an Intel NPU,
and tslang with its libraries (TSLANG_LIB_PATH, LLVM_LIB_PATH, GC_LIB_PATH, DEFAULT_LIB_PATH as for --emit=exe):

    python npu_fuzz.py --tslang <build>/bin/tslang.exe --count 200
    python npu_fuzz.py --tslang ... --ops conv2d,maxpool2d --first 1000 --count 100
    python npu_fuzz.py --tslang ... --first 1234 --count 1 --show     (one graph again, with its text)

A graph is its seed (and --ops): the same one each time. WRONG is a wrong result, REFUSED a graph the NPU's compiler
would not take (an error, when the program runs). The exit code is 1 when there was a wrong one.

Each result is computed twice, as Python's floats and rounded to f16 after every operation: an element may differ by
1% of the largest, or by 8 times what that rounding changed. Run it alone: not beside a build or a test run.
"""
import argparse
import collections
import itertools
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile


def f16(value):
    if value != value or math.isinf(value):
        return value
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def size(shape):
    return math.prod(shape)


def strides_of(shape):
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    return strides


def places(shape):
    return itertools.product(*map(range, shape))


class Skip(Exception):
    """not a graph to make: too big, too many inputs or axes"""


class Tensor:
    """a value of the graph: its elements, the same with every operation rounded, its sizes and its TypeScript"""

    def __init__(self, shape, exact, rounded, text):
        self.shape = tuple(shape)
        self.exact = exact
        self.rounded = rounded
        self.text = text
        if len(exact) != size(self.shape):
            raise AssertionError((text, shape, len(exact)))
        if len(exact) > 6000 or len(self.shape) > 5:
            raise Skip()

    @property
    def rank(self):
        return len(self.shape)


def made(shape, compute, text, *operands):
    """compute(elements of each operand) -> the result's elements"""
    return Tensor(shape, compute(*[x.exact for x in operands]),
                  [f16(v) for v in compute(*[x.rounded for x in operands])], text)


def taken(x, shape, indices, text):
    """a view: the elements of x at the indices"""
    return Tensor(shape, [x.exact[i] for i in indices], [x.rounded[i] for i in indices], text)


# ---- the operations

def reshape(x, shape):
    return Tensor(shape, x.exact, x.rounded, "npuReshape(%s, [%s])" % (x.text, ", ".join(map(str, shape))))


def transpose(x, order):
    strides = strides_of(x.shape)
    shape = [x.shape[o] for o in order]
    moved = [strides[o] for o in order]
    return taken(x, shape, [sum(a * b for a, b in zip(p, moved)) for p in places(shape)],
                 "npuTranspose(%s, [%s])" % (x.text, ", ".join(map(str, order))))


def cut(x, axis, start, end, step=1):
    strides = strides_of(x.shape)
    shape = list(x.shape)
    shape[axis] = len(range(start, end, step))
    return taken(x, shape, [sum((start + i * step if d == axis else i) * strides[d] for d, i in enumerate(p))
                            for p in places(shape)],
                 "npuSlice(%s, %d, %d, %d%s)" % (x.text, axis, start, end, ", %d" % step if step != 1 else ""))


def concat(parts, axis):
    shape = list(parts[0].shape)
    shape[axis] = sum(x.shape[axis] for x in parts)
    outer = size(shape[:axis])

    def compute(*elements):
        result = []
        for o in range(outer):
            for x, v in zip(parts, elements):
                n = size(x.shape[axis:])
                result += v[o * n:(o + 1) * n]
        return result
    return made(shape, compute, "npuConcat([%s], %d)" % (", ".join(x.text for x in parts), axis), *parts)


def unary(x, function, text):
    return made(x.shape, lambda v: [function(a) for a in v], text % ((x.text,) * text.count("%s")), x)


def sigmoid(a):
    return 1 / (1 + math.exp(-a))


UNARY = {
    "relu": (lambda a: max(a, 0.0), "Math.max(%s, 0)"), "npuRelu": (lambda a: max(a, 0.0), "npuRelu(%s)"),
    "abs": (abs, "Math.abs(%s)"), "tanh": (math.tanh, "Math.tanh(%s)"), "sigmoid": (sigmoid, "npuSigmoid(%s)"),
    "exp": (lambda a: math.exp(min(a, 50)), "Math.exp(%s)"), "double": (lambda a: a * 2, "(%s * 2)"),
    "plus": (lambda a: a + 0.5, "(%s + 0.5)"), "negative": (lambda a: -a, "(-%s)"),
    "clamp": (lambda a: min(max(a, -0.2), 0.3), "Math.min(Math.max(%s, -0.2), 0.3)"),
    "gelu": (lambda a: 0.5 * a * (1 + math.erf(a / math.sqrt(2))), "npuGelu(%s)"),
    "geluTanh": (lambda a: 0.5 * a * (1 + math.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a ** 3))),
                 "npuGelu(%s, { approximate: \"tanh\" })"),
    "square": (lambda a: a * a, "(%s ** 2)"),
}

BINARY = {
    "add": (lambda a, b: a + b, "(%s + %s)"), "subtract": (lambda a, b: a - b, "(%s - %s)"),
    "multiply": (lambda a, b: a * b, "(%s * %s)"), "max": (max, "Math.max(%s, %s)"), "min": (min, "Math.min(%s, %s)"),
    "divide": (lambda a, b: a / (abs(b) + 1), "(%s / (Math.abs(%s) + 1))"),
}


def broadcast(x, shape):
    """the index into x of each element of the shape"""
    full = (1,) * (len(shape) - x.rank) + x.shape
    strides = [0 if d == 1 else s for d, s in zip(full, strides_of(full))]
    return [sum(i * s for i, s in zip(p, strides)) for p in places(shape)]


def joined(*tensors):
    rank = max(x.rank for x in tensors)
    return [max(x.shape[d - rank + x.rank] if d - rank + x.rank >= 0 else 1 for x in tensors) for d in range(rank)]


def binary(x, y, name):
    function, text = BINARY[name]
    shape = joined(x, y)
    a, b = broadcast(x, shape), broadcast(y, shape)
    return made(shape, lambda v, w: [function(v[i], w[j]) for i, j in zip(a, b)], text % (x.text, y.text), x, y)


def select(c, d, x, y):
    """c > d ? x : y, c and d inputs: exact, so that the choice is the same"""
    shape = joined(c, d, x, y)
    at = [broadcast(t, shape) for t in (c, d, x, y)]
    return made(shape, lambda *v: [v[2][k] if v[0][i] > v[1][j] else v[3][m] for i, j, k, m in zip(*at)],
                "(%s > %s ? %s : %s)" % (c.text, d.text, x.text, y.text), c, d, x, y)


def rows(x, function, text, *others):
    n = x.shape[-1]
    return made(x.shape, lambda v, *o: [r for at in range(0, len(v), n) for r in function(v[at:at + n], *o)], text,
                x, *others)


def softmax_row(row):
    top = max(row)
    e = [math.exp(a - top) for a in row]
    total = math.fsum(e)
    return [a / total for a in e]


def softmax(x):
    return rows(x, softmax_row, "npuSoftmax(%s)" % x.text)


def layer_norm(x, gamma=None, beta=None, epsilon=1e-5):
    def row(v, *scales):
        mean = math.fsum(v) / len(v)
        deviation = math.sqrt(math.fsum((a - mean) ** 2 for a in v) / len(v) + epsilon)
        v = [(a - mean) / deviation for a in v]
        return [a * g + b for a, g, b in zip(v, *scales)] if scales else v
    scales = [gamma, beta] if gamma else []
    return rows(x, row, "npuLayerNorm(%s)" % ", ".join(t.text for t in [x] + scales), *scales)


def group_norm(x, groups, gamma=None, beta=None, epsilon=1e-5):
    n, c = x.shape[:2]
    inner = size(x.shape[2:])

    def compute(v, *scales):
        result = []
        each = c // groups * inner
        for at in range(0, len(v), each):
            part = v[at:at + each]
            mean = math.fsum(part) / each
            deviation = math.sqrt(math.fsum((a - mean) ** 2 for a in part) / each + epsilon)
            result += [(a - mean) / deviation for a in part]
        if scales:
            result = [a * scales[0][i // inner % c] + scales[1][i // inner % c] for i, a in enumerate(result)]
        return result
    scales = [gamma, beta] if gamma else []
    return made(x.shape, compute, "npuGroupNorm(%s)" % ", ".join([x.text, str(groups)] + [t.text for t in scales]), x,
                *scales)


def batch_norm(x, gamma, beta, mean, variance):
    c, inner = x.shape[1], size(x.shape[2:])

    def compute(v, g, b, m, s):
        return [(a - m[i // inner % c]) / math.sqrt(s[i // inner % c] + 1e-5) * g[i // inner % c] + b[i // inner % c]
                for i, a in enumerate(v)]
    return made(x.shape, compute, "npuBatchNorm(%s)" % ", ".join(t.text for t in (x, gamma, beta, mean, variance)), x,
                gamma, beta, mean, variance)


def matmul(x, y, flip=""):
    """flip: "", "A" or "B", the operand transposed"""
    m, k = x.shape[-2:] if flip != "A" else x.shape[:-3:-1]
    k2, n = y.shape[-2:] if flip != "B" else y.shape[:-3:-1]
    assert k == k2
    lead = max(x.rank, y.rank) - 2
    xs, ys = [(1,) * (lead - t.rank + 2) + t.shape[:-2] for t in (x, y)]
    batch = [max(a, b) for a, b in zip(xs, ys)]
    xb = [0 if d == 1 else s for d, s in zip(xs, strides_of(xs))]
    yb = [0 if d == 1 else s for d, s in zip(ys, strides_of(ys))]
    if size(batch) * m * n * k > 150000:
        raise Skip()

    def compute(v, w):
        result = []
        for p in places(batch):
            at = sum(a * b for a, b in zip(p, xb)) * m * k
            bt = sum(a * b for a, b in zip(p, yb)) * k * n
            left = [[v[at + (j * m + i if flip == "A" else i * k + j)] for j in range(k)] for i in range(m)]
            right = [[w[bt + (j * k + i if flip == "B" else i * n + j)] for i in range(k)] for j in range(n)]
            result += [math.fsum(a * b for a, b in zip(r, c)) for r in left for c in right]
        return result
    option = ", { transpose%s: true }" % flip if flip else ""
    return made(batch + [m, n], compute, "npuMatMul(%s, %s%s)" % (x.text, y.text, option), x, y)


def attention(q, k, v, causal):
    length, d = q.shape[-2:]
    keys, width = v.shape[-2:]
    batch = size(q.shape[:-2])
    scale = 1 / math.sqrt(d)

    def compute(qs, ks, vs):
        result = []
        for b in range(batch):
            for i in range(length):
                query = qs[(b * length + i) * d:(b * length + i + 1) * d]
                seen = range(i + 1 if causal else keys)
                seen = [j for j in seen if j < keys]
                weights = softmax_row([scale * math.fsum(a * c for a, c in zip(query, ks[(b * keys + j) * d:]))
                                       for j in seen])
                result += [math.fsum(w * vs[(b * keys + j) * width + o] for w, j in zip(weights, seen))
                           for o in range(width)]
        return result
    return made(q.shape[:-1] + (width,), compute,
                "npuAttention(%s, %s, %s%s)" % (q.text, k.text, v.text, ", { causal: true }" if causal else ""), q, k, v)


def listed(values):
    return str(values[0]) if len(values) == 1 else "[%s]" % ", ".join(map(str, values))


def convolution(x, w, strides, pads, dilations, groups, name):
    spatial = x.rank - 2
    n, c = x.shape[:2]
    o, each = w.shape[:2]
    assert each * groups == c and o % groups == 0
    out = [(x.shape[2 + d] + 2 * pads[d] - dilations[d] * (w.shape[2 + d] - 1) - 1) // strides[d] + 1
           for d in range(spatial)]
    if min(out) < 1 or n * o * size(out) * size(w.shape[1:]) > 150000:
        raise Skip()
    xs, ws = strides_of(x.shape), strides_of(w.shape)
    # for each place of the result: the elements of the image and of the filter that meet there
    meets = []
    for p in places(out):
        pairs = []
        for k in places(w.shape[2:]):
            at = [p[d] * strides[d] - pads[d] + k[d] * dilations[d] for d in range(spatial)]
            if all(0 <= a < x.shape[2 + d] for d, a in enumerate(at)):
                pairs.append((sum(a * s for a, s in zip(at, xs[2:])), sum(a * s for a, s in zip(k, ws[2:]))))
        meets.append(pairs)

    def compute(v, f):
        result = []
        for image in range(n):
            for filter_ in range(o):
                group = filter_ // (o // groups)
                for pairs in meets:
                    result.append(math.fsum(v[image * xs[0] + (group * each + i) * xs[1] + a] *
                                            f[filter_ * ws[0] + i * ws[1] + b] for i in range(each) for a, b in pairs))
        return result
    options = []
    for key, values, usual in (("strides", strides, 1), ("pads", pads, 0), ("dilations", dilations, 1)):
        if any(v != usual for v in values):
            options.append("%s: %s" % (key, listed(values)))
    if groups > 1 and name != "npuDepthwiseConv2d":
        options.append("groups: %d" % groups)
    return made([n, o] + out, compute,
                "%s(%s, %s%s)" % (name, x.text, w.text, ", { %s }" % ", ".join(options) if options else ""), x, w)


def pooled(x, kernel, strides, pads, kind):
    spatial = x.rank - 2
    out = [(x.shape[2 + d] + 2 * pads[d] - kernel[d]) // strides[d] + 1 for d in range(spatial)]
    if min(out) < 1:
        raise Skip()
    inner = strides_of(x.shape)[2:]
    windows = []
    for p in places(out):
        at = [[a for a in range(p[d] * strides[d] - pads[d], p[d] * strides[d] - pads[d] + kernel[d])
               if 0 <= a < x.shape[2 + d]] for d in range(spatial)]
        windows.append([sum(a * s for a, s in zip(q, inner)) for q in itertools.product(*at)])
    each = size(x.shape[2:])

    def compute(v):
        result = []
        for at in range(0, len(v), each):
            for window in windows:
                values = [v[at + i] for i in window]
                result.append(max(values) if kind == "Max" else math.fsum(values) / len(values))
        return result
    options = ["kernel: " + listed(kernel)]
    if strides != kernel:
        options.append("strides: " + listed(strides))
    if any(pads):
        options.append("pads: " + listed(pads))
    name = "npu%sPool%s" % (kind, {1: "1d", 2: "", 3: "3d"}[spatial])
    return made(list(x.shape[:2]) + out, compute, "%s(%s, { %s })" % (name, x.text, ", ".join(options)), x)


def reduced(x, axes, kind, keep, listed_axes):
    axes = sorted(axes)
    strides = strides_of(x.shape)
    rest = [d for d in range(x.rank) if d not in axes]
    inside = [sum(i * strides[a] for i, a in zip(p, axes)) for p in places([x.shape[a] for a in axes])]
    starts = [sum(i * strides[a] for i, a in zip(p, rest)) for p in places([x.shape[d] for d in rest])]
    function = {"npuSum": math.fsum, "npuMean": lambda v: math.fsum(v) / len(v), "npuReduceMax": max,
                "npuReduceMin": min}[kind]
    shape = [1 if d in axes else s for d, s in enumerate(x.shape)] if keep else [x.shape[d] for d in rest]
    which = "[%s]" % ", ".join(map(str, axes)) if listed_axes else str(axes[0])
    return made(shape, lambda v: [function([v[s + i] for i in inside]) for s in starts],
                "%s(%s, %s%s)" % (kind, x.text, which, ", true" if keep else ""), x)


def global_pool(x, kind):
    r = reduced(x, range(2, x.rank), "npuReduceMax" if kind == "Max" else "npuMean", True, True)
    return Tensor(r.shape, r.exact, r.rounded, "npuGlobal%sPool(%s)" % (kind, x.text))


def gather(x, indices, axis):
    strides = strides_of(x.shape)
    chosen = [int(i) for i in indices.exact]
    shape = x.shape[:axis] + indices.shape + x.shape[axis + 1:]
    at = []
    for before in places(x.shape[:axis]):
        for i in chosen:
            for after in places(x.shape[axis + 1:]):
                p = before + (i if i >= 0 else i + x.shape[axis],) + after
                at.append(sum(a * s for a, s in zip(p, strides)))
    return taken(x, shape, at, "npuGather(%s, %s, %d)" % (x.text, indices.text, axis))


def scatter(x, indices, updates, axis):
    strides = strides_of(x.shape)
    chosen = [int(i) for i in indices.exact]
    at = [sum((chosen[i] if d == axis else i) * strides[d] for d, i in enumerate(p)) for p in places(updates.shape)]

    def compute(v, u, _):
        result = list(v)
        for i, a in zip(at, u):
            result[i] = a
        return result
    return made(x.shape, compute, "npuScatter(%s, %s, %s, %d)" % (x.text, indices.text, updates.text, axis), x, updates,
                indices)


def top_k(x, k, axis, largest, indices):
    strides = strides_of(x.shape)
    shape = list(x.shape)
    shape[axis] = k

    def compute(v):
        result = [0.0] * size(shape)
        out = strides_of(shape)
        for p in places([1 if d == axis else s for d, s in enumerate(x.shape)]):
            at = sum(a * s for a, s in zip(p, strides))
            to = sum(a * s for a, s in zip(p, out))
            line = sorted(range(x.shape[axis]), key=lambda i: v[at + i * strides[axis]], reverse=largest)[:k]
            for i, place in enumerate(line):
                result[to + i * out[axis]] = float(place) if indices else v[at + place * strides[axis]]
        return result
    return made(shape, compute, "npuTopK%s(%s, %d, { axis: %d%s })" % ("Indices" if indices else "", x.text, k, axis,
                                                                     "" if largest else ", largest: false"), x)


def padded(x, pads, mode, value):
    strides = strides_of(x.shape)
    shape = [a + s + b for s, (a, b) in zip(x.shape, pads)]

    def source(i, n):
        if 0 <= i < n:
            return i
        if mode == "constant":
            return None
        if mode == "edge":
            return 0 if i < 0 else n - 1
        if mode == "reflect":
            return -i if i < 0 else 2 * n - 2 - i
        return -i - 1 if i < 0 else 2 * n - 1 - i
    at = []
    for p in places(shape):
        q = [source(i - a, n) for i, (a, _), n in zip(p, pads, x.shape)]
        at.append(None if None in q else sum(i * s for i, s in zip(q, strides)))
    option = "" if mode == "constant" and value == 0 else \
        ", { mode: \"%s\"%s }" % (mode, ", value: %s" % value if mode == "constant" else "")
    return made(shape, lambda v: [value if i is None else v[i] for i in at],
                "npuPad(%s, [%s]%s)" % (x.text, ", ".join("[%d, %d]" % p for p in pads), option), x)


def resized(x, sizes, mode, align):
    """the last axes to the sizes, one axis after another (what the kernels of linear and cubic are)"""
    def weights(n, m):
        result = []
        for i in range(m):
            if mode == "nearest":
                result.append([(i * n // m, 1.0)])
                continue
            at = (i * (n - 1) / (m - 1) if m > 1 else 0.0) if align else (i + 0.5) * n / m - 0.5
            low = math.floor(at)
            t = at - low
            if mode == "linear":
                taps = ((low, 1 - t), (low + 1, t))
            else:
                a = -0.75

                def near(s):
                    return ((a + 2) * s - (a + 3)) * s * s + 1

                def far(s):
                    return ((a * s - 5 * a) * s + 8 * a) * s - 4 * a
                taps = ((low - 1, far(t + 1)), (low, near(t)), (low + 1, near(1 - t)), (low + 2, far(2 - t)))
            result.append([(min(max(p, 0), n - 1), w) for p, w in taps])
        return result

    def compute(v):
        shape = list(x.shape)
        for k, m in enumerate(sizes):
            d = x.rank - len(sizes) + k
            table = weights(shape[d], m)
            strides = strides_of(shape)
            new = shape[:d] + [m] + shape[d + 1:]
            v = [math.fsum(w * v[sum(i * s for e, (i, s) in enumerate(zip(p, strides)) if e != d) + q * strides[d]]
                           for q, w in table[p[d]]) for p in places(new)]
            shape = new
        return v
    options = [] if mode == "nearest" else ["mode: \"%s\"" % mode] + (["alignCorners: true"] if align else [])
    return made(list(x.shape[:x.rank - len(sizes)]) + list(sizes), compute,
                "npuResize(%s, [%s]%s)" % (x.text, ", ".join(map(str, sizes)),
                                           ", { %s }" % ", ".join(options) if options else ""), x)


# ---- graphs

class Graph:
    STEPS = (7919, 104729, 611953, 15485863, 32452843, 49979687, 67867967, 86028121)
    ROUNDS = (1013, 997, 991, 983, 977, 971, 967, 953)

    def __init__(self, seed, names):
        self.random = random.Random(seed)
        self.inputs = []  # (elements, sizes)
        self.used = []    # what it is made of, for the summary
        self.name = self.random.choice(names)
        self.style = self.random.choice(("alone", "fed", "then", "both"))
        self.used.append(self.name)
        x = getattr(self, "op_" + self.name)()
        if self.style in ("then", "both"):
            for _ in range(self.random.choice((1, 1, 2))):
                x = self.then(x)
        if x.text[0] == "i":  # an input as it is
            raise Skip()
        self.result = x

    # inputs
    def given(self, shape, kind="value", limit=0):
        if len(self.inputs) == 8 or size(shape) > 4000:
            raise Skip()
        k = len(self.inputs)
        step, rounds = self.STEPS[k], self.ROUNDS[k]
        n = size(shape)
        if kind == "value":
            # (a step the modulus does not divide: distinct values along any line shorter than it)
            values = [f16((i * step % rounds) / rounds - 0.5) for i in range(n)]
            source = "made(%d, %d, %d, -0.5)" % (n, step % rounds, rounds)
        elif kind == "positive":
            values = [f16((i * step % rounds) / rounds + 0.5) for i in range(n)]
            source = "made(%d, %d, %d, 0.5)" % (n, step % rounds, rounds)
        elif kind == "negative":  # (a pad of a max pooling taken as 0 shows)
            values = [f16((i * step % rounds) / rounds - 1.25) for i in range(n)]
            source = "made(%d, %d, %d, -1.25)" % (n, step % rounds, rounds)
        else:  # whole numbers below the limit, distinct when they are no more than it
            values = [float((i * self.random_step(limit) + 1) % limit) for i in range(n)]
            source = "[%s]" % ", ".join("%d" % v for v in values)
        name = "i%d" % k
        self.inputs.append((source, shape))
        return Tensor(shape, values, values, name)

    def random_step(self, limit):
        for step in (7, 5, 3, 2, 1):
            if math.gcd(step, limit) == 1:
                return step
        return 1

    def operand(self, shape):
        """a value of these sizes: an input, or made of some when the graph's operation is to be fed"""
        r = self.random
        shape = list(shape)
        if self.style in ("alone", "then") or r.random() < 0.35:
            return self.given(shape)
        how = r.choice(("reshape", "transpose", "slice", "unary", "unary", "binary", "softmax", "then-view", "pad", "concat",
                        "matmul"))
        self.used.append("<" + how)
        if how == "reshape":
            return reshape(self.given(self.other_sizes(shape)), shape)
        if how == "transpose" and len(shape) > 1:
            order = list(range(len(shape)))
            r.shuffle(order)
            before = [0] * len(shape)
            for to, o in enumerate(order):
                before[o] = shape[to]
            return transpose(self.given(before), order)
        if how == "slice":
            axis = r.randrange(len(shape))
            low, high = r.randrange(3), r.randrange(3)
            whole = list(shape)
            whole[axis] += low + high
            return cut(self.given(whole), axis, low, low + shape[axis])
        if how == "binary":
            return binary(self.given(shape), self.given(self.stretched(shape)), r.choice(list(BINARY)))
        if how == "softmax":
            return softmax(self.given(shape))
        if how == "then-view":
            return reshape(unary(self.given(self.other_sizes(shape)), *UNARY[r.choice(list(UNARY))]), shape)
        if how == "pad" and shape[-1] > 2:
            return padded(self.given(shape[:-1] + [shape[-1] - 2]), [(0, 0)] * (len(shape) - 1) + [(1, 1)], "constant", 0)
        if how == "concat" and shape[0] > 1:
            first = r.randrange(1, shape[0])
            return concat([self.given([first] + shape[1:]), self.given([shape[0] - first] + shape[1:])], 0)
        if how == "matmul" and len(shape) in (2, 3):
            return matmul(self.given(shape[:-1] + [4]), self.given([4, shape[-1]]))
        return unary(self.given(shape), *UNARY[r.choice(list(UNARY))])

    def other_sizes(self, shape):
        r = self.random
        s = list(shape)
        for _ in range(r.choice((1, 1, 2))):
            i = r.randrange(len(s))
            if len(s) > 1 and i + 1 < len(s) and r.random() < 0.5:
                s[i:i + 2] = [s[i] * s[i + 1]]
            elif len(s) < 5:
                factors = [f for f in (1, 2, 3, 4) if s[i] % f == 0]
                f = r.choice(factors)
                s[i:i + 1] = [f, s[i] // f]
        return s

    def stretched(self, shape):
        r = self.random
        s = [1 if r.random() < 0.4 else d for d in shape]
        while len(s) > 1 and s[0] == 1 and r.random() < 0.5:
            s = s[1:]
        return s

    def then(self, x):
        """something more of x"""
        r = self.random
        if x.rank == 0:
            return unary(x, *UNARY["double"])
        how = r.choice(("unary", "unary", "binary", "binary", "transpose", "reshape", "reduce", "softmax", "slice", "pool",
                        "concat", "norm"))
        self.used.append(">" + how)
        if how == "binary":
            return binary(x, self.operand(self.stretched(x.shape)), r.choice(list(BINARY)))
        if how == "transpose" and x.rank > 1:
            order = list(range(x.rank))
            r.shuffle(order)
            return transpose(x, order)
        if how == "reshape":
            return reshape(x, self.other_sizes(x.shape))
        if how == "reduce":
            axes = r.sample(range(x.rank), r.randrange(1, x.rank + 1))
            return reduced(x, axes, r.choice(("npuSum", "npuMean", "npuReduceMax", "npuReduceMin")), r.random() < 0.5,
                           len(axes) > 1)
        if how == "softmax":
            return softmax(x)
        if how == "slice":
            axis = r.randrange(x.rank)
            start = r.randrange(x.shape[axis])
            return cut(x, axis, start, r.randrange(start, x.shape[axis]) + 1)
        if how == "pool" and x.rank == 4 and min(x.shape[2:]) > 1:
            return pooled(x, [2, 2], [2, 2], [0, 0], r.choice(("Max", "Avg")))
        if how == "concat":
            return concat([x, self.operand(x.shape)], r.randrange(x.rank))
        if how == "norm" and x.shape[-1] > 2:
            return layer_norm(x)
        return unary(x, *UNARY[r.choice(list(UNARY))])

    # the operations, each of sizes and options of its own
    def sizes(self, rank, choices=(1, 2, 3, 4, 5, 8, 16)):
        return [self.random.choice(choices) for _ in range(rank)]

    def op_matmul(self):
        r = self.random
        m, k, n = self.sizes(3, (1, 2, 3, 5, 8, 16, 17))
        lead = self.sizes(r.choice((0, 0, 1, 1, 2)), (1, 2, 3, 4, 8))
        other = [1 if r.random() < 0.3 else d for d in lead] if r.random() < 0.7 else []
        flip = r.choice(("", "", "A", "B"))
        a = lead + ([k, m] if flip == "A" else [m, k])
        b = other + ([n, k] if flip == "B" else [k, n])
        return matmul(self.operand(a), self.operand(b), flip)

    def op_attention(self):
        r = self.random
        lead = self.sizes(r.choice((0, 1, 2)), (1, 2, 4))
        length, keys = self.sizes(2, (2, 3, 5, 8, 16))
        d, width = self.sizes(2, (2, 4, 8, 16))
        return attention(self.operand(lead + [length, d]), self.operand(lead + [keys, d]),
                         self.operand(lead + [keys, width]), r.random() < 0.5)

    def convolved(self, spatial, name):
        r = self.random
        groups = r.choice((1, 1, 1, 2, 3)) if name != "npuDepthwiseConv2d" else r.choice((2, 3, 4, 8, 16))
        each = r.choice((1, 2, 3, 4, 8)) if name != "npuDepthwiseConv2d" else 1
        o = groups * r.choice((1, 2, 3, 5, 8))
        kernel = self.sizes(spatial, (1, 2, 3, 5) if spatial < 3 else (1, 2, 3))
        image = self.sizes(spatial, (4, 5, 7, 8, 12, 16) if spatial < 3 else (3, 4, 5, 6))
        strides = self.sizes(spatial, (1, 1, 2, 3))
        dilations = self.sizes(spatial, (1, 1, 1, 2))
        if r.random() < 0.5:
            kernel, strides, dilations = [[v[0]] * spatial for v in (kernel, strides, dilations)]
        pads = [r.choice((0, 0, k // 2, k // 2, 1)) for k in kernel]
        x = self.operand([r.choice((1, 1, 2, 3)), groups * each] + image)
        w = self.operand([o, each] + kernel)
        return convolution(x, w, strides, pads, dilations, groups, name)

    def op_conv1d(self):
        return self.convolved(1, "npuConv1d")

    def op_conv2d(self):
        return self.convolved(2, "npuConv2d")

    def op_conv3d(self):
        return self.convolved(3, "npuConv3d")

    def op_depthwise(self):
        return self.convolved(2, "npuDepthwiseConv2d")

    def pooling(self, spatial, kind):
        r = self.random
        kernel = self.sizes(spatial, (2, 3, 4) if spatial < 3 else (1, 2, 3))
        strides = list(kernel) if r.random() < 0.5 else self.sizes(spatial, (1, 2, 3))
        pads = [r.choice((0, 0, k // 2)) for k in kernel]
        return pooled(self.operand(self.sizes(1, (1, 2, 3)) + self.sizes(1) + self.sizes(spatial, (4, 5, 7, 8, 12))),
                      kernel, strides, pads, kind)

    def op_maxpool1d(self):
        return self.pooling(1, "Max")

    def op_avgpool1d(self):
        return self.pooling(1, "Avg")

    def op_maxpool2d(self):
        return self.pooling(2, "Max")

    def op_avgpool2d(self):
        return self.pooling(2, "Avg")

    def op_maxpool3d(self):
        return self.pooling(3, "Max")

    def op_avgpool3d(self):
        return self.pooling(3, "Avg")

    def op_globalpool(self):
        r = self.random
        return global_pool(self.operand(self.sizes(2) + self.sizes(r.choice((1, 2, 3)), (2, 3, 5, 8))),
                           r.choice(("Max", "Avg")))

    def op_layernorm(self):
        shape = self.sizes(self.random.choice((1, 2, 3, 4))) + self.sizes(1, (3, 4, 8, 16, 17))
        x = self.operand(shape)
        return layer_norm(x, self.given(shape[-1:]), self.given(shape[-1:])) if self.random.random() < 0.6 else layer_norm(x)

    def op_groupnorm(self):
        r = self.random
        groups = r.choice((1, 2, 3, 4))
        c = groups * r.choice((1, 2, 4))
        x = self.operand([r.choice((1, 2, 3)), c] + self.sizes(r.choice((1, 2, 3)), (2, 3, 4, 6)))
        return group_norm(x, groups, self.given([c]), self.given([c])) if r.random() < 0.6 else group_norm(x, groups)

    def op_batchnorm(self):
        r = self.random
        c = r.choice((1, 2, 3, 8, 16))
        x = self.operand([r.choice((1, 2, 4)), c] + self.sizes(r.choice((1, 2)), (2, 3, 5, 8)))
        return batch_norm(x, self.given([c]), self.given([c]), self.given([c]), self.given([c], "positive"))

    def op_concat(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3, 4)))
        axis = r.randrange(len(shape))
        parts = []
        for _ in range(r.choice((2, 2, 3, 4))):
            s = list(shape)
            s[axis] = r.choice((1, 2, 3, 8))
            parts.append(self.operand(s))
        return concat(parts, axis)

    def op_slice(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3, 4)), (2, 3, 5, 8, 16))
        axis = r.randrange(len(shape))
        start = r.randrange(shape[axis])
        return cut(self.operand(shape), axis, start, r.randrange(start, shape[axis]) + 1, r.choice((1, 1, 2, 3)))

    def op_transpose(self):
        shape = self.sizes(self.random.choice((2, 3, 4, 5)), (1, 2, 3, 4, 8))
        order = list(range(len(shape)))
        self.random.shuffle(order)
        return transpose(self.operand(shape), order)

    def op_gather(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3)), (2, 3, 5, 8, 16))
        axis = r.randrange(len(shape))
        return gather(self.operand(shape), self.given(self.sizes(r.choice((1, 1, 2)), (1, 2, 3, 6)), "index", shape[axis]),
                      axis)

    def op_scatter(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3)), (2, 3, 5, 8, 16))
        axis = r.randrange(len(shape))
        x = self.operand(shape)
        k = r.randrange(1, shape[axis] + 1)
        return scatter(x, self.given([k], "index", shape[axis]),
                       self.operand(shape[:axis] + [k] + shape[axis + 1:]), axis)

    def op_topk(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3)), (2, 3, 5, 8, 16))
        axis = r.randrange(len(shape))
        indices = r.random() < 0.4
        # (indices of inputs alone: rounding may put two close values in the other order)
        x = self.given(shape) if indices else self.operand(shape)
        return top_k(x, r.randrange(1, shape[axis] + 1), axis, r.random() < 0.6, indices)

    def op_pad(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3, 4)), (2, 3, 5, 8))
        mode = r.choice(("constant", "constant", "edge", "reflect", "symmetric"))
        most = [2 if mode in ("constant", "edge") else min(2, n - 1) for n in shape]
        pads = [(r.randrange(m + 1), r.randrange(m + 1)) for m in most]
        if not any(a + b for a, b in pads):
            pads[-1] = (1, 1)
        return padded(self.operand(shape), pads, mode, r.choice((0, 0, 0.25)))

    def op_resize(self):
        r = self.random
        axes = 2
        shape = self.sizes(r.choice((1, 2)), (1, 2, 3)) + self.sizes(axes, (2, 3, 4, 5, 8))
        mode = r.choice(("nearest", "nearest", "linear", "cubic"))
        return resized(self.operand(shape), self.sizes(axes, (2, 3, 4, 6, 8, 10)), mode, r.random() < 0.4)

    def op_reduce(self):
        r = self.random
        x = self.operand(self.sizes(r.choice((1, 2, 3, 4, 5)), (1, 2, 3, 4, 8, 16)[:5]))
        axes = r.sample(range(x.rank), r.randrange(1, x.rank + 1))
        return reduced(x, axes, r.choice(("npuSum", "npuMean", "npuReduceMax", "npuReduceMin")), r.random() < 0.5,
                       len(axes) > 1 or r.random() < 0.2)

    def op_softmax(self):
        return softmax(self.operand(self.sizes(self.random.choice((1, 2, 3, 4)))))

    def op_unary(self):
        return unary(self.operand(self.sizes(self.random.choice((1, 2, 3, 4)))), *UNARY[self.random.choice(list(UNARY))])

    def op_binary(self):
        r = self.random
        shape = self.sizes(r.choice((1, 2, 3, 4)))
        a, b = self.operand(shape), self.operand(self.stretched(shape))
        if r.random() < 0.4:
            a, b = b, a
        return binary(a, b, r.choice(list(BINARY)))

    def op_select(self):
        shape = self.sizes(self.random.choice((1, 2, 3, 4)))
        return select(self.given(shape), self.given(self.stretched(shape)), self.operand(shape),
                      self.operand(self.stretched(shape)))


NAMES = sorted(name[3:] for name in dir(Graph) if name.startswith("op_"))


def graph_of(seed, names):
    """the seed's graph: the first that fits of those its numbers make"""
    for attempt in range(1000):
        try:
            graph = Graph(seed * 1000 + attempt, names)
            graph.seed = seed
            return graph
        except Skip:
            continue
    raise AssertionError("no graph for %d" % seed)


PRELUDE = """function made(n: int, step: int, rounds: int, from: number): f16[] {
    const a: f16[] = [];
    let s = 0;
    for (let i = 0; i < n; i++) {
        a.push(<f16>(s / (rounds * 1.0) + from));
        s = (s + step) % rounds;
    }
    return a;
}

function zeros(n: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(0);
    return a;
}

// (--arrays) other bits: no result left to show, which is a wrong one
function same(got: f16[], y: f16[]) {
    for (let i = 0; i < y.length; i++)
        if (!(got[i] == y[i]) && !(got[i] != got[i] && y[i] != y[i])) {
            y.length = 0;
            return;
        }
}

function show(seed: int, y: f16[]) {
    let s = "#" + seed;
    for (let i = 0; i < y.length; i++) {
        const v: number = y[i];
        s += " " + v;
    }
    print(s);
}
"""


def program_of(graphs, arrays=False):
    text = [PRELUDE]
    for g in graphs:
        text.append("\nfunction g%d() {" % g.seed)
        for k, (source, shape) in enumerate(g.inputs):
            text.append("    const a%d: f16[] = %s;" % (k, source))
        n = len(g.result.exact)
        text.append("    const y = zeros(%d);" % n)
        text.append("    npuRun(y, (%s) => %s,\n        %s);" % (
            ", ".join("i%d" % k for k in range(len(g.inputs))), g.result.text,
            ", ".join("[a%d, %s]" % (k, ", ".join(map(str, shape))) for k, (_, shape) in enumerate(g.inputs))))
        if arrays:
            # the same with NpuArrays, which must give the same bits: half of the inputs, then all, and the result
            for k in range(len(g.inputs)):
                text.append("    const d%d = npuArray(a%d);" % (k, k))
            text.append("    const z = npuArray(%d);" % n)
            for some in (2, 1):
                text.append("    npuRun(z, (%s) => %s,\n        %s);" % (
                    ", ".join("i%d" % k for k in range(len(g.inputs))), g.result.text,
                    ", ".join("[%s%d, %s]" % ("ad"[k % some == 0], k, ", ".join(map(str, shape)))
                              for k, (_, shape) in enumerate(g.inputs))))
                text.append("    same(npuRead(z), y);")
        text.append("    show(%d, y);\n}" % g.seed)
    text.append("\nfunction main() {\n%s}\n" % "".join("    g%d();\n" % g.seed for g in graphs))
    return "\n".join(text)


def number(text):
    text = text.lower()
    return math.nan if "nan" in text else float(text.replace("infinity", "inf"))


NUMBER = re.compile(r"-?(?:infinity|inf|nan(?:\(ind\))?|\d[\d.]*(?:e[-+]?\d+)?)", re.I)


def judged(graph, line):
    """what is wrong with the result, None when it is right"""
    want, rounded = graph.result.exact, graph.result.rounded
    # (the driver may print an error in the middle of the line)
    got = [number(v) for v in NUMBER.findall(line)]
    if len(got) != len(want):
        return "%d elements, not %d" % (len(got), len(want))
    largest = max(abs(v) for v in want)
    bad = [(i, g, w) for i, (g, w, r) in enumerate(zip(got, want, rounded))
           if not abs(g - w) <= 0.004 + 0.01 * largest + 8 * abs(r - w)]
    if not bad:
        return None
    i, g, w = max(bad, key=lambda b: abs(b[1] - b[2]) if b[1] == b[1] else math.inf)
    return "%d of %d elements, element %d is %.4g and not %.4g" % (len(bad), len(want), i, g, w)


class Stop(Exception):
    """the programs can't be made or run"""


def run_program(graphs, options, work):
    """the graphs, one program: [(graph, None | "WRONG ..." | "REFUSED ...")], up to the one it ended at"""
    source = os.path.join(work, "g%d_%d.ts" % (graphs[0].seed, len(graphs)))
    exe = source[:-3] + ".exe"
    with open(source, "w", newline="\n") as f:
        f.write(program_of(graphs, options.arrays))
    compiled = subprocess.run([options.tslang, "--emit=exe", "--opt", source, "-o", exe], capture_output=True,
                              text=True, timeout=300)
    if compiled.returncode:
        raise Stop("tslang refused %s:\n%s" % (source, (compiled.stdout + compiled.stderr)[:2000]))
    if options.dry:
        return [(g, None) for g in graphs]
    try:
        run = subprocess.run([exe], capture_output=True, text=True, env=dict(os.environ, TSLANG_NPU_CACHE="0"),
                             timeout=options.timeout)
    except subprocess.TimeoutExpired:
        if len(graphs) > 1:
            raise Stop("%s did not end in %d s" % (exe, options.timeout))
        return [(graphs[0], "REFUSED: it did not end in %d s" % options.timeout)]
    finally:
        if not options.work:
            try:
                os.remove(exe)
            except OSError:
                pass

    # (the driver prints its errors there too, in the middle of a line: the line goes on after them)
    said = re.findall(r"\[(?:ERROR|WARNING)\][^\n]*", run.stdout)
    lines = dict(re.findall(r"^#(\d+) (.*)$", re.sub(r"\[(?:ERROR|WARNING)\][^\n]*\n", "", run.stdout), re.M))
    results = []
    for g in graphs:
        if str(g.seed) not in lines:
            stopped = [l for l in run.stderr.split("\n") if l.strip()]
            results.append((g, "\n    ".join(["REFUSED: " + (stopped[-1] if stopped else "exit code 0x%x" %
                                                           (run.returncode & 0xffffffff))] +
                                             [m[:220] for m in said[-2:]])))
            break
        what = judged(g, lines[str(g.seed)])
        results.append((g, "WRONG: " + what if what else None))
    return results


def run_graphs(graphs, options, work, report):
    """every graph's result, (graph, what is wrong or None); what is wrong is so when the graph is run alone, too"""
    left = list(graphs)
    while left:
        results = run_program(left[:options.batch], options, work)
        left = left[len(results):]
        for g, what in results:
            if what and options.batch > 1:
                what = run_program([g], options, work)[0][1]
            report(g, what)


def text_of(graph):
    return "%s  %s" % (graph.result.text, [shape for _, shape in graph.inputs])


def main():
    parser = argparse.ArgumentParser(description="random npuRun graphs against the same computed here")
    parser.add_argument("--tslang", required=True)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--ops", default="", help="of: " + ", ".join(NAMES))
    parser.add_argument("--batch", type=int, default=20, help="graphs a program")
    parser.add_argument("--timeout", type=int, default=300, help="seconds a program may take")
    parser.add_argument("--arrays", action="store_true", help="each graph with NpuArrays too, the same bits")
    parser.add_argument("--show", action="store_true", help="print each graph's text")
    parser.add_argument("--dry", action="store_true", help="make and compile the programs, run none")
    parser.add_argument("--work", default="", help="a directory to keep the programs in")
    options = parser.parse_args()
    names = [n for n in options.ops.split(",") if n] or NAMES
    for n in names:
        if n not in NAMES:
            parser.error("no operation '%s'" % n)
    work = options.work or tempfile.mkdtemp(prefix="npu_fuzz_")
    os.makedirs(work, exist_ok=True)

    count = {"right": collections.Counter(), "WRONG": collections.Counter(), "REFUSED": collections.Counter()}

    def report(g, what):
        count[what.split(":")[0] if what else "right"][g.name] += 1
        if what:
            kind, _, why = what.partition(": ")
            print("%s %d (%s): %s\n    %s" % (kind, g.seed, " ".join(g.used), why, text_of(g)), flush=True)
    graphs = [graph_of(seed, names) for seed in range(options.first, options.first + options.count)]
    if options.show:
        for g in graphs:
            print("%d %s: %s" % (g.seed, " ".join(g.used), text_of(g)))
    try:
        run_graphs(graphs, options, work, report)
    except Stop as stop:
        print(stop)
        return 2
    print("%-12s %6s %6s %8s" % ("operation", "right", "wrong", "refused"))
    for n in names:
        if any(c[n] for c in count.values()):
            print("%-12s %6d %6d %8d" % ((n,) + tuple(c[n] for c in count.values())))
    print("%-12s %6d %6d %8d" % (("all",) + tuple(sum(c.values()) for c in count.values())))
    return 1 if count["WRONG"] else 0


if __name__ == "__main__":
    sys.exit(main())

// Long arrays of one dimension under element-wise calls, which the runtime lays out in rows of 512 (docs/npu.md, #1729):
// the same as the same call on 4000 elements at a time, which it does not, and as the CPU. A single operation has the same
// bits; a chain is within 0.01 (x * y + 1 is rounded once by a short graph and twice, as the CPU does, by a long one,
// in rows or not). Lengths that fill their last row and that do not; f16[]s and NpuArrays; arrays longer than the call; several results, numbers, conditions, a result
// written over an input, calls joined in a group, windows and gathers of a kernel, [1, n] and [n, 1]. Needs an NPU
// and its driver, so it is not part of the test suite.
//
//   tslang --emit=exe npu_long_lines.ts -o npu_long_lines.exe     (with -mm=rc and -mm=own too)

let seed: number = 1;
function values(n: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) {
        seed = (seed * 16807) % 2147483647;
        a.push(<f16>(seed / 2147483647 * 4 - 2));
    }
    return a;
}

function filled(n: int, by: number): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(<f16>by);
    return a;
}

let failed = 0;
// the first n elements as wanted (within `by`), the ones after still -7
function same(what: string, got: f16[], wanted: f16[], n: int, by: number = 0.01) {
    let wrong = 0, past = 0;
    for (let i = 0; i < n; i++) if (!(Math.abs(<number>got[i] - <number>wanted[i]) <= by)) wrong++;
    for (let i = n; i < got.length; i++) if (got[i] != -7) past++;
    if (wrong != 0 || past != 0) {
        failed++;
        print("WRONG", what, n, "elements:", wrong, "past the end:", past);
    }
}

const step = 4000;
function part(a: f16[], from: int, count: int): f16[] {
    return a.slice(from, from + count);
}

function put(to: f16[], at: int, a: f16[]) {
    for (let i = 0; i < a.length; i++) to[at + i] = a[i];
}

@kernel
function mix(i: int, x: f16[], y: f16[], out: f16[], by: number) {
    out[i] = x[i] > 0.25 ? x[i] * by + y[i] : Math.abs(y[i]) - x[i];
}

@kernel
function blur(i: int, x: f16[], out: f16[]) {
    out[i] = x[i] + x[i + 1] * 0.5 - x[i + 2];
}

@kernel
function pick(i: int, x: f16[], idx: int[], out: f16[]) {
    out[i] = x[idx[i]] * 2;
}

function line(n: int) {
    const x = values(n + 3), y = values(n + 3);
    const simple = filled(n, 0), big = filled(n, 0), second = filled(n, 0);
    for (let at = 0; at < n; at += step) {
        const count: int = n - at < step ? n - at : step;
        const px = part(x, at, count), py = part(y, at, count), a = filled(count, 0), b = filled(count, 0);
        npuRun(a, (x, y) => x * y + 1, [px, count], [py, count]);
        put(simple, at, a);
        npuRun([a, b], (x, y) => [(x > y ? Math.tanh(x * y) + y : Math.sqrt(Math.abs(x - y))) * npuSigmoid(y), Math.max(x, y) / 3],
            [px, count], [py, count]);
        put(big, at, a);
        put(second, at, b);
    }

    const got = filled(n + 5, -7), other = filled(n + 5, -7);
    npuRun(got, (x, y) => x * y + 1, [x, n], [y, n]);
    same("simple", got, simple, n);
    npuRun([got, other], (x, y) => [(x > y ? Math.tanh(x * y) + y : Math.sqrt(Math.abs(x - y))) * npuSigmoid(y), Math.max(x, y) / 3],
        [x, n], [y, n]);
    same("big", got, big, n);
    same("its second", other, second, n);

    const sums = filled(n, 0);
    for (let i = 0; i < n; i++) sums[i] = <f16>(x[i] + y[i]);
    npuRun(got, (x, y) => x + y, [x, n], [y, n]);
    same("a sum", got, sums, n, 0);

    const xd = npuArray(x), yd = npuArray(y), gd = npuArray(filled(n + 5, -7)), exact = npuArray(part(x, 0, n));
    npuRun(gd, (x, y) => x * y + 1, [xd, n], [yd, n]);
    same("NpuArrays", npuRead(gd), simple, n);
    npuRun(gd, (x, y) => x * y + 1, [exact, n], [yd, n]);
    same("one just as long", npuRead(gd), simple, n);
    npuRun(gd, (x, y) => x + y, [exact, n], [yd, n]);
    same("a sum of NpuArrays", npuRead(gd), sums, n, 0);
    npuRun(gd, (x, y) => x * y + 1, [x, n], [yd, n]);
    same("one of each", npuRead(gd), simple, n);
    npuRun(got, (x, y) => x * y + 1, [x, 1, n], [y, 1, n]);
    same("[1, n]", got, simple, n);
    npuRun(got, (x, y) => x * y + 1, [x, n, 1], [y, n, 1]);
    same("[n, 1]", got, simple, n);

    // a number as an array of one; over an input; a group of two
    const three: f16[] = [3], over = x.slice(), wanted = filled(n, 0);
    npuRun(got, (x, t) => x * t, [x, n], [three, 1]);
    for (let i = 0; i < n; i++) wanted[i] = <f16>(x[i] * 3);
    same("an array of one", got, wanted, n);
    npuRun(over, (o, y) => o * y + 1, [over, n], [y, n]);
    same("over an input", over.slice(0, n), simple, n);
    npuRun(gd, (x, y) => x * y + 1, [xd, n], [yd, n]);
    npuRun(got, (g, x) => g - x, [gd, n], [xd, n]);
    for (let i = 0; i < n; i++) wanted[i] = <f16>(simple[i] - x[i]);
    same("a group", got, wanted, n);

    // kernels, against the CPU's
    npuLaunch(mix, n, x, y, got, 0.5);
    for (let i = 0; i < n; i++) wanted[i] = x[i] > 0.25 ? <f16>(<f16>(x[i] * 0.5) + y[i]) : <f16>(Math.abs(y[i]) - x[i]);
    same("a kernel", got, wanted, n);
    npuLaunch(mix, n, xd, yd, gd, 0.5);
    same("a kernel of NpuArrays", npuRead(gd), wanted, n);
    npuLaunch(blur, n, x, got);
    for (let i = 0; i < n; i++) wanted[i] = <f16>(<f16>(x[i] + <f16>(x[i + 1] * 0.5)) - x[i + 2]);
    same("windows", got, wanted, n);
    const idx: int[] = [];
    for (let i = 0; i < n; i++) idx.push((i * 7) % n);
    npuLaunch(pick, n, xd, idx, gd);
    for (let i = 0; i < n; i++) wanted[i] = <f16>(x[idx[i]] * 2);
    same("a gather", npuRead(gd), wanted, n, 0);
}

// not lines alone: left as they are
function others() {
    const n = 5000, x = values(n), y = values(2 * n), got = filled(n, 0), two = filled(2 * n, 0);
    npuRun(two, (x, y) => x + y, [x, n], [y, 2, n]);
    let wrong = 0;
    for (let i = 0; i < 2 * n; i++) if (two[i] != <f16>(x[i % n] + y[i])) wrong++;
    npuRun(got, (x) => x - npuReduceMax(x, 0, true), [x, n]);
    let most: f16 = x[0];
    for (let i = 0; i < n; i++) if (x[i] > most) most = x[i];
    for (let i = 0; i < n; i++) if (got[i] != <f16>(x[i] - most)) wrong++;
    if (wrong != 0) {
        failed++;
        print("WRONG others", wrong);
    }
}

function main() {
    for (const n of [4095, 4096, 4097, 5000, 5120, 5121, 65537, 100003, 1000000]) line(n);
    others();
    print(failed == 0 ? "long lines: all the same" : "FAILED");
    assert(failed == 0);
}

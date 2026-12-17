// A group of NPU calls run again and again (docs/npu.md): the runtime keeps what it worked out for a group, and takes
// it again for the same calls of the same sizes whose arrays are one another's in the same way. Here the same three
// calls get arrays picked anew each time, so that a call reads an earlier one's result or not, two arrays are the same
// one, a result is written over an input, or two lie partly over each other (subarrays); and the same picks come back
// with other arrays. Against the same calls on the CPU, exactly. Needs an NPU and its driver, so it is not part of the
// test suite.
//
//   tslang --emit=exe npu_group_repeat.ts -o npu_group_repeat.exe     (with -mm=rc and -mm=own too)

const n = 24;
let seed: number = 12345;
function random(below: int): int {
    seed = (seed * 16807) % 2147483647;
    return <int>(Math.floor(seed / 64) % below);
}

function values(count: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < count; i++) a.push(<f16>(random(9) - 4));
    return a;
}

let wrong = 0;
function check(what: string, round: int, got: f16[], wanted: f16[]) {
    for (let i = 0; i < wanted.length; i++)
        if (!(got[i] == wanted[i])) {
            wrong++;
            print("WRONG", what, "round", round, "element", i, got[i], "and not", wanted[i]);
            return;
        }
}

function three(a: f16[], b: f16[], r: f16[], c: f16[], d: f16[], s: f16[], e: f16[], f: f16[], t: f16[]) {
    npuRun(r, (x, y) => x + y, [a, n], [b, n]);
    npuRun(s, (x, y) => x - y * 2, [c, n], [d, n]);
    npuRun(t, (x, y) => Math.max(x, y) + 1, [e, n], [f, n]);
}

function threeKept(a: NpuArray, b: NpuArray, r: NpuArray, c: NpuArray, d: NpuArray, s: NpuArray, e: NpuArray,
    f: NpuArray, t: NpuArray) {
    npuRun(r, (x, y) => x + y, [a, n], [b, n]);
    npuRun(s, (x, y) => x - y * 2, [c, n], [d, n]);
    npuRun(t, (x, y) => Math.max(x, y) + 1, [e, n], [f, n]);
}

function threeTyped(a: Float16Array, b: Float16Array, r: Float16Array, c: Float16Array, d: Float16Array,
    s: Float16Array, e: Float16Array, f: Float16Array, t: Float16Array) {
    npuRun(r, (x, y) => x + y, [a, n], [b, n]);
    npuRun(s, (x, y) => x - y * 2, [c, n], [d, n]);
    npuRun(t, (x, y) => Math.max(x, y) + 1, [e, n], [f, n]);
}

// one call on the CPU: the arrays are parts of `all`, n elements from `x`, `y` and `to`
function onCpu(kind: int, all: f16[], x: int, y: int, to: int) {
    const made: f16[] = [];
    for (let i = 0; i < n; i++) {
        const p: number = all[x + i], q: number = all[y + i];
        made.push(<f16>(kind == 0 ? p + q : kind == 1 ? p - q * 2 : Math.max(p, q) + 1));
    }
    for (let i = 0; i < n; i++) all[to + i] = made[i];
}

function main() {
    const arrays = 7, patterns = 10;
    // which array each place of the three calls is given
    const picks: int[][] = [];
    for (let p = 0; p < patterns; p++) {
        const pick: int[] = [];
        for (let k = 0; k < 9; k++) pick.push(random(5));
        picks.push(pick);
    }

    for (let round = 0; round < 60; round++) {
        const pick = picks[random(patterns)];
        // the same pattern by other arrays
        const turn = random(arrays);
        const at: int[] = [];
        for (let k = 0; k < 9; k++) at.push((pick[k] + turn) % arrays);

        const all = values(arrays * n);
        const host: f16[][] = [];
        const kept: NpuArray[] = [];
        for (let a = 0; a < arrays; a++) {
            host.push(all.slice(a * n, a * n + n));
            kept.push(npuArray(host[a]));
        }
        three(host[at[0]], host[at[1]], host[at[2]], host[at[3]], host[at[4]], host[at[5]], host[at[6]], host[at[7]], host[at[8]]);
        threeKept(kept[at[0]], kept[at[1]], kept[at[2]], kept[at[3]], kept[at[4]], kept[at[5]], kept[at[6]], kept[at[7]], kept[at[8]]);
        for (let k = 0; k < 3; k++) onCpu(k, all, at[k * 3] * n, at[k * 3 + 1] * n, at[k * 3 + 2] * n);
        for (let a = 0; a < arrays; a++) {
            const wanted = all.slice(a * n, a * n + n);
            check("f16[] " + a, round, host[a], wanted);
            check("NpuArray " + a, round, npuRead(kept[a]), wanted);
        }

        // parts of one array: the same one, apart, or (every third round) half over the next
        const step = round % 3 == 0 ? n / 2 : n;
        const whole = values(arrays * n), typed = new Float16Array(arrays * n);
        for (let i = 0; i < arrays * n; i++) typed[i] = whole[i];
        const part: Float16Array[] = [];
        for (let a = 0; a < arrays; a++) part.push(typed.subarray(a * step, a * step + n));
        threeTyped(part[at[0]], part[at[1]], part[at[2]], part[at[3]], part[at[4]], part[at[5]], part[at[6]], part[at[7]], part[at[8]]);
        for (let k = 0; k < 3; k++) onCpu(k, whole, at[k * 3] * step, at[k * 3 + 1] * step, at[k * 3 + 2] * step);
        for (let i = 0; i < arrays * n; i++)
            if (!(typed[i] == whole[i])) {
                wrong++;
                print("WRONG parts, round", round, "element", i, typed[i], "and not", whole[i]);
                break;
            }
    }

    print(wrong == 0 ? "npu groups repeated: ok" : "FAILED");
    assert(wrong == 0);
}

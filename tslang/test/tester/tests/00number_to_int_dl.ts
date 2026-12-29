// Numbers of a Float64Array made integers of an Int32Array and a Uint8Array (#2530): `o[i] = a[i] | 0`, `o[i] = a[i] * 16`,
// `Math.floor(a[i])`, a clamp to a byte, `s ^= Math.floor(a[i])` of a number[]; and `(a[i] / 10) | 0` of an Int32Array's (#2531). The loops are vectorized with
// the conversion of a whole vector (NumberToIntPass). quick-shapes-ir.cmake reads the IR and runs the program; main
// holds every form against what Node gives, each number that does not fit at a place of its own in a vector. A number of
// 2^63 or more wraps round too (#2532).

export function wholeOf(a: Float64Array, o: Int32Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = a[i] | 0;
}

export function scaled(a: Float64Array, o: Int32Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = a[i] * 16;
}

export function floors(a: Float64Array, o: Int32Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = Math.floor(a[i]);
}

export function ceils(a: Float64Array, o: Int32Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = Math.ceil(a[i]);
}

export function bytes(a: Float64Array, o: Uint8Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = Math.min(255, Math.max(0, a[i] * 100));
}

export function lowBytes(a: Float64Array, o: Uint8Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = a[i];
}

export function xorFloors(a: number[], n: int): int {
    let s = 0;
    for (let i = 0; i < n; i++) s ^= Math.floor(a[i]);
    return s;
}

export function xorCeils(a: number[], n: int): int {
    let s = 0;
    for (let i = 0; i < n; i++) s ^= Math.ceil(a[i]);
    return s;
}

export function xorTruncs(a: number[], n: int): int {
    let s = 0;
    for (let i = 0; i < n; i++) s ^= Math.trunc(a[i]);
    return s;
}

export function tenths(a: Int32Array, o: Int32Array, n: int): void {
    for (let i = 0; i < n; i++) o[i] = (a[i] / 10) | 0;
}

function make(n: int, at: int, special: number): Float64Array {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = i == at ? special : ((i * 7) % 23) * 0.75 - 8;
    return a;
}

function sig(a: Int32Array): number {
    let s: number = a.length * 1000000;
    for (let i = 0; i < a.length; i++) {
        const v: number = a[i];
        s += v * (i + 1);
    }

    return s;
}

function sigOfBytes(a: Uint8Array): number {
    let s: number = a.length * 1000000;
    for (let i = 0; i < a.length; i++) s += a[i] * (i + 1);
    return s;
}

function numbers(n: int, at: int, special: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i == at ? special : ((i * 7) % 23) * 0.75 - 8);
    return a;
}

function ints(n: int, special: int): Int32Array {
    const a = new Int32Array(n);
    for (let i = 0; i < n; i++) a[i] = i == 3 ? special : i * 1234567 - 40000000;
    return a;
}

function whole(a: Float64Array, n: int): number { const o = new Int32Array(n); wholeOf(a, o, n); return sig(o); }
function times16(a: Float64Array, n: int): number { const o = new Int32Array(n); scaled(a, o, n); return sig(o); }
function floored(a: Float64Array, n: int): number { const o = new Int32Array(n); floors(a, o, n); return sig(o); }
function ceiled(a: Float64Array, n: int): number { const o = new Int32Array(n); ceils(a, o, n); return sig(o); }
function clamped(a: Float64Array, n: int): number { const o = new Uint8Array(n); bytes(a, o, n); return sigOfBytes(o); }
function low(a: Float64Array, n: int): number { const o = new Uint8Array(n); lowBytes(a, o, n); return sigOfBytes(o); }
function byTen(n: int, special: int): number { const o = new Int32Array(n); tenths(ints(n, special), o, n); return sig(o); }

// One call for each list of numbers, of a function with loops of its own: with every call written in main, each was made for its
// constants there, and main took half a minute to compile
function typed(n: int, at: int, special: number, expected: number[]) {
    const a = make(n, at, special);
    assert(whole(a, n) == expected[0], "whole");
    assert(times16(a, n) == expected[1], "times16");
    assert(floored(a, n) == expected[2], "floored");
    assert(ceiled(a, n) == expected[3], "ceiled");
    assert(clamped(a, n) == expected[4], "clamped");
    assert(low(a, n) == expected[5], "low");
}

function plain(n: int, at: int, special: number, expected: number[]) {
    const a = numbers(n, at, special);
    assert(xorFloors(a, n) == expected[0], "xorFloors");
    assert(xorCeils(a, n) == expected[1], "xorCeils");
    assert(xorTruncs(a, n) == expected[2], "xorTruncs");
}

function ten(n: int, special: int, expected: number) {
    assert(byTen(n, special) == expected, "byTen");
}

function main() {
    const zero: number = 0;
    typed(0, -1, 0, [0, 0, 0, 0, 0, 0]);
    typed(1, -1, 0, [999992, 999872, 999992, 999992, 1000000, 1000248]);
    typed(7, -1, 0, [7000050, 7000856, 7000043, 7000064, 7004155, 7002098]);
    typed(8, -1, 0, [8000010, 8000120, 7999995, 8000024, 8004155, 8004106]);
    typed(67, -1, 0, [67000569, 67010744, 66999806, 67001508, 67257610, 67248121]);
    typed(67, 0, 3.7e19, [896686337, 457081144, 896685574, 896687276, 67257865, 67247873]);
    typed(67, 65, -2.5e22, [73702201263, 44358855176, 73702200500, 73702202136, 67240780, 67247791]);
    typed(67, 10, 0.5, [67000646, 67012108, 66999894, 67001596, 67258160, 67245382]);
    typed(67, 64, -0.5, [67000569, 67009964, 66999741, 67001443, 67255985, 67248121]);
    typed(67, 20, 2147483647, [45164157282, 67012592, 45164156540, 45164158221, 67262965, 67248226]);
    typed(67, 66, 2147483647.9, [143948405320, 67017578, 143948404624, -143814402506, 67274695, 67248456]);
    typed(67, 30, 2147483648, [-66504992364, 67013596, -66504993096, -66504991425, 67265515, 67240340]);
    typed(67, 65, -2147483648, [-141666920529, 67004936, -141666921292, -141666919656, 67240780, 67247791]);
    typed(67, 40, -2147483648.9, [-87979828794, 67013450, 88113829538, -87979827855, 67257610, 67237830]);
    typed(67, 64, -2147483649, [139653437624, 67009444, 139653436861, 139653438498, 67255985, 67264696]);
    typed(67, 50, 3000000000, [-65976331323, 38590361156, -65976332035, -65976330384, 67270615, 67235269]);
    typed(67, 66, -3000000000, [86829809803, -50542085136, 86829809107, 86829810742, 67257610, 67231371]);
    typed(67, 60, 4294967301.7, [67001057, 67019711, 67000355, 67002057, 67273165, 67232993]);
    typed(67, 65, -4294967301.2, [66999909, 66999458, 66999080, 67000782, 67240780, 67264357]);
    typed(67, 6, 9007199254740994, [67000541, 67010268, 66999778, 67001473, 67257610, 67248093]);
    typed(67, 64, 1e20, [108096542969, 53502443444, 108096542206, 108096543843, 67272560, 67248121]);
    typed(67, 16, -1e20, [-28186879870, -13908412088, -28186880633, -28186878931, 67253275, 67248002]);
    typed(67, 66, 9223372036854775808, [67000971, 67017712, 67000275, 67001910, 67274695, 67231371]);
    typed(67, 26, -9223372036854775808, [67000380, 67007396, 66999617, 67001292, 67250725, 67247932]);
    typed(67, 65, 1.5e300, [67000239, 67004936, 66999476, 67001112, 67257610, 67247791]);
    typed(67, 36, (0 / zero), [67000273, 67005712, 66999510, 67001175, 67248175, 67247825]);
    typed(67, 64, (1 / zero), [67000569, 67010484, 66999806, 67001443, 67272560, 67248121]);
    typed(67, 46, (-1 / zero), [67000945, 67016760, 67000182, 67001884, 67257610, 67236465]);
    typed(67, 66, -0.25, [67000971, 67017444, 67000208, 67001910, 67257610, 67231371]);
    typed(67, 56, 1e-300, [67000968, 67017356, 67000262, 67001964, 67257610, 67233928]);
    plain(0, -1, 0, [0, 0, 0]);
    plain(1, -1, 0, [-8, -8, -8]);
    plain(7, -1, 0, [-4, -9, -8]);
    plain(8, -1, 0, [6, 12, 3]);
    plain(67, -1, 0, [13, -3, -12]);
    plain(67, 0, 3.7e19, [-829685771, 829685765, 829685772]);
    plain(67, 65, -2.5e22, [1115684872, -1115684869, -1115684879]);
    plain(67, 10, 0.5, [-11, 5, 13]);
    plain(67, 64, -0.5, [-14, -4, -12]);
    plain(67, 20, 2147483647, [-2147483637, 2147483640, 2147483633]);
    plain(67, 66, 2147483647.9, [-2147483637, -2147483641, 2147483633]);
    plain(67, 30, 2147483648, [2147483639, -2147483642, -2147483633]);
    plain(67, 65, -2147483648, [-2147483640, 2147483643, 2147483633]);
    plain(67, 40, -2147483648.9, [-2147483639, -2147483642, -2147483633]);
    plain(67, 64, -2147483649, [2147483634, -2147483645, -2147483637]);
    plain(67, 50, 3000000000, [1294967286, -1294967295, -1294967288]);
    plain(67, 66, -3000000000, [-1294967308, 1294967303, 1294967310]);
    plain(67, 60, 4294967301.7, [-12, 6, 12]);
    plain(67, 65, -4294967301.2, [-14, 0, 10]);
    plain(67, 6, 9007199254740994, [9, -8, -16]);
    plain(67, 64, 1e20, [1661992973, -1661992964, -1661992972]);
    plain(67, 16, -1e20, [-1661992950, 1661992954, 1661992947]);
    plain(67, 66, 9223372036854775808, [-12, 7, 14]);
    plain(67, 26, -9223372036854775808, [10, -11, -13]);
    plain(67, 65, 1.5e300, [8, -5, -15]);
    plain(67, 36, (0 / zero), [5, -12, -4]);
    plain(67, 64, (1 / zero), [13, -4, -12]);
    plain(67, 46, (-1 / zero), [-11, 5, 12]);
    plain(67, 66, -0.25, [11, 7, 14]);
    plain(67, 56, 1e-300, [-11, 5, 13]);
    ten(0, 0, 0);
    ten(0, 9, 0);
    ten(0, -9, 0);
    ten(0, 2147483647, 0);
    ten(0, -2147483648, 0);
    ten(4, 0, -19012344);
    ten(4, 9, -19012344);
    ten(4, -9, -19012344);
    ten(4, 2147483647, 839981112);
    ten(4, -2147483648, -878005800);
    ten(5, 0, -35543209);
    ten(5, 9, -35543209);
    ten(5, -9, -35543209);
    ten(5, 2147483647, 823450247);
    ten(5, -2147483648, -894536665);
    ten(64, 0, 2543695413);
    ten(64, 9, 2543695413);
    ten(64, -9, 2543695413);
    ten(64, 2147483647, 3402688869);
    ten(64, -2147483648, 1684701957);
    ten(67, 0, 3343829957);
    ten(67, 9, 3343829957);
    ten(67, -9, 3343829957);
    ten(67, 2147483647, 4202823413);
    ten(67, -2147483648, 2484836501);

    print("done.");
}

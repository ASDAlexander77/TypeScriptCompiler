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

function main() {
    const zero: number = 0;
    assert(whole(make(0, -1, 0), 0) == 0, "whole(make(0, -1, 0), 0)");
    assert(times16(make(0, -1, 0), 0) == 0, "times16(make(0, -1, 0), 0)");
    assert(floored(make(0, -1, 0), 0) == 0, "floored(make(0, -1, 0), 0)");
    assert(ceiled(make(0, -1, 0), 0) == 0, "ceiled(make(0, -1, 0), 0)");
    assert(clamped(make(0, -1, 0), 0) == 0, "clamped(make(0, -1, 0), 0)");
    assert(low(make(0, -1, 0), 0) == 0, "low(make(0, -1, 0), 0)");
    assert(whole(make(1, -1, 0), 1) == 999992, "whole(make(1, -1, 0), 1)");
    assert(times16(make(1, -1, 0), 1) == 999872, "times16(make(1, -1, 0), 1)");
    assert(floored(make(1, -1, 0), 1) == 999992, "floored(make(1, -1, 0), 1)");
    assert(ceiled(make(1, -1, 0), 1) == 999992, "ceiled(make(1, -1, 0), 1)");
    assert(clamped(make(1, -1, 0), 1) == 1000000, "clamped(make(1, -1, 0), 1)");
    assert(low(make(1, -1, 0), 1) == 1000248, "low(make(1, -1, 0), 1)");
    assert(whole(make(7, -1, 0), 7) == 7000050, "whole(make(7, -1, 0), 7)");
    assert(times16(make(7, -1, 0), 7) == 7000856, "times16(make(7, -1, 0), 7)");
    assert(floored(make(7, -1, 0), 7) == 7000043, "floored(make(7, -1, 0), 7)");
    assert(ceiled(make(7, -1, 0), 7) == 7000064, "ceiled(make(7, -1, 0), 7)");
    assert(clamped(make(7, -1, 0), 7) == 7004155, "clamped(make(7, -1, 0), 7)");
    assert(low(make(7, -1, 0), 7) == 7002098, "low(make(7, -1, 0), 7)");
    assert(whole(make(8, -1, 0), 8) == 8000010, "whole(make(8, -1, 0), 8)");
    assert(times16(make(8, -1, 0), 8) == 8000120, "times16(make(8, -1, 0), 8)");
    assert(floored(make(8, -1, 0), 8) == 7999995, "floored(make(8, -1, 0), 8)");
    assert(ceiled(make(8, -1, 0), 8) == 8000024, "ceiled(make(8, -1, 0), 8)");
    assert(clamped(make(8, -1, 0), 8) == 8004155, "clamped(make(8, -1, 0), 8)");
    assert(low(make(8, -1, 0), 8) == 8004106, "low(make(8, -1, 0), 8)");
    assert(whole(make(67, -1, 0), 67) == 67000569, "whole(make(67, -1, 0), 67)");
    assert(times16(make(67, -1, 0), 67) == 67010744, "times16(make(67, -1, 0), 67)");
    assert(floored(make(67, -1, 0), 67) == 66999806, "floored(make(67, -1, 0), 67)");
    assert(ceiled(make(67, -1, 0), 67) == 67001508, "ceiled(make(67, -1, 0), 67)");
    assert(clamped(make(67, -1, 0), 67) == 67257610, "clamped(make(67, -1, 0), 67)");
    assert(low(make(67, -1, 0), 67) == 67248121, "low(make(67, -1, 0), 67)");
    assert(whole(make(67, 0, 3.7e19), 67) == 896686337, "whole(make(67, 0, 3.7e19), 67)");
    assert(times16(make(67, 0, 3.7e19), 67) == 457081144, "times16(make(67, 0, 3.7e19), 67)");
    assert(floored(make(67, 0, 3.7e19), 67) == 896685574, "floored(make(67, 0, 3.7e19), 67)");
    assert(ceiled(make(67, 0, 3.7e19), 67) == 896687276, "ceiled(make(67, 0, 3.7e19), 67)");
    assert(clamped(make(67, 0, 3.7e19), 67) == 67257865, "clamped(make(67, 0, 3.7e19), 67)");
    assert(low(make(67, 0, 3.7e19), 67) == 67247873, "low(make(67, 0, 3.7e19), 67)");
    assert(whole(make(67, 65, -2.5e22), 67) == 73702201263, "whole(make(67, 65, -2.5e22), 67)");
    assert(times16(make(67, 65, -2.5e22), 67) == 44358855176, "times16(make(67, 65, -2.5e22), 67)");
    assert(floored(make(67, 65, -2.5e22), 67) == 73702200500, "floored(make(67, 65, -2.5e22), 67)");
    assert(ceiled(make(67, 65, -2.5e22), 67) == 73702202136, "ceiled(make(67, 65, -2.5e22), 67)");
    assert(clamped(make(67, 65, -2.5e22), 67) == 67240780, "clamped(make(67, 65, -2.5e22), 67)");
    assert(low(make(67, 65, -2.5e22), 67) == 67247791, "low(make(67, 65, -2.5e22), 67)");
    assert(whole(make(67, 10, 0.5), 67) == 67000646, "whole(make(67, 10, 0.5), 67)");
    assert(times16(make(67, 10, 0.5), 67) == 67012108, "times16(make(67, 10, 0.5), 67)");
    assert(floored(make(67, 10, 0.5), 67) == 66999894, "floored(make(67, 10, 0.5), 67)");
    assert(ceiled(make(67, 10, 0.5), 67) == 67001596, "ceiled(make(67, 10, 0.5), 67)");
    assert(clamped(make(67, 10, 0.5), 67) == 67258160, "clamped(make(67, 10, 0.5), 67)");
    assert(low(make(67, 10, 0.5), 67) == 67245382, "low(make(67, 10, 0.5), 67)");
    assert(whole(make(67, 64, -0.5), 67) == 67000569, "whole(make(67, 64, -0.5), 67)");
    assert(times16(make(67, 64, -0.5), 67) == 67009964, "times16(make(67, 64, -0.5), 67)");
    assert(floored(make(67, 64, -0.5), 67) == 66999741, "floored(make(67, 64, -0.5), 67)");
    assert(ceiled(make(67, 64, -0.5), 67) == 67001443, "ceiled(make(67, 64, -0.5), 67)");
    assert(clamped(make(67, 64, -0.5), 67) == 67255985, "clamped(make(67, 64, -0.5), 67)");
    assert(low(make(67, 64, -0.5), 67) == 67248121, "low(make(67, 64, -0.5), 67)");
    assert(whole(make(67, 20, 2147483647), 67) == 45164157282, "whole(make(67, 20, 2147483647), 67)");
    assert(times16(make(67, 20, 2147483647), 67) == 67012592, "times16(make(67, 20, 2147483647), 67)");
    assert(floored(make(67, 20, 2147483647), 67) == 45164156540, "floored(make(67, 20, 2147483647), 67)");
    assert(ceiled(make(67, 20, 2147483647), 67) == 45164158221, "ceiled(make(67, 20, 2147483647), 67)");
    assert(clamped(make(67, 20, 2147483647), 67) == 67262965, "clamped(make(67, 20, 2147483647), 67)");
    assert(low(make(67, 20, 2147483647), 67) == 67248226, "low(make(67, 20, 2147483647), 67)");
    assert(whole(make(67, 66, 2147483647.9), 67) == 143948405320, "whole(make(67, 66, 2147483647.9), 67)");
    assert(times16(make(67, 66, 2147483647.9), 67) == 67017578, "times16(make(67, 66, 2147483647.9), 67)");
    assert(floored(make(67, 66, 2147483647.9), 67) == 143948404624, "floored(make(67, 66, 2147483647.9), 67)");
    assert(ceiled(make(67, 66, 2147483647.9), 67) == -143814402506, "ceiled(make(67, 66, 2147483647.9), 67)");
    assert(clamped(make(67, 66, 2147483647.9), 67) == 67274695, "clamped(make(67, 66, 2147483647.9), 67)");
    assert(low(make(67, 66, 2147483647.9), 67) == 67248456, "low(make(67, 66, 2147483647.9), 67)");
    assert(whole(make(67, 30, 2147483648), 67) == -66504992364, "whole(make(67, 30, 2147483648), 67)");
    assert(times16(make(67, 30, 2147483648), 67) == 67013596, "times16(make(67, 30, 2147483648), 67)");
    assert(floored(make(67, 30, 2147483648), 67) == -66504993096, "floored(make(67, 30, 2147483648), 67)");
    assert(ceiled(make(67, 30, 2147483648), 67) == -66504991425, "ceiled(make(67, 30, 2147483648), 67)");
    assert(clamped(make(67, 30, 2147483648), 67) == 67265515, "clamped(make(67, 30, 2147483648), 67)");
    assert(low(make(67, 30, 2147483648), 67) == 67240340, "low(make(67, 30, 2147483648), 67)");
    assert(whole(make(67, 65, -2147483648), 67) == -141666920529, "whole(make(67, 65, -2147483648), 67)");
    assert(times16(make(67, 65, -2147483648), 67) == 67004936, "times16(make(67, 65, -2147483648), 67)");
    assert(floored(make(67, 65, -2147483648), 67) == -141666921292, "floored(make(67, 65, -2147483648), 67)");
    assert(ceiled(make(67, 65, -2147483648), 67) == -141666919656, "ceiled(make(67, 65, -2147483648), 67)");
    assert(clamped(make(67, 65, -2147483648), 67) == 67240780, "clamped(make(67, 65, -2147483648), 67)");
    assert(low(make(67, 65, -2147483648), 67) == 67247791, "low(make(67, 65, -2147483648), 67)");
    assert(whole(make(67, 40, -2147483648.9), 67) == -87979828794, "whole(make(67, 40, -2147483648.9), 67)");
    assert(times16(make(67, 40, -2147483648.9), 67) == 67013450, "times16(make(67, 40, -2147483648.9), 67)");
    assert(floored(make(67, 40, -2147483648.9), 67) == 88113829538, "floored(make(67, 40, -2147483648.9), 67)");
    assert(ceiled(make(67, 40, -2147483648.9), 67) == -87979827855, "ceiled(make(67, 40, -2147483648.9), 67)");
    assert(clamped(make(67, 40, -2147483648.9), 67) == 67257610, "clamped(make(67, 40, -2147483648.9), 67)");
    assert(low(make(67, 40, -2147483648.9), 67) == 67237830, "low(make(67, 40, -2147483648.9), 67)");
    assert(whole(make(67, 64, -2147483649), 67) == 139653437624, "whole(make(67, 64, -2147483649), 67)");
    assert(times16(make(67, 64, -2147483649), 67) == 67009444, "times16(make(67, 64, -2147483649), 67)");
    assert(floored(make(67, 64, -2147483649), 67) == 139653436861, "floored(make(67, 64, -2147483649), 67)");
    assert(ceiled(make(67, 64, -2147483649), 67) == 139653438498, "ceiled(make(67, 64, -2147483649), 67)");
    assert(clamped(make(67, 64, -2147483649), 67) == 67255985, "clamped(make(67, 64, -2147483649), 67)");
    assert(low(make(67, 64, -2147483649), 67) == 67264696, "low(make(67, 64, -2147483649), 67)");
    assert(whole(make(67, 50, 3000000000), 67) == -65976331323, "whole(make(67, 50, 3000000000), 67)");
    assert(times16(make(67, 50, 3000000000), 67) == 38590361156, "times16(make(67, 50, 3000000000), 67)");
    assert(floored(make(67, 50, 3000000000), 67) == -65976332035, "floored(make(67, 50, 3000000000), 67)");
    assert(ceiled(make(67, 50, 3000000000), 67) == -65976330384, "ceiled(make(67, 50, 3000000000), 67)");
    assert(clamped(make(67, 50, 3000000000), 67) == 67270615, "clamped(make(67, 50, 3000000000), 67)");
    assert(low(make(67, 50, 3000000000), 67) == 67235269, "low(make(67, 50, 3000000000), 67)");
    assert(whole(make(67, 66, -3000000000), 67) == 86829809803, "whole(make(67, 66, -3000000000), 67)");
    assert(times16(make(67, 66, -3000000000), 67) == -50542085136, "times16(make(67, 66, -3000000000), 67)");
    assert(floored(make(67, 66, -3000000000), 67) == 86829809107, "floored(make(67, 66, -3000000000), 67)");
    assert(ceiled(make(67, 66, -3000000000), 67) == 86829810742, "ceiled(make(67, 66, -3000000000), 67)");
    assert(clamped(make(67, 66, -3000000000), 67) == 67257610, "clamped(make(67, 66, -3000000000), 67)");
    assert(low(make(67, 66, -3000000000), 67) == 67231371, "low(make(67, 66, -3000000000), 67)");
    assert(whole(make(67, 60, 4294967301.7), 67) == 67001057, "whole(make(67, 60, 4294967301.7), 67)");
    assert(times16(make(67, 60, 4294967301.7), 67) == 67019711, "times16(make(67, 60, 4294967301.7), 67)");
    assert(floored(make(67, 60, 4294967301.7), 67) == 67000355, "floored(make(67, 60, 4294967301.7), 67)");
    assert(ceiled(make(67, 60, 4294967301.7), 67) == 67002057, "ceiled(make(67, 60, 4294967301.7), 67)");
    assert(clamped(make(67, 60, 4294967301.7), 67) == 67273165, "clamped(make(67, 60, 4294967301.7), 67)");
    assert(low(make(67, 60, 4294967301.7), 67) == 67232993, "low(make(67, 60, 4294967301.7), 67)");
    assert(whole(make(67, 65, -4294967301.2), 67) == 66999909, "whole(make(67, 65, -4294967301.2), 67)");
    assert(times16(make(67, 65, -4294967301.2), 67) == 66999458, "times16(make(67, 65, -4294967301.2), 67)");
    assert(floored(make(67, 65, -4294967301.2), 67) == 66999080, "floored(make(67, 65, -4294967301.2), 67)");
    assert(ceiled(make(67, 65, -4294967301.2), 67) == 67000782, "ceiled(make(67, 65, -4294967301.2), 67)");
    assert(clamped(make(67, 65, -4294967301.2), 67) == 67240780, "clamped(make(67, 65, -4294967301.2), 67)");
    assert(low(make(67, 65, -4294967301.2), 67) == 67264357, "low(make(67, 65, -4294967301.2), 67)");
    assert(whole(make(67, 6, 9007199254740994), 67) == 67000541, "whole(make(67, 6, 9007199254740994), 67)");
    assert(times16(make(67, 6, 9007199254740994), 67) == 67010268, "times16(make(67, 6, 9007199254740994), 67)");
    assert(floored(make(67, 6, 9007199254740994), 67) == 66999778, "floored(make(67, 6, 9007199254740994), 67)");
    assert(ceiled(make(67, 6, 9007199254740994), 67) == 67001473, "ceiled(make(67, 6, 9007199254740994), 67)");
    assert(clamped(make(67, 6, 9007199254740994), 67) == 67257610, "clamped(make(67, 6, 9007199254740994), 67)");
    assert(low(make(67, 6, 9007199254740994), 67) == 67248093, "low(make(67, 6, 9007199254740994), 67)");
    assert(whole(make(67, 64, 1e20), 67) == 108096542969, "whole(make(67, 64, 1e20), 67)");
    assert(times16(make(67, 64, 1e20), 67) == 53502443444, "times16(make(67, 64, 1e20), 67)");
    assert(floored(make(67, 64, 1e20), 67) == 108096542206, "floored(make(67, 64, 1e20), 67)");
    assert(ceiled(make(67, 64, 1e20), 67) == 108096543843, "ceiled(make(67, 64, 1e20), 67)");
    assert(clamped(make(67, 64, 1e20), 67) == 67272560, "clamped(make(67, 64, 1e20), 67)");
    assert(low(make(67, 64, 1e20), 67) == 67248121, "low(make(67, 64, 1e20), 67)");
    assert(whole(make(67, 16, -1e20), 67) == -28186879870, "whole(make(67, 16, -1e20), 67)");
    assert(times16(make(67, 16, -1e20), 67) == -13908412088, "times16(make(67, 16, -1e20), 67)");
    assert(floored(make(67, 16, -1e20), 67) == -28186880633, "floored(make(67, 16, -1e20), 67)");
    assert(ceiled(make(67, 16, -1e20), 67) == -28186878931, "ceiled(make(67, 16, -1e20), 67)");
    assert(clamped(make(67, 16, -1e20), 67) == 67253275, "clamped(make(67, 16, -1e20), 67)");
    assert(low(make(67, 16, -1e20), 67) == 67248002, "low(make(67, 16, -1e20), 67)");
    assert(whole(make(67, 66, 9223372036854775808), 67) == 67000971, "whole(make(67, 66, 9223372036854775808), 67)");
    assert(times16(make(67, 66, 9223372036854775808), 67) == 67017712, "times16(make(67, 66, 9223372036854775808), 67)");
    assert(floored(make(67, 66, 9223372036854775808), 67) == 67000275, "floored(make(67, 66, 9223372036854775808), 67)");
    assert(ceiled(make(67, 66, 9223372036854775808), 67) == 67001910, "ceiled(make(67, 66, 9223372036854775808), 67)");
    assert(clamped(make(67, 66, 9223372036854775808), 67) == 67274695, "clamped(make(67, 66, 9223372036854775808), 67)");
    assert(low(make(67, 66, 9223372036854775808), 67) == 67231371, "low(make(67, 66, 9223372036854775808), 67)");
    assert(whole(make(67, 26, -9223372036854775808), 67) == 67000380, "whole(make(67, 26, -9223372036854775808), 67)");
    assert(times16(make(67, 26, -9223372036854775808), 67) == 67007396, "times16(make(67, 26, -9223372036854775808), 67)");
    assert(floored(make(67, 26, -9223372036854775808), 67) == 66999617, "floored(make(67, 26, -9223372036854775808), 67)");
    assert(ceiled(make(67, 26, -9223372036854775808), 67) == 67001292, "ceiled(make(67, 26, -9223372036854775808), 67)");
    assert(clamped(make(67, 26, -9223372036854775808), 67) == 67250725, "clamped(make(67, 26, -9223372036854775808), 67)");
    assert(low(make(67, 26, -9223372036854775808), 67) == 67247932, "low(make(67, 26, -9223372036854775808), 67)");
    assert(whole(make(67, 65, 1.5e300), 67) == 67000239, "whole(make(67, 65, 1.5e300), 67)");
    assert(times16(make(67, 65, 1.5e300), 67) == 67004936, "times16(make(67, 65, 1.5e300), 67)");
    assert(floored(make(67, 65, 1.5e300), 67) == 66999476, "floored(make(67, 65, 1.5e300), 67)");
    assert(ceiled(make(67, 65, 1.5e300), 67) == 67001112, "ceiled(make(67, 65, 1.5e300), 67)");
    assert(clamped(make(67, 65, 1.5e300), 67) == 67257610, "clamped(make(67, 65, 1.5e300), 67)");
    assert(low(make(67, 65, 1.5e300), 67) == 67247791, "low(make(67, 65, 1.5e300), 67)");
    assert(whole(make(67, 36, (0 / zero)), 67) == 67000273, "whole(make(67, 36, (0 / zero)), 67)");
    assert(times16(make(67, 36, (0 / zero)), 67) == 67005712, "times16(make(67, 36, (0 / zero)), 67)");
    assert(floored(make(67, 36, (0 / zero)), 67) == 66999510, "floored(make(67, 36, (0 / zero)), 67)");
    assert(ceiled(make(67, 36, (0 / zero)), 67) == 67001175, "ceiled(make(67, 36, (0 / zero)), 67)");
    assert(clamped(make(67, 36, (0 / zero)), 67) == 67248175, "clamped(make(67, 36, (0 / zero)), 67)");
    assert(low(make(67, 36, (0 / zero)), 67) == 67247825, "low(make(67, 36, (0 / zero)), 67)");
    assert(whole(make(67, 64, (1 / zero)), 67) == 67000569, "whole(make(67, 64, (1 / zero)), 67)");
    assert(times16(make(67, 64, (1 / zero)), 67) == 67010484, "times16(make(67, 64, (1 / zero)), 67)");
    assert(floored(make(67, 64, (1 / zero)), 67) == 66999806, "floored(make(67, 64, (1 / zero)), 67)");
    assert(ceiled(make(67, 64, (1 / zero)), 67) == 67001443, "ceiled(make(67, 64, (1 / zero)), 67)");
    assert(clamped(make(67, 64, (1 / zero)), 67) == 67272560, "clamped(make(67, 64, (1 / zero)), 67)");
    assert(low(make(67, 64, (1 / zero)), 67) == 67248121, "low(make(67, 64, (1 / zero)), 67)");
    assert(whole(make(67, 46, (-1 / zero)), 67) == 67000945, "whole(make(67, 46, (-1 / zero)), 67)");
    assert(times16(make(67, 46, (-1 / zero)), 67) == 67016760, "times16(make(67, 46, (-1 / zero)), 67)");
    assert(floored(make(67, 46, (-1 / zero)), 67) == 67000182, "floored(make(67, 46, (-1 / zero)), 67)");
    assert(ceiled(make(67, 46, (-1 / zero)), 67) == 67001884, "ceiled(make(67, 46, (-1 / zero)), 67)");
    assert(clamped(make(67, 46, (-1 / zero)), 67) == 67257610, "clamped(make(67, 46, (-1 / zero)), 67)");
    assert(low(make(67, 46, (-1 / zero)), 67) == 67236465, "low(make(67, 46, (-1 / zero)), 67)");
    assert(whole(make(67, 66, -0.25), 67) == 67000971, "whole(make(67, 66, -0.25), 67)");
    assert(times16(make(67, 66, -0.25), 67) == 67017444, "times16(make(67, 66, -0.25), 67)");
    assert(floored(make(67, 66, -0.25), 67) == 67000208, "floored(make(67, 66, -0.25), 67)");
    assert(ceiled(make(67, 66, -0.25), 67) == 67001910, "ceiled(make(67, 66, -0.25), 67)");
    assert(clamped(make(67, 66, -0.25), 67) == 67257610, "clamped(make(67, 66, -0.25), 67)");
    assert(low(make(67, 66, -0.25), 67) == 67231371, "low(make(67, 66, -0.25), 67)");
    assert(whole(make(67, 56, 1e-300), 67) == 67000968, "whole(make(67, 56, 1e-300), 67)");
    assert(times16(make(67, 56, 1e-300), 67) == 67017356, "times16(make(67, 56, 1e-300), 67)");
    assert(floored(make(67, 56, 1e-300), 67) == 67000262, "floored(make(67, 56, 1e-300), 67)");
    assert(ceiled(make(67, 56, 1e-300), 67) == 67001964, "ceiled(make(67, 56, 1e-300), 67)");
    assert(clamped(make(67, 56, 1e-300), 67) == 67257610, "clamped(make(67, 56, 1e-300), 67)");
    assert(low(make(67, 56, 1e-300), 67) == 67233928, "low(make(67, 56, 1e-300), 67)");
    assert(xorFloors(numbers(0, -1, 0), 0) == 0, "xorFloors(numbers(0, -1, 0), 0)");
    assert(xorCeils(numbers(0, -1, 0), 0) == 0, "xorCeils(numbers(0, -1, 0), 0)");
    assert(xorTruncs(numbers(0, -1, 0), 0) == 0, "xorTruncs(numbers(0, -1, 0), 0)");
    assert(xorFloors(numbers(1, -1, 0), 1) == -8, "xorFloors(numbers(1, -1, 0), 1)");
    assert(xorCeils(numbers(1, -1, 0), 1) == -8, "xorCeils(numbers(1, -1, 0), 1)");
    assert(xorTruncs(numbers(1, -1, 0), 1) == -8, "xorTruncs(numbers(1, -1, 0), 1)");
    assert(xorFloors(numbers(7, -1, 0), 7) == -4, "xorFloors(numbers(7, -1, 0), 7)");
    assert(xorCeils(numbers(7, -1, 0), 7) == -9, "xorCeils(numbers(7, -1, 0), 7)");
    assert(xorTruncs(numbers(7, -1, 0), 7) == -8, "xorTruncs(numbers(7, -1, 0), 7)");
    assert(xorFloors(numbers(8, -1, 0), 8) == 6, "xorFloors(numbers(8, -1, 0), 8)");
    assert(xorCeils(numbers(8, -1, 0), 8) == 12, "xorCeils(numbers(8, -1, 0), 8)");
    assert(xorTruncs(numbers(8, -1, 0), 8) == 3, "xorTruncs(numbers(8, -1, 0), 8)");
    assert(xorFloors(numbers(67, -1, 0), 67) == 13, "xorFloors(numbers(67, -1, 0), 67)");
    assert(xorCeils(numbers(67, -1, 0), 67) == -3, "xorCeils(numbers(67, -1, 0), 67)");
    assert(xorTruncs(numbers(67, -1, 0), 67) == -12, "xorTruncs(numbers(67, -1, 0), 67)");
    assert(xorFloors(numbers(67, 0, 3.7e19), 67) == -829685771, "xorFloors(numbers(67, 0, 3.7e19), 67)");
    assert(xorCeils(numbers(67, 0, 3.7e19), 67) == 829685765, "xorCeils(numbers(67, 0, 3.7e19), 67)");
    assert(xorTruncs(numbers(67, 0, 3.7e19), 67) == 829685772, "xorTruncs(numbers(67, 0, 3.7e19), 67)");
    assert(xorFloors(numbers(67, 65, -2.5e22), 67) == 1115684872, "xorFloors(numbers(67, 65, -2.5e22), 67)");
    assert(xorCeils(numbers(67, 65, -2.5e22), 67) == -1115684869, "xorCeils(numbers(67, 65, -2.5e22), 67)");
    assert(xorTruncs(numbers(67, 65, -2.5e22), 67) == -1115684879, "xorTruncs(numbers(67, 65, -2.5e22), 67)");
    assert(xorFloors(numbers(67, 10, 0.5), 67) == -11, "xorFloors(numbers(67, 10, 0.5), 67)");
    assert(xorCeils(numbers(67, 10, 0.5), 67) == 5, "xorCeils(numbers(67, 10, 0.5), 67)");
    assert(xorTruncs(numbers(67, 10, 0.5), 67) == 13, "xorTruncs(numbers(67, 10, 0.5), 67)");
    assert(xorFloors(numbers(67, 64, -0.5), 67) == -14, "xorFloors(numbers(67, 64, -0.5), 67)");
    assert(xorCeils(numbers(67, 64, -0.5), 67) == -4, "xorCeils(numbers(67, 64, -0.5), 67)");
    assert(xorTruncs(numbers(67, 64, -0.5), 67) == -12, "xorTruncs(numbers(67, 64, -0.5), 67)");
    assert(xorFloors(numbers(67, 20, 2147483647), 67) == -2147483637, "xorFloors(numbers(67, 20, 2147483647), 67)");
    assert(xorCeils(numbers(67, 20, 2147483647), 67) == 2147483640, "xorCeils(numbers(67, 20, 2147483647), 67)");
    assert(xorTruncs(numbers(67, 20, 2147483647), 67) == 2147483633, "xorTruncs(numbers(67, 20, 2147483647), 67)");
    assert(xorFloors(numbers(67, 66, 2147483647.9), 67) == -2147483637, "xorFloors(numbers(67, 66, 2147483647.9), 67)");
    assert(xorCeils(numbers(67, 66, 2147483647.9), 67) == -2147483641, "xorCeils(numbers(67, 66, 2147483647.9), 67)");
    assert(xorTruncs(numbers(67, 66, 2147483647.9), 67) == 2147483633, "xorTruncs(numbers(67, 66, 2147483647.9), 67)");
    assert(xorFloors(numbers(67, 30, 2147483648), 67) == 2147483639, "xorFloors(numbers(67, 30, 2147483648), 67)");
    assert(xorCeils(numbers(67, 30, 2147483648), 67) == -2147483642, "xorCeils(numbers(67, 30, 2147483648), 67)");
    assert(xorTruncs(numbers(67, 30, 2147483648), 67) == -2147483633, "xorTruncs(numbers(67, 30, 2147483648), 67)");
    assert(xorFloors(numbers(67, 65, -2147483648), 67) == -2147483640, "xorFloors(numbers(67, 65, -2147483648), 67)");
    assert(xorCeils(numbers(67, 65, -2147483648), 67) == 2147483643, "xorCeils(numbers(67, 65, -2147483648), 67)");
    assert(xorTruncs(numbers(67, 65, -2147483648), 67) == 2147483633, "xorTruncs(numbers(67, 65, -2147483648), 67)");
    assert(xorFloors(numbers(67, 40, -2147483648.9), 67) == -2147483639, "xorFloors(numbers(67, 40, -2147483648.9), 67)");
    assert(xorCeils(numbers(67, 40, -2147483648.9), 67) == -2147483642, "xorCeils(numbers(67, 40, -2147483648.9), 67)");
    assert(xorTruncs(numbers(67, 40, -2147483648.9), 67) == -2147483633, "xorTruncs(numbers(67, 40, -2147483648.9), 67)");
    assert(xorFloors(numbers(67, 64, -2147483649), 67) == 2147483634, "xorFloors(numbers(67, 64, -2147483649), 67)");
    assert(xorCeils(numbers(67, 64, -2147483649), 67) == -2147483645, "xorCeils(numbers(67, 64, -2147483649), 67)");
    assert(xorTruncs(numbers(67, 64, -2147483649), 67) == -2147483637, "xorTruncs(numbers(67, 64, -2147483649), 67)");
    assert(xorFloors(numbers(67, 50, 3000000000), 67) == 1294967286, "xorFloors(numbers(67, 50, 3000000000), 67)");
    assert(xorCeils(numbers(67, 50, 3000000000), 67) == -1294967295, "xorCeils(numbers(67, 50, 3000000000), 67)");
    assert(xorTruncs(numbers(67, 50, 3000000000), 67) == -1294967288, "xorTruncs(numbers(67, 50, 3000000000), 67)");
    assert(xorFloors(numbers(67, 66, -3000000000), 67) == -1294967308, "xorFloors(numbers(67, 66, -3000000000), 67)");
    assert(xorCeils(numbers(67, 66, -3000000000), 67) == 1294967303, "xorCeils(numbers(67, 66, -3000000000), 67)");
    assert(xorTruncs(numbers(67, 66, -3000000000), 67) == 1294967310, "xorTruncs(numbers(67, 66, -3000000000), 67)");
    assert(xorFloors(numbers(67, 60, 4294967301.7), 67) == -12, "xorFloors(numbers(67, 60, 4294967301.7), 67)");
    assert(xorCeils(numbers(67, 60, 4294967301.7), 67) == 6, "xorCeils(numbers(67, 60, 4294967301.7), 67)");
    assert(xorTruncs(numbers(67, 60, 4294967301.7), 67) == 12, "xorTruncs(numbers(67, 60, 4294967301.7), 67)");
    assert(xorFloors(numbers(67, 65, -4294967301.2), 67) == -14, "xorFloors(numbers(67, 65, -4294967301.2), 67)");
    assert(xorCeils(numbers(67, 65, -4294967301.2), 67) == 0, "xorCeils(numbers(67, 65, -4294967301.2), 67)");
    assert(xorTruncs(numbers(67, 65, -4294967301.2), 67) == 10, "xorTruncs(numbers(67, 65, -4294967301.2), 67)");
    assert(xorFloors(numbers(67, 6, 9007199254740994), 67) == 9, "xorFloors(numbers(67, 6, 9007199254740994), 67)");
    assert(xorCeils(numbers(67, 6, 9007199254740994), 67) == -8, "xorCeils(numbers(67, 6, 9007199254740994), 67)");
    assert(xorTruncs(numbers(67, 6, 9007199254740994), 67) == -16, "xorTruncs(numbers(67, 6, 9007199254740994), 67)");
    assert(xorFloors(numbers(67, 64, 1e20), 67) == 1661992973, "xorFloors(numbers(67, 64, 1e20), 67)");
    assert(xorCeils(numbers(67, 64, 1e20), 67) == -1661992964, "xorCeils(numbers(67, 64, 1e20), 67)");
    assert(xorTruncs(numbers(67, 64, 1e20), 67) == -1661992972, "xorTruncs(numbers(67, 64, 1e20), 67)");
    assert(xorFloors(numbers(67, 16, -1e20), 67) == -1661992950, "xorFloors(numbers(67, 16, -1e20), 67)");
    assert(xorCeils(numbers(67, 16, -1e20), 67) == 1661992954, "xorCeils(numbers(67, 16, -1e20), 67)");
    assert(xorTruncs(numbers(67, 16, -1e20), 67) == 1661992947, "xorTruncs(numbers(67, 16, -1e20), 67)");
    assert(xorFloors(numbers(67, 66, 9223372036854775808), 67) == -12, "xorFloors(numbers(67, 66, 9223372036854775808), 67)");
    assert(xorCeils(numbers(67, 66, 9223372036854775808), 67) == 7, "xorCeils(numbers(67, 66, 9223372036854775808), 67)");
    assert(xorTruncs(numbers(67, 66, 9223372036854775808), 67) == 14, "xorTruncs(numbers(67, 66, 9223372036854775808), 67)");
    assert(xorFloors(numbers(67, 26, -9223372036854775808), 67) == 10, "xorFloors(numbers(67, 26, -9223372036854775808), 67)");
    assert(xorCeils(numbers(67, 26, -9223372036854775808), 67) == -11, "xorCeils(numbers(67, 26, -9223372036854775808), 67)");
    assert(xorTruncs(numbers(67, 26, -9223372036854775808), 67) == -13, "xorTruncs(numbers(67, 26, -9223372036854775808), 67)");
    assert(xorFloors(numbers(67, 65, 1.5e300), 67) == 8, "xorFloors(numbers(67, 65, 1.5e300), 67)");
    assert(xorCeils(numbers(67, 65, 1.5e300), 67) == -5, "xorCeils(numbers(67, 65, 1.5e300), 67)");
    assert(xorTruncs(numbers(67, 65, 1.5e300), 67) == -15, "xorTruncs(numbers(67, 65, 1.5e300), 67)");
    assert(xorFloors(numbers(67, 36, (0 / zero)), 67) == 5, "xorFloors(numbers(67, 36, (0 / zero)), 67)");
    assert(xorCeils(numbers(67, 36, (0 / zero)), 67) == -12, "xorCeils(numbers(67, 36, (0 / zero)), 67)");
    assert(xorTruncs(numbers(67, 36, (0 / zero)), 67) == -4, "xorTruncs(numbers(67, 36, (0 / zero)), 67)");
    assert(xorFloors(numbers(67, 64, (1 / zero)), 67) == 13, "xorFloors(numbers(67, 64, (1 / zero)), 67)");
    assert(xorCeils(numbers(67, 64, (1 / zero)), 67) == -4, "xorCeils(numbers(67, 64, (1 / zero)), 67)");
    assert(xorTruncs(numbers(67, 64, (1 / zero)), 67) == -12, "xorTruncs(numbers(67, 64, (1 / zero)), 67)");
    assert(xorFloors(numbers(67, 46, (-1 / zero)), 67) == -11, "xorFloors(numbers(67, 46, (-1 / zero)), 67)");
    assert(xorCeils(numbers(67, 46, (-1 / zero)), 67) == 5, "xorCeils(numbers(67, 46, (-1 / zero)), 67)");
    assert(xorTruncs(numbers(67, 46, (-1 / zero)), 67) == 12, "xorTruncs(numbers(67, 46, (-1 / zero)), 67)");
    assert(xorFloors(numbers(67, 66, -0.25), 67) == 11, "xorFloors(numbers(67, 66, -0.25), 67)");
    assert(xorCeils(numbers(67, 66, -0.25), 67) == 7, "xorCeils(numbers(67, 66, -0.25), 67)");
    assert(xorTruncs(numbers(67, 66, -0.25), 67) == 14, "xorTruncs(numbers(67, 66, -0.25), 67)");
    assert(xorFloors(numbers(67, 56, 1e-300), 67) == -11, "xorFloors(numbers(67, 56, 1e-300), 67)");
    assert(xorCeils(numbers(67, 56, 1e-300), 67) == 5, "xorCeils(numbers(67, 56, 1e-300), 67)");
    assert(xorTruncs(numbers(67, 56, 1e-300), 67) == 13, "xorTruncs(numbers(67, 56, 1e-300), 67)");
    assert(byTen(0, 0) == 0, "byTen(0, 0)");
    assert(byTen(0, 9) == 0, "byTen(0, 9)");
    assert(byTen(0, -9) == 0, "byTen(0, -9)");
    assert(byTen(0, 2147483647) == 0, "byTen(0, 2147483647)");
    assert(byTen(0, -2147483648) == 0, "byTen(0, -2147483648)");
    assert(byTen(4, 0) == -19012344, "byTen(4, 0)");
    assert(byTen(4, 9) == -19012344, "byTen(4, 9)");
    assert(byTen(4, -9) == -19012344, "byTen(4, -9)");
    assert(byTen(4, 2147483647) == 839981112, "byTen(4, 2147483647)");
    assert(byTen(4, -2147483648) == -878005800, "byTen(4, -2147483648)");
    assert(byTen(5, 0) == -35543209, "byTen(5, 0)");
    assert(byTen(5, 9) == -35543209, "byTen(5, 9)");
    assert(byTen(5, -9) == -35543209, "byTen(5, -9)");
    assert(byTen(5, 2147483647) == 823450247, "byTen(5, 2147483647)");
    assert(byTen(5, -2147483648) == -894536665, "byTen(5, -2147483648)");
    assert(byTen(64, 0) == 2543695413, "byTen(64, 0)");
    assert(byTen(64, 9) == 2543695413, "byTen(64, 9)");
    assert(byTen(64, -9) == 2543695413, "byTen(64, -9)");
    assert(byTen(64, 2147483647) == 3402688869, "byTen(64, 2147483647)");
    assert(byTen(64, -2147483648) == 1684701957, "byTen(64, -2147483648)");
    assert(byTen(67, 0) == 3343829957, "byTen(67, 0)");
    assert(byTen(67, 9) == 3343829957, "byTen(67, 9)");
    assert(byTen(67, -9) == 3343829957, "byTen(67, -9)");
    assert(byTen(67, 2147483647) == 4202823413, "byTen(67, 2147483647)");
    assert(byTen(67, -2147483648) == 2484836501, "byTen(67, -2147483648)");

    print("done.");
}

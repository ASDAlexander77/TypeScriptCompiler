// Math.floor, Math.ceil and Math.trunc kept as numbers, over arrays: each vector of them is the conversion to
// integers and back where every element is inside an int32, the library's call otherwise (#2547: on x86-64 before
// SSE4.1, the default, each element was a call of the C library). Math.round keeps its floor. Values as Node gives
// them, with the sign of each zero (1 / value).
export function floors(a: Float64Array, o: Float64Array) { for (let i = 0; i < a.length; i++) o[i] = Math.floor(a[i]); }
export function ceils(a: Float64Array, o: Float64Array) { for (let i = 0; i < a.length; i++) o[i] = Math.ceil(a[i]); }
export function truncs(a: Float64Array, o: Float64Array) { for (let i = 0; i < a.length; i++) o[i] = Math.trunc(a[i]); }
export function rounds(a: Float64Array, o: Float64Array) { for (let i = 0; i < a.length; i++) o[i] = Math.round(a[i]); }
export function floorsOfNumbers(a: number[], o: number[]) { for (let i = 0; i < a.length; i++) o[i] = Math.floor(a[i]); }
export function truncsOfFloats(a: Float32Array, o: Float32Array) { for (let i = 0; i < a.length; i++) o[i] = Math.trunc(a[i]); }

function text(o: Float64Array, n: int): string {
    let s = "";
    for (let i = 0; i < n; i++) { if (i > 0) s += ";"; s += o[i] + "/" + (1 / o[i]); }
    return s;
}

function main() {
    const v: number[] = [0, -0, 0.5, -0.5, 0.49999999999999994, 1, -1, 1.5, -1.5, 2.5, -2.5, 0.9999999999999999, -0.9999999999999999, 4503599627370495.5, -4503599627370495.5, 4503599627370496, 4503599627370497, 9007199254740991, -9007199254740991, 1e+300, -1e+300, 5e-324, -5e-324, 123456.789, -123456.789, 2147483647.5, -2147483648.5, 2147483648, -2147483649, Infinity, -Infinity, NaN, 1000000000000000.5, 3, -7, 2147483646.25];
    const n = v.length;
    // each number at every place of a vector: the row is repeated, moved on by one
    for (let shift = 0; shift < 4; shift++) {
        const a = new Float64Array(n + shift), o = new Float64Array(n + shift);
        for (let i = 0; i < n + shift; i++) a[i] = v[(i + n - shift) % n];
        const back = new Float64Array(n);
        floors(a, o); for (let i = 0; i < n; i++) back[i] = o[i + shift];
        assert(text(back, n) == "0/Infinity;0/-Infinity;0/Infinity;-1/-1;0/Infinity;1/1;-1/-1;1/1;-2/-0.5;2/0.5;-3/-0.3333333333333333;0/Infinity;-1/-1;4503599627370495/2.2204460492503136e-16;-4503599627370496/-2.220446049250313e-16;4503599627370496/2.220446049250313e-16;4503599627370497/2.2204460492503126e-16;9007199254740991/1.1102230246251568e-16;-9007199254740991/-1.1102230246251568e-16;1e+300/1e-300;-1e+300/-1e-300;0/Infinity;-1/-1;123456/0.000008100051840331778;-123457/-0.000008099986230023408;2147483647/4.656612875245797e-10;-2147483649/-4.656612870908988e-10;2147483648/4.656612873077393e-10;-2147483649/-4.656612870908988e-10;Infinity/0;-Infinity/0;NaN/NaN;1000000000000000/1e-15;3/0.3333333333333333;-7/-0.14285714285714285;2147483646/4.656612877414201e-10", "floor");
        ceils(a, o); for (let i = 0; i < n; i++) back[i] = o[i + shift];
        assert(text(back, n) == "0/Infinity;0/-Infinity;1/1;0/-Infinity;1/1;1/1;-1/-1;2/0.5;-1/-1;3/0.3333333333333333;-2/-0.5;1/1;0/-Infinity;4503599627370496/2.220446049250313e-16;-4503599627370495/-2.2204460492503136e-16;4503599627370496/2.220446049250313e-16;4503599627370497/2.2204460492503126e-16;9007199254740991/1.1102230246251568e-16;-9007199254740991/-1.1102230246251568e-16;1e+300/1e-300;-1e+300/-1e-300;1/1;0/-Infinity;123457/0.000008099986230023408;-123456/-0.000008100051840331778;2147483648/4.656612873077393e-10;-2147483648/-4.656612873077393e-10;2147483648/4.656612873077393e-10;-2147483649/-4.656612870908988e-10;Infinity/0;-Infinity/0;NaN/NaN;1000000000000001/9.99999999999999e-16;3/0.3333333333333333;-7/-0.14285714285714285;2147483647/4.656612875245797e-10", "ceil");
        truncs(a, o); for (let i = 0; i < n; i++) back[i] = o[i + shift];
        assert(text(back, n) == "0/Infinity;0/-Infinity;0/Infinity;0/-Infinity;0/Infinity;1/1;-1/-1;1/1;-1/-1;2/0.5;-2/-0.5;0/Infinity;0/-Infinity;4503599627370495/2.2204460492503136e-16;-4503599627370495/-2.2204460492503136e-16;4503599627370496/2.220446049250313e-16;4503599627370497/2.2204460492503126e-16;9007199254740991/1.1102230246251568e-16;-9007199254740991/-1.1102230246251568e-16;1e+300/1e-300;-1e+300/-1e-300;0/Infinity;0/-Infinity;123456/0.000008100051840331778;-123456/-0.000008100051840331778;2147483647/4.656612875245797e-10;-2147483648/-4.656612873077393e-10;2147483648/4.656612873077393e-10;-2147483649/-4.656612870908988e-10;Infinity/0;-Infinity/0;NaN/NaN;1000000000000000/1e-15;3/0.3333333333333333;-7/-0.14285714285714285;2147483646/4.656612877414201e-10", "trunc");
        rounds(a, o); for (let i = 0; i < n; i++) back[i] = o[i + shift];
        assert(text(back, n) == "0/Infinity;0/-Infinity;1/1;0/-Infinity;0/Infinity;1/1;-1/-1;2/0.5;-1/-1;3/0.3333333333333333;-2/-0.5;1/1;-1/-1;4503599627370496/2.220446049250313e-16;-4503599627370495/-2.2204460492503136e-16;4503599627370496/2.220446049250313e-16;4503599627370497/2.2204460492503126e-16;9007199254740991/1.1102230246251568e-16;-9007199254740991/-1.1102230246251568e-16;1e+300/1e-300;-1e+300/-1e-300;0/Infinity;0/-Infinity;123457/0.000008099986230023408;-123457/-0.000008099986230023408;2147483648/4.656612873077393e-10;-2147483648/-4.656612873077393e-10;2147483648/4.656612873077393e-10;-2147483649/-4.656612870908988e-10;Infinity/0;-Infinity/0;NaN/NaN;1000000000000001/9.99999999999999e-16;3/0.3333333333333333;-7/-0.14285714285714285;2147483646/4.656612877414201e-10", "round");
    }

    const numbers: number[] = [], whole: number[] = [];
    for (let i = 0; i < 67; i++) { numbers.push(i * 0.75 - 20.5); whole.push(0); }
    floorsOfNumbers(numbers, whole);
    let sum: number = 0;
    for (let i = 0; i < 67; i++) sum += whole[i] * (i + 1);
    assert(sum == 27642, "floor of number[]");

    const f = new Float32Array(67), fo = new Float32Array(67);
    for (let i = 0; i < 67; i++) f[i] = i * 0.75 - 20.5;
    f[5] = 3e9; f[6] = -0.25;
    truncsOfFloats(f, fo);
    let fsum: number = 0;
    // (as a number first: two floats are multiplied as floats, #2553)
    for (let i = 0; i < 67; i++) { const x: number = fo[i]; fsum += x * (i + 1); }
    assert(fsum == 18000028151, "trunc of floats");
    assert(1 / fo[6] == -Infinity, "-0 of a float");

    print("done.");
}

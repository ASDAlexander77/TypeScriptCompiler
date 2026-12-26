// An element of a Float32Array read is a number, as in JavaScript: what is worked out with it is in double
// precision, and only the store back rounds to a float. A value declared `f32` keeps single precision (#2553, a
// ruling). The values are Node's.
export function single(a: Float32Array, b: Float32Array, o: Float32Array): void {
    for (let i = 0; i < o.length; i++) o[i] = a[i] * b[i];
}

export function chain(a: Float32Array, b: Float32Array, c: Float32Array, o: Float32Array): void {
    for (let i = 0; i < o.length; i++) o[i] = a[i] * b[i] + c[i];
}

export function chainOfFloats(a: Float32Array, b: Float32Array, c: Float32Array, o: Float32Array): void {
    for (let i = 0; i < o.length; i++) {
        const x: f32 = a[i], y: f32 = b[i], z: f32 = c[i];
        o[i] = x * y + z;
    }
}

function main() {
    const f = new Float32Array(4);
    f[0] = 16777217.5; f[1] = 0.1; f[2] = 2.5;
    const k = 3;
    let s: number = 0;
    s += f[0] * k;
    assert(s == 50331654, "a product kept in a number");
    assert(f[0] * f[0] == 281475043819524, "a square");
    assert(f[1] * 3 == 0.30000000447034836, "times a constant");
    assert(f[1] + f[1] + f[1] == 0.30000000447034836, "a sum of three");
    assert(f[0] * 16777217 == 281475027042306, "times a whole number");

    // a variable with no type of its own is a number too
    const x = f[1];
    assert(x * 3 == 0.30000000447034836, "through a variable");
    assert(f[1] == 0.10000000149011612 && -f[1] == -0.10000000149011612, "the element itself");
    assert(Math.sqrt(f[1]) == 0.3162277683729184, "an argument");

    // the store rounds: compound assignments, ++ and --
    f[2] += 0.1;
    f[3] = f[1] * f[1] + f[2];
    f[2]++;
    f[1] *= 3;
    --f[0];
    assert(f[0] == 16777216 && f[1] == 0.30000001192092896 && f[2] == 3.5999999046325684 && f[3] == 2.609999895095825, "stores");

    // for...of gives numbers
    let t: number = 0;
    for (const v of f) t += v * 3;
    assert(t == 50331667.529999435, "for...of");

    // an f32 stays single precision
    const g: f32 = f[1];
    const h: f32 = 3;
    const gh: number = g * h;
    assert(gh == 0.9000000357627869, "f32 by f32");
    const third: f32 = 0.1;
    const product: number = third * h;
    assert(product == 0.30000001192092896, "f32 by f32, not a double's product");

    const a = new Float32Array(9), b = new Float32Array(9), c = new Float32Array(9);
    const o1 = new Float32Array(9), o2 = new Float32Array(9), o3 = new Float32Array(9);
    for (let i = 0; i < 9; i++) { a[i] = 16777217.5 + i * 3.7; b[i] = 0.1 * (i + 1); c[i] = 1 / (i + 3); }
    single(a, b, o1);
    chain(a, b, c, o2);
    chainOfFloats(a, b, c, o3);
    let s1: number = 0, s2: number = 0;
    for (let i = 0; i < 9; i++) { s1 += o1[i] * (i + 1); s2 += o2[i] * (i + 1); }
    assert(s1 == 478151354.375, "one operation stored");
    assert(s2 == 478151363.125, "a chain stored");
    for (let i = 0; i < 9; i++) {
        const want: number = a[i] * b[i] + c[i];
        const stored = new Float32Array(1);
        stored[0] = want;
        assert(o2[i] == stored[0], "the chain is the double's value, rounded once");
    }
    let apart = 0;
    for (let i = 0; i < 9; i++) {
        const x: f32 = a[i], y: f32 = b[i], z: f32 = c[i];
        const want: f32 = x * y + z;
        assert(o3[i] == want, "the chain of floats is worked out in floats");
        if (o3[i] != o2[i]) apart++;
    }
    // (rounded twice against once: the two differ somewhere)
    assert(apart > 0, "floats and doubles differ");

    print("done.");
}

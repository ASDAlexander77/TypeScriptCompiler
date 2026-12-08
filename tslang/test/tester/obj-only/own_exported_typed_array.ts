// TSLANG_ISSUES 267: under -mm=own, a module another module may call that takes a typed array compiled to an
// object only if the default library's `copyWithin`, `fill`, `reverse` and `sort`, which return `this`, said so
// in their signatures (`@lends("this")`): their callers in another module can't read their bodies.
export function scaleF32(a: Float32Array, n: int) {
    for (let i = 0; i < n; i++) a[i] = a[i] * 0.5 + 1;
}

export function tidyF16(a: Float16Array) {
    return a.fill(1, 0, 2).reverse().sort().copyWithin(0, 1).length;
}

export function tidyI32(a: Int32Array) {
    return a.fill(3).reverse().sort().copyWithin(1, 0)[0];
}

function main() {
    const f = new Float32Array(4);
    scaleF32(f, 4);
    print(f[0], tidyF16(new Float16Array(4)), tidyI32(new Int32Array(4)));
}

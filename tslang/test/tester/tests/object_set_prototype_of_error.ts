// an object here has no prototype: Object.setPrototypeOf is a clear error (TSLANG 233, user ruling)
function main() {
    const p = { a: 1 };
    const o = { b: 2 };
    Object.setPrototypeOf(o, p);
    print(o.b);
}

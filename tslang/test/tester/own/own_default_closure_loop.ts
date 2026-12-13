// -mm=own: a closure made by a parameter's default value (`f = () => a`) is owned by the default's slot of the frame and
// given back at the exit, as under rc: its box was never stored there and leaked once per call. Looped: memory stays flat.
class A {
    v = 3;
    p(x = 2, f = () => x) {
        return f();
    }
}

function g(a = 5, f = () => a) {
    return f();
}

function main() {
    let t = 0;
    const o = new A();
    for (let i = 0; i < 1000000; i++) {
        t += o.p() + g() + o.p(i, () => 1);
    }

    print(t);
}

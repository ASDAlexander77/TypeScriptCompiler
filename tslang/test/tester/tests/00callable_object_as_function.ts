// An object type with a call signature and other members, `{ (x: number): number; tag?: string }`, given where a plain
// function is wanted: its call signature's function, which it was not taken for - the call crashed (#2441).

type Tagged = { (x: number): number; tag?: string };

function apply(f: (x: number) => number, x: number): number {
    return f(x);
}

function counter(by: number): Tagged {
    let calls = 0;
    return (x: number) => {
        calls++;
        return x * by + calls;
    };
}

function callables() {
    const f = counter(10);
    f.tag = "t" + 1;
    assert(apply(f, 1) == 11 && apply(f, 1) == 12 && f(1) == 13, "one function, called three ways");
    assert(f.tag == "t1", "its other member");

    let held: (x: number) => number = f;
    assert(held(2) == 24, "a variable");
    held = counter(100);
    assert(held(1) == 101, "a temporary");

    const twice: Tagged = (x: number) => x * 2;
    assert(apply(twice, 4) == 8, "one that captures nothing");
}

function main() {
    callables();
    print("done.");
}

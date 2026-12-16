// Everyday programs with an `any`, a function of the language as a value, and what is left of a union's object

// an array in an `any` read as an array (#1646)
function flat(x: any): string {
    if (Array.isArray(x)) {
        let s = "";
        for (let i = 0; i < x.length; i++) s += flat(x[i]);
        return "[" + s + "]";
    }

    return `${x}`;
}

function arraysInAny() {
    assert(flat([1, [2, "q"]]) == "[1[2q]]");
    const a: any = [1, "x"];
    assert(Array.isArray(a) && a.length == 2 && a[1] == "x");
    const u: unknown = [3];
    assert(Array.isArray(u) && u.length == 1);
}

// `print` given as a callback (#1639)
function each(f: (x: number, s: string) => void) {
    f(1, "z");
}

function printAsValue() {
    each(print);
    const o: { log: (m: string) => void } = { log: print };
    o.log("x");
    const log: (m: string) => void = print;
    log("hey");
}

// the rest of a union's object is what its member has
type Shape = { kind: "circle"; r: number } | { kind: "rect"; w: number; h: number };
function restOf(s: Shape) {
    const { kind, ...rest } = s;
    return kind + ("r" in rest) + ("h" in rest);
}

function main() {
    arraysInAny();
    printAsValue();
    assert(restOf({ kind: "circle", r: 2 }) == "circletruefalse");
    assert(restOf({ kind: "rect", w: 2, h: 3 }) == "rectfalsetrue");
    print("done.");
}

main();

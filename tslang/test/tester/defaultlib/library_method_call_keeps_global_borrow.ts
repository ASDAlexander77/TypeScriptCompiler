// A call of a library class's method through its vtable (`x.toString()` of an `x instanceof Error`), which the program overrides
// nowhere, is the library's function: -mm=own took it for an unknown call that may overwrite any global, and a
// for...of element of a global iterator given to a function making it was "used after 'it' is released" (#2062).
function text(x: any): string {
    if (typeof x == "string") return x;
    if (x instanceof Error) return x.toString();
    return "o";
}

function errorText(e: Error): string {
    return e.toString();
}

const a: any = "x";
const arr = [a, "y"];
const it = arr.values();
let all = "";
for (const v of it) {
    all += text(v) + ",";
}

assert(all == "x,y,", "elements");

const names = ["n1", "n2"];
const nit = names.values();
let shown = "";
for (const n of nit) {
    shown += errorText(new Error(n)) + ";";
}

assert(shown == "Error: n1;Error: n2;", "errors");

function main() {
    try {
        throw new Error("boom");
    } catch (e: any) {
        assert(text(e) == "Error: boom", "caught");
    }

    print("done.");
}

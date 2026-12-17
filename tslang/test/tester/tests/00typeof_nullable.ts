// typeof of a string or a function that may be null, a pointer with no tag (#1673)
function kind(s: string | null): string {
    if (typeof s === "string") return "text of " + s.length;
    return typeof s === "object" ? "null" : "other";
}

let ran = 0;

function run(f: (() => void) | null): boolean {
    if (typeof f === "function") {
        f();
        return true;
    }

    return typeof f != "object";
}

function optional(s?: string | null): string {
    switch (typeof s) {
        case "string": return "s";
        case "undefined": return "u";
        default: return "n";
    }
}

class Holder {
    name: string | null = null;
}

function main() {
    assert(kind("abc") == "text of 3" && kind(null) == "null" && kind("") == "text of 0");
    assert(run(() => { ran++; }) && !run(null) && ran == 1);
    assert(optional("a") == "s" && optional() == "u" && optional(null) == "n");
    const h = new Holder();
    assert(typeof h.name != "string" && typeof h.name == "object");
    h.name = "x";
    assert(typeof h.name == "string");
    print("done.");
}

main();

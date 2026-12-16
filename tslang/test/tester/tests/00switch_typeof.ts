// #1553: `switch (typeof v)` narrows v in its cases, as `if (typeof v === "string")` does
class Point { constructor(public x: number) {} }

function size(v: number | string): number {
    switch (typeof v) {
        case "number": return v + 1;
        case "string": return v.length;
    }

    return 0;
}

function byDefault(v: number | string): number {
    switch (typeof v) {
        case "string": return v.length;
        default: return v * 2;
    }
}

function maybe(v?: number | string): number {
    switch (typeof v) {
        case "number": return v + 1;
        case "string": return v.length;
        case "undefined": return -1;
    }

    return 0;
}

function together(v: number | string | boolean): string {
    switch (typeof v) {
        case "number":
        case "string":
            return `${v}`;
        default:
            return v ? "yes" : "no";
    }
}

function runsOn(v: number | string): string {
    let r = "";
    switch (typeof v) {
        case "number":
            r += "n";
        case "string":
            r += `${v}`;
    }

    return r;
}

function ofAny(v: any): number {
    switch (typeof v) {
        case "number": return v + 0.5;
        case "string": return v.length;
        case "boolean": return v ? 1 : 0;
        default: return -1;
    }
}

function assigned(v: any): string {
    switch (typeof v) {
        case "number":
            v = "was a number";
            break;
    }

    return `${v}`;
}

function shape(v: Point | string): number {
    switch (typeof v) {
        case "class": return v.x;
        default: return v.length;
    }
}

function main() {
    assert(size(5) == 6 && size("abc") == 3, "a union");
    assert(byDefault(5) == 10 && byDefault("abc") == 3, "the default");
    assert(maybe(5) == 6 && maybe("abc") == 3 && maybe() == -1, "an optional");
    assert(together(5) == "5" && together("a") == "a" && together(true) == "yes", "two names, one body");
    assert(runsOn(5) == "n5" && runsOn("a") == "a", "a case that runs on");
    assert(ofAny(5) == 5.5 && ofAny(1.5) == 2 && ofAny("abc") == 3 && ofAny(true) == 1 && ofAny(null) == -1, "an any");
    assert(assigned(5) == "was a number", "assigned in the case");
    assert(shape(new Point(4)) == 4 && shape("abc") == 3, "a class");
    print("done.");
}

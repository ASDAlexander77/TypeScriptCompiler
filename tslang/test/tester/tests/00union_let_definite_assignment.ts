// `let v: number[] | string;` without a value: with strict null checks a read before it is definitely assigned is an
// error (TS2454), and every read here comes after an assignment on each path that reaches it
// (read through typeof: an assignment does not narrow the union here)
function len(v: number[] | string): number {
    if (typeof v === "string") {
        return v.length;
    }

    return v.length;
}

function both(c: boolean): number {
    let v: number[] | string;
    if (c) { v = [1, 2]; } else { v = "abc"; }
    return len(v);
}

function early(c: boolean): number {
    let v: number[] | string;
    if (!c) { return 0; }
    v = "xy";
    return len(v);
}

function caught(): string {
    let v: number[] | string;
    try { v = "t"; } catch (e) { v = "c"; }
    return typeof v === "string" ? v : "";
}

function cases(k: number): string {
    let v: number[] | string;
    switch (k) {
        case 0: v = "zero"; break;
        default: v = "other"; break;
    }

    return typeof v === "string" ? v : "";
}

function main() {
    assert(both(true) == 2 && both(false) == 3, "both branches");
    assert(early(true) == 2 && early(false) == 0, "return before");
    assert(caught() == "t", "try and catch");
    assert(cases(0) == "zero" && cases(1) == "other", "switch with default");
    print("done.");
}

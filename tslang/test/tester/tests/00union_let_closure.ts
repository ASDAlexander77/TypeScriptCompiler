// `let v: number[] | string;` read in a closure: not a read before the assignment (TypeScript reports none in a
// nested function), and `let v!: T` says it is assigned. -mm=own refuses the capture, as it does a class's.
// (read through typeof: an assignment does not narrow the union here)
function len(v: number[] | string): number {
    if (typeof v === "string") {
        return v.length;
    }

    return v.length;
}

function later(): number {
    let v: number[] | string;
    // a function reads it when it is called, after the assignment
    const f = () => len(v);
    v = [1, 2, 3];
    return f();
}

function asserted(): number {
    let v!: number[] | string;
    const set = () => { v = "q"; };
    set();
    return len(v);
}

function main() {
    assert(later() == 3, "closure");
    assert(asserted() == 1, "definite assignment assertion");
    print("done.");
}

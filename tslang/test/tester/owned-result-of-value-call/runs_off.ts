// One that may run off its end hands back undefined: a caller gives back what `f` returned
function maybe(x: number): string | undefined {
    if (x > 0) {
        throw "up";
    }
}

function use(f: () => string): number {
    return f().length;
}

function main() {
    assert(use(() => "ab" + 1) == 3);
    let caught = false;
    try { maybe(1); } catch (e: string) { caught = true; }
    assert(caught);
    print("done.");
}

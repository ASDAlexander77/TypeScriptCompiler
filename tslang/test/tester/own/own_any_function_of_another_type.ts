// A function held as `any`, called as one of another type: a TypeError. It was called as it is, and gave what was left in a register (#2906)
function call(held: any): number {
    try {
        const f: () => number = held;
        return f();
    } catch (e) {
        return -1;
    }
}

function ask(held: any): string {
    try {
        return (held as (text: string) => string)("a");
    } catch (e) {
        return "refused";
    }
}

function main() {
    assert(call((): number => 8) == 8, "of the type");
    assert(call(() => 8) == -1, "an integer's");
    assert(call((text: string) => 1.5) == -1, "one of a text");
    assert(call(5) == -1, "no function");
    assert(ask((text: string) => text + "b") == "ab", "of texts");
    assert(ask((n: number) => "b") == "refused", "one of a number");
    print("done.");
}

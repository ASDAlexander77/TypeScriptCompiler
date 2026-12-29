// `values[c as "M"]` (#2672), `Parameters<E[K]>` (#2673), `Array.isArray` of a union with a tuple (#2675)

const values = { M: 1000, C: 100, X: 10, I: 1, name: "roman" };

function asserted(s: string): number {
    let t = 0;
    for (const c of s) {
        t += values[c as "M"];
    }

    return t;
}

function assertedField(o: { a: string, b: string }, k: string): string {
    return o[k as "a"];
}

type Events = { add: (a: number, b: string) => void, end: () => void };

function emit<K extends keyof Events>(name: K, ...args: Parameters<Events[K]>): number {
    return args.length;
}

function emitArray<K extends keyof Events>(name: K, args: Parameters<Events[K]>): number {
    return args.length;
}

type Pairs = { a: [number, string], c: [string, string], n: number };

function given<K extends keyof Pairs>(name: K, v: Pairs[K]): Pairs[K] {
    return v;
}

function joined(v: [number, string]): string {
    return v[0] + v[1];
}

class Emitter {
    emit<K extends keyof Events>(name: K, ...args: Parameters<Events[K]>): number {
        return args.length;
    }
}

function sumOf(x: number | [string, number]): number {
    if (Array.isArray(x)) {
        return x[1];
    }

    return x + 100;
}

function firstOf(x: string | [string, number]): string {
    return Array.isArray(x) ? x[0] : x;
}

function main() {
    assert(asserted("MCXI") == 1111, "an asserted key");
    assert(assertedField({ a: "1", b: "2" }, "b") == "2", "an asserted key of a parameter");
    assert(emit("add", 1, "x") == 2 && emit("end") == 0, "parameters of a member");
    assert(emitArray("add", [1, "x"]) == 2, "parameters in an array");
    assert(new Emitter().emit("add", 1, "x") == 2, "in a method");
    for (let i = 0; i < 2; i++) {
        assert(joined(given("a", [i, "x" + i])) == i + "x" + i, "a literal of values given as a tuple");
    }

    assert(given("n", 3) == 3, "a number given");
    assert(sumOf(5) == 105 && sumOf(["a", 1]) == 1, "Array.isArray");
    assert(firstOf("s") == "s" && firstOf(["t", 1]) == "t", "Array.isArray of texts");
    print("done.");
}

main();

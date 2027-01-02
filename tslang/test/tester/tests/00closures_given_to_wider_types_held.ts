// A closure that captures something given to a type with the same parameters: with a rest parameter and another result (#3051),
// and to a union with a function of exactly its type (#3053)
type Val = number | boolean | Val[] | ((...args: Val[]) => Val);
type Num = number | ((a: number) => number);
type Rest = string | ((...a: number[]) => number);
type Wide = (...a: number[]) => number | string;

const numeric = (f: (a: number, b: number) => number) => (...args: Val[]) => f(args[0] as number, args[1] as number);
const add = (k: number) => (a: number) => a + k;
const addFirst = (k: number) => (...a: number[]) => a[0] + k + a.length;
const made = (k: number): Num => (a: number) => a * k;

function call(v: Val) {
    return typeof v === "function" ? v(2.5, 2) : 0;
}

function main() {
    assert(call(numeric((a, b) => a + b)) == 4.5, "a wider result, of a type that names itself");

    const n: Num = add(0.5);
    assert(typeof n === "function" && n(1) == 1.5, "exactly the member");
    const m = made(1.5);
    assert(typeof m === "function" && m(3) == 4.5, "returned");

    const r: Rest = addFirst(0.5);
    assert(typeof r === "function" && r(1, 2) == 3.5, "with a rest parameter");
    const w: Wide = addFirst(0.5);
    assert(w(1, 2, 3) == 4.5, "a wider result");

    const q = 0.25;
    const inner = (a: number) => a + q;
    const held: Num[] = [inner, 1, add(2)];
    let sum = 0;
    for (const h of held) {
        sum += typeof h === "function" ? h(1) : h;
    }
    assert(sum == 5.25, "in a list");
    print("done.");
}

main();

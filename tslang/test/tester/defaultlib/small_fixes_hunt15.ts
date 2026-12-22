// #2161, #2162, #2166-#2169, #2174, #2175: name and length of functions, computed member names, frozen literals of a
// declared type, %j, functions and numeric keys printed, `any` with [Symbol.toPrimitive], objects compared by valueOf
const fact = function f(n: number): number { return n <= 1 ? 1 : n * f(n - 1); };
function g(a: number, b: string) {}
function h(a: number, b = 2, c?: number) {}
function rest(a: number, ...more: number[]) {}
const arrow = (x: number) => x;

class Computed { ["w" + 1] = 7; [`k`] = 8; }

class Money {
    constructor(readonly c: number) {}
    valueOf() { return this.c; }
}

class Temp {
    #c = 5;
    [Symbol.toPrimitive](hint: string) { return hint === "string" ? `${this.#c}C` : this.#c; }
}

function main() {
    console.log(fact(5), fact.name, fact.length, g.name, g.length, h.length, rest.length, arrow.name, arrow.length);
    console.log(new Computed().k);

    const frozen: { q: number } = Object.freeze({ q: 1 });
    try {
        frozen.q = 2;
        console.log("written");
    } catch (e) {
        console.log("refused");
    }
    console.log(frozen.q, Object.isFrozen(frozen));

    const counted = { q: 1, n: "a" };
    (counted as { q: number }).q = 5;
    (<{ n: string }>counted).n = "b";
    const still = Object.freeze({ q: 1 });
    try {
        (still as { q: number }).q = 2;
        console.log("written");
    } catch (e) {
        console.log("refused");
    }
    console.log(counted, still.q);

    console.log("%j", { a: 1 });
    console.log("%s", "a", "%d");
    console.log(() => 1, function () {}, g, Math.max);
    console.log({ 2: 3, "a-b": 1 }, { 1.5: "x" });

    const a = new Money(5), b = new Money(7);
    console.log(a < b, a > b, a <= b, a >= b);
    const t = new Temp();
    console.log(`${t}`, +t, (t as any) + 1);
    console.log("done.");
}

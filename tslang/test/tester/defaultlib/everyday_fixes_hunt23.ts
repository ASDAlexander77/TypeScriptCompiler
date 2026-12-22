// Hunt 23's fixes that hold in every memory model (#2335-#2347)

// #2335: a computed key made of a constant template
const part = "a";
const keyed = { [`${part}2`]: 2 };
console.log(keyed.a2);

// #2336: a compound assignment and a call given a yield
function* totals(): Generator<number, void, number> {
    let t = 0;
    while (t < 10) {
        t += yield t;
    }
}
const running = totals();
running.next();
console.log(running.next(4).value, running.next(3).value, running.next(9).done);

// #2341: the first element of an empty literal
const nothing: number | undefined = [][0];
console.log(nothing);

// #2342: a tuple with labels is an array
type Person = [name: string, age: number];
const people: Person[] = [["b", 2]];
console.log(people);
console.log(JSON.stringify(people), people[0].length);

// #2343: Infinity to a parameter of an integer
const unlimited: number = 1 / 0;
console.log([1, 2].slice(0, unlimited).length, "abc".slice(0, unlimited), "abc".substring(1, unlimited));

// #2344: a condition inside another
type Unwrapped<T> = T extends Promise<infer U> ? U : T extends (infer V)[] ? V : T;
const five: Unwrapped<number[]> = 5;
const text: Unwrapped<string> = "s";
console.log(five, text);

// #2347: an alias whose parameter is named as the function's
type Result<T> = { ok: true; v: T } | { ok: false; e: string };
const bind = <T, U>(r: Result<T>, f: (t: T) => Result<U>): Result<U> => r.ok ? f(r.v) : r;
const half = (n: number): Result<number> => n % 2 ? { ok: false, e: "odd" } : { ok: true, v: n / 2 };
const four = bind(half(8), half);
console.log(four.ok ? four.v : four.e);
const odd = bind(half(7), half);
console.log(odd.ok ? odd.v : odd.e);

console.log("done.");

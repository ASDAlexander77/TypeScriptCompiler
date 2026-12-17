// An object literal given to a union with one object type in it is typed by that type, its nested literals too (#1662)
interface P { v: number; next: (number | P)[]; f?: (n: number) => number }
type S = number | { v: number; inner: { w: number }[] };
type O = number | { v: number; next: O[] };

function sum(o: number | P): number {
    if (typeof o == "number") return o;
    let r = o.v;
    for (const x of o.next) r += sum(x);
    return r;
}

function main() {
    const o: number | P = { v: 1, next: [2, { v: 3, next: [{ v: 4.5, next: [] }] }] };
    assert(sum(o) == 10.5);
    assert(sum({ v: 1, next: [], f: n => n + 1 }) == 1);
    const s: S = { v: 1, inner: [{ w: 2 }, { w: 3.5 }] };
    assert(typeof s != "number" && s.v == 1 && s.inner[1].w == 3.5);
    const t: O = { v: 1, next: [2, { v: 3, next: [] }] };
    assert(typeof t != "number" && t.next.length == 2);
    const q: string | P | number[] = { v: 7, next: [{ v: 1, next: [] }] };
    if (typeof q != "string" && !Array.isArray(q)) assert(q.v == 7 && q.next.length == 1);
    print("done.");
}

main();

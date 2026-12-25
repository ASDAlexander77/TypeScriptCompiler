// An array spread into an array literal, or pushed (`[...a]`, `[x, ...a, ...b]`, `c.push(...a)`): the room for its
// elements is made once and they are stored in it (#2479). They were pushed one by one into a block grown by doubling.
// Not under -mm=own, where the spread stays the pushes its inference knows (00spread.ts and the own tests cover it).
class P { constructor(public n: number) {} }
function sum(a: number[]) { let s = 0; for (const v of a) s += v; return s; }
function copied(a: number[]): number[] { return [...a]; }
function withEnds(a: string[]): string[] { return ["<", ...a, ">"]; }

function main() {
    const a: number[] = [];
    for (let i = 0; i < 1000; i++) a.push(i);
    const b = [...a];
    assert(b.length == 1000 && b[0] == 0 && b[999] == 999 && sum(b) == 499500);
    // a copy: neither changes with the other, and it grows as any array does
    b[0] = 5;
    b.push(7);
    assert(a[0] == 0 && a.length == 1000 && b.length == 1001 && b[1000] == 7);
    b.pop();

    const c = [-1, ...a, -2, ...b, -3];
    assert(c.length == 2003 && c[0] == -1 && c[1] == 0 && c[1001] == -2 && c[1002] == 5 && c[2002] == -3);

    // nothing spread: an empty array that still grows
    const e: number[] = [];
    const d = [...e, ...e];
    assert(d.length == 0);
    d.push(1);
    assert(d.length == 1 && d[0] == 1);
    assert(copied(e).length == 0 && copied(a)[999] == 999);

    // strings and objects: each still held by both arrays
    const s = ["a" + a.length, "b", "c" + 1];
    const s2 = [...s, ...s];
    assert(s2.length == 6 && s2[0] == "a1000" && s2[3] == "a1000" && s2[5] == "c1");
    s2.push("z");
    assert(s2[6] == "z" && s.length == 3 && s[0] == "a1000");
    const ends = withEnds(s);
    assert(ends.length == 5 && ends[0] == "<" && ends[1] == "a1000" && ends[4] == ">");
    const ps = [new P(1), new P(2)];
    const ps2 = [...ps, new P(3)];
    assert(ps2.length == 3 && ps2[0].n == 1 && ps2[2].n == 3 && ps2[1] == ps[1]);

    // elements of another type are converted as they are stored
    const ints: int[] = [1, 2, 3];
    const nums: number[] = [...ints, 4.5];
    assert(nums.length == 4 && nums[2] == 3 && nums[3] == 4.5);
    const u: (number | string)[] = [...ints, ...s];
    assert(u.length == 6 && u[0] == 1 && u[5] == "c1");

    // arrays of arrays
    const t = [a, b];
    const t2 = [...t, c];
    assert(t2.length == 3 && t2[1][0] == 5 && t2[2].length == 2003);

    // pushed: after what the array has, and an array pushed into itself
    a.push(...b);
    assert(a.length == 2000 && a[999] == 999 && a[1000] == 5 && a[1999] == 999);
    a.push(...a);
    assert(a.length == 4000 && a[2000] == 0 && a[3000] == 5 && a[3999] == 999);

    // made again and again from itself
    let grown: number[] = [];
    for (let i = 0; i < 50; i++) grown = [...grown, i];
    assert(grown.length == 50 && grown[0] == 0 && grown[49] == 49);
    const nested = [...[...[1, 2, 3]], ...[7, 8]];
    assert(nested.length == 5 && nested[2] == 3 && nested[4] == 8);

    print("done.");
}
main();

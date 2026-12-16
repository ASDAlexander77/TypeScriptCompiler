// #1545: pop and shift are `T | undefined`, undefined of an empty array, as in TypeScript
class Point { constructor(public x: number) {} }

function last<T>(a: T[]): T | undefined { return a.pop(); }

function first<T>(a: T[]): T { return a.shift()!; }

function main() {
    const n: number[] = [1.5, 0, 3];
    let sum: number = 0;
    let count = 0;
    let v = n.pop();
    while (v !== undefined) {
        sum += v;
        count++;
        v = n.pop();
    }

    assert(sum == 4.5 && count == 3, "a 0 is no end");
    assert(n.pop() === undefined && n.shift() === undefined && n.length == 0, "an empty array");
    n.push(8);
    assert(n.shift() === 8 && n.length == 0, "filled again");

    const s: string[] = ["", "b"];
    let lengths = 0;
    let t: string | undefined;
    while ((t = s.shift()) !== undefined) {
        lengths += t.length + 10;
    }

    assert(lengths == 21, "an empty string is no end");
    assert((s.pop() ?? "none") == "none", "a default");

    const b: boolean[] = [false];
    assert(b.pop() === false && b.pop() === undefined, "a false is no undefined");

    const p: Point[] = [new Point(1), new Point(2)];
    assert(p.pop()!.x == 2 && p.shift()?.x == 1 && p.shift()?.x === undefined && p.pop() === undefined, "objects");

    const mixed: (number | string)[] = [1, "x"];
    assert(mixed.pop() === "x" && mixed.pop() === 1 && mixed.pop() === undefined, "a union");

    const pairs: [string, number][] = [["a", 1]];
    const [k, w] = pairs.shift()!;
    assert(k == "a" && w == 1 && pairs.shift() === undefined, "tuples");

    const anything: any[] = [1];
    assert(anything.pop() === 1 && anything.pop() === undefined, "an any");

    // used where a T is asked for, with no `!`: taken as one, as any other `T | undefined` is
    const more: number[] = [4, 5];
    const one: number = more.pop();
    assert(one + more.pop() == 9, "a number");

    assert(last([1, 2]) == 2 && last<number>([]) === undefined && first(["q"]) == "q", "a generic function");
    print("done.");
}

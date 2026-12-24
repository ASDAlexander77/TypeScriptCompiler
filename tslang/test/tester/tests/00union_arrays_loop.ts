// for...of over a union of arrays, whose elements may be objects (#2433); an object of a union is no number (#2434)
type Obj = { a: number };
class Box { v = 3; }

function rows(k: number): number[][] | number[] {
    if (k == 0) return [1, 2];
    const nested: number[][] = [[1], [2, 3]];
    return nested;
}

function boxes(k: number): Box[] | string[] | undefined {
    if (k == 0) return ["a", "b"];
    if (k == 1) { const all: Box[] = [new Box(), new Box()]; return all; }
    return undefined;
}

function total(k: number): number {
    let sum = 0;
    const all = rows(k);
    for (const row of all) {
        if (typeof row == "number") sum += row;
        else for (const n of row) sum += n * 10;
    }

    return sum;
}

function countBoxes(k: number): number {
    let count = 0;
    const all = boxes(k);
    if (all) {
        for (const item of all) {
            if (typeof item == "string") { count++; continue; }
            count += item.v;
        }
    }

    return count;
}

function totalOf<T>(all: T): number {
    let count = 0;
    if (typeof all == "array") for (const item of all) count++;
    return count;
}

function pick(k: number): number | number[] | Obj | Box {
    if (k == 0) return 5;
    if (k == 1) { const o: Obj = { a: 1 }; return o; }
    if (k == 2) { const a: number[] = [1]; return a; }
    return new Box();
}

function noNumber(k: number): boolean {
    try { const u = pick(k); print(u as number); } catch (e) { return true; }
    return false;
}

function numberOrObject(k: number): number | Obj {
    if (k == 0) return 7;
    const o: Obj = { a: 1 };
    return o;
}

function main() {
    assert(total(0) == 3, "numbers");
    assert(total(1) == 60, "arrays of numbers");
    assert(countBoxes(0) == 2, "strings");
    assert(countBoxes(1) == 6, "objects");
    assert(countBoxes(2) == 0, "none");
    assert(totalOf<number[][] | number[]>(rows(1)) == 2, "in a generic function");

    const five = pick(0);
    assert((five as number) == 5, "a number");
    assert((pick(0) as number) + 1 == 6, "...asked of a call's result");
    assert(noNumber(1) && noNumber(2) && noNumber(3), "an object, an array, a class are no number");
    assert((numberOrObject(0) as number) == 7, "a number beside one object type");
    let thrown = false;
    try { const u = numberOrObject(1); print(u as number); } catch (e) { thrown = true; }
    assert(thrown, "...which is no number");
    print("done.");
}

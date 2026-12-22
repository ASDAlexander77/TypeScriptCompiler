// #2092: `c ? null : 1`, a `1 | null`, is given to a `number | null` as what it holds: it was cast to a number, which
// a null is not ("Can't cast from union type")

function yes(): boolean { return true; }
function no(): boolean { return false; }

function show(v: number | null): string { return v === null ? "null" : `${v}`; }
function pick(c: boolean): number | null { return c ? null : 1; }

class Box { n: number | null = 7; }

function main() {
    const a: number | null = yes() ? null : 1;
    const b: number | null = no() ? null : 1;
    assert(show(a) == "null", "null");
    assert(show(b) == "1", "1");
    assert((a ?? 9) == 9, "?? of null");
    assert((b ?? 9) == 1, "?? of 1");

    let z: number | null = 3;
    z = yes() ? null : 1.5;
    assert(z === null, "assigned null");
    z = no() ? null : 1.5;
    assert(z === 1.5, "assigned 1.5");

    assert(show(yes() ? null : 1) == "null", "argument null");
    assert(show(no() ? null : 1) == "1", "argument 1");
    assert(show(yes() ? 2 : null) == "2", "null last");
    assert(show(pick(true)) == "null" && show(pick(false)) == "1", "returned");

    const box = new Box();
    box.n = yes() ? null : 1;
    assert(box.n === null, "field null");
    box.n = no() ? null : 1;
    assert(box.n === 1, "field 1");

    const three: number | string | null = yes() ? null : no() ? 1 : "s";
    assert(three === null, "three null");
    const threeText: number | string | null = no() ? null : no() ? 1 : "s";
    assert(threeText === "s", "three s");

    const items: (number | null)[] = [yes() ? null : 1, no() ? null : 2];
    assert(items[0] === null && items[1] === 2, "elements");

    print("done.");
}

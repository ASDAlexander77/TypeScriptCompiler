// An interface's optional member set to undefined, of an object literal as of a class (#1649), and who has the member
interface Item { id: number; n?: number; b?: boolean; s?: string; a?: number[] }
interface Task extends Item { z?: boolean }

class Made {
    id: number = 1;
    n?: number = 4;
    b?: boolean = true;
    s?: string = "q";
    a?: number[] = [1];
}

function clear(u: Item) {
    u.n = undefined;
    u.b = undefined;
    u.s = undefined;
    u.a = undefined;
    assert(u.n === undefined && u.b === undefined && u.s === undefined && u.a === undefined);
    assert((u.n ?? 7) == 7 && (u.s ?? "none") == "none");
}

function refill(u: Item) {
    u.n = 0;
    u.b = false;
    u.s = "";
    u.a = [1, 2];
    assert(u.n === 0 && u.b === false && u.s === "" && u.a!.length == 2);
}

function has(u: Item) {
    return "n" in u;
}

// a type parameter given by an optional member is the member's type, not it or undefined
interface Options<S> { state?: S; view?: (s: S) => S }
function run<S>(o: Options<S>, or: S): S {
    return o.view!(o.state ?? or);
}

function main() {
    const ran = run({ state: 100, view: s => s + 1 }, 5);
    assert(ran == 101);

    for (let i = 0; i < 3; i++) {
        const u: Item = { id: 1, n: 4, b: true, s: "q" + i, a: [i] };
        assert(u.n == 4 && u.b && u.s == "q" + i && u.a!.length == 1);
        clear(u);
        refill(u);
        clear(u);
    }

    clear(new Made());
    const typed: { id: number, n?: number, b?: boolean, s?: string, a?: number[] } = { id: 1, n: 5 };
    clear(typed);
    refill(typed);

    // a member of an interface it extends
    const t: Task = { id: 1, n: 2, z: true };
    t.n = undefined;
    t.z = undefined;
    assert(t.id == 1 && t.n === undefined && t.z === undefined);

    // one the object was made without: nothing to do
    const without: Item = { id: 2 };
    without.n = undefined;
    without.s = undefined;
    assert(without.n === undefined && without.s === undefined);

    assert(has({ id: 1, n: 0 }) && !has({ id: 1 }) && "id" in without && !("s" in without));
    print("done.");
}

main();

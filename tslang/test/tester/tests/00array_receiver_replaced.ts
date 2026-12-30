// `a.push(f())` where `f` gives `a` another array: the item goes into the array read before the call (#2731)
const expected = [
    "push 7 8",
    "old 1 2 3 4",
    "unshift 7 8",
    "old 5 7 8",
    "splice 7 8",
    "old 6 7 3",
    "removed 1 2",
    "through 7 8",
    "old 7 8 2 2",
    "same 1 2 20",
    "empty 2 20",
    "nested 3 30 2",
    "none 1 2",
    "2 new",
    "field 2 3 20",
    "virtual 1 2",
    "captured 20 21",
    "old 1 2",
    "closure 20 21",
    "old 20 21 3",
    "written 30",
    "old 1 4",
    "caught",
    "thrown 0",
    "old 1 2",
    "loop 0 0",
    "loop 7 8",
    "loop 2 2",
];
let line = 0;
function note(s: string) { if (line >= expected.length || s != expected[line]) print("got", s, "wanted", line < expected.length ? expected[line] : "nothing"); assert(line < expected.length && s == expected[line], "as Node"); line++; }
let numbers: number[] = [1, 2, 3];
let before: number[] = [];
let texts: string[] = ["a"];
let none: number[] = [];

function replace(x: number): number { before = numbers; numbers = [7, 8]; return x; }
function replaceTexts(x: string): string { texts = ["new", "ones"]; return x + "!"; }
function add(x: number): number { numbers.push(x); return x * 10; }
function through(x: number): number { return replace(x) + 1; }
function plain(x: number): number { return x; }
function fails(): number { numbers = [0]; throw 1; }

class Item { name: string; constructor(name: string) { this.name = name; } }
class Holder {
    items: Item[] = [new Item("first")];
    list: number[] = [1];
    replaceList(x: number): number { this.list = [5, 6]; return x; }
    make(x: number): number { return x; }
    fresh(): Item { const old = this.items; this.items = []; return new Item("n" + `${old.length}`); }
    go() { this.list.push(this.replaceList(3)); return this.list.length; }
    keep() { this.list.push(this.make(4)); return this.list.length; }
    objects(): number { const old = this.items; this.items.push(this.fresh()); return old.length * 10 + this.items.length; }
}
class Other extends Holder { make(x: number): number { this.list = [9]; return x; } }

function show(tag: string, values: number[]) { let s = tag; for (const v of values) s += ` ${v}`; note(s); }


function main() {
    numbers.push(replace(4)); show("push", numbers); show("old", before);
    numbers.unshift(replace(5)); show("unshift", numbers); show("old", before);
    numbers = [1, 2, 3]; const removed = numbers.splice(0, 2, replace(6), 7); show("splice", numbers); show("old", before); show("removed", removed);
    numbers.push(through(1), plain(2)); show("through", numbers); show("old", before);

    // the call pushes into the same array, not another
    numbers = [1]; numbers.push(add(2)); show("same", numbers);
    numbers = []; numbers.push(add(2)); show("empty", numbers);
    numbers = []; numbers.push(numbers.push(add(3))); show("nested", numbers);
    none.push(plain(1)); none.push(none.length ? plain(2) : 0); show("none", none);

    texts.push(replaceTexts("x")); note(`${texts.length} ${texts[0]}`);

    const h = new Holder(); note(`field ${h.go()} ${h.keep()} ${h.objects()}`);
    const o: Holder = new Other(); const list = o.list; note(`virtual ${o.keep()} ${list.length}`);

    let local = [1]; const first = local;
    const set = (x: number) => { local = [20, 21]; return x; };
    local.push(set(2)); show("captured", local); show("old", first);
    const inside = () => { local.push(set(3)); }; const second = local; inside(); show("closure", local); show("old", second);
    let here = [1]; const was = here; here.push((here = [30], 4)); show("written", here); show("old", was);

    numbers = [1, 2]; const kept = numbers;
    try { numbers.push(fails()); } catch (e) { note("caught"); } show("thrown", numbers); show("old", kept);
    for (let i = 0; i < 3; i++) { numbers = [i]; numbers.push(i % 2 ? replace(i) : plain(i)); show("loop", numbers); }
    assert(line == expected.length, "every line");
    print("done.");
}

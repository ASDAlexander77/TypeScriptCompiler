// a method that gives its object's field, reached through a base's or an interface's slot that converts it: the field's
// object stays the field's (#3093); each result made anew is freed once
class Named { text: string; constructor(i: number) { this.text = "n" + i; } }

class Base {
    find(): Named | null { return null; }
    word(): string | undefined { return undefined; }
    list(): number[] | null { return null; }
    made(i: number): string | null { return null; }
    join(k: number, o?: string): string { return ""; }
}
class Store extends Base {
    kept: Named; name: string; items = [1.5, 2];
    constructor(i: number) { super(); this.kept = new Named(i); this.name = "name" + i; }
    find() { return this.kept; }
    word() { return this.name; }
    list() { return this.items; }
    made(i: number) { return "made" + i; }
    join(k: number) { return this.name; }
}
class Joined extends Store {
    made(i: number, o = "z") { return o + i; }
}

interface Source { find(): Named | null; word(): string | undefined; }
class Shelf implements Source {
    kept: Named; name: string;
    constructor(i: number) { this.kept = new Named(i); this.name = "shelf" + i; }
    find() { return this.kept; }
    word() { return this.name; }
}
interface Texted { text: string; }
interface Giver { give(): Texted; }
class Gives implements Giver {
    kept: Named;
    constructor(i: number) { this.kept = new Named(i); }
    give() { return this.kept; }
}

function ofBase(b: Base, i: number) {
    const found = b.find();
    const word = b.word();
    const list = b.list();
    const made = b.made(i % 10);
    return (found === null ? 0 : found.text.length) + (word === undefined ? 0 : word.length) + (list === null ? 0 : list.length)
        + (made === null ? 0 : made.length) + b.join(1, "x").length;
}
function ofSource(s: Source) {
    const found = s.find();
    const word = s.word();
    return (found === null ? 0 : found.text.length) + (word === undefined ? 0 : word.length);
}
function ofGiver(g: Giver) { return g.give().text.length; }

function main() {
    const bases: Base[] = [new Base(), new Store(1), new Joined(2)];
    const shelf = new Shelf(3);
    const gives = new Gives(4);
    let sum = 0;
    for (let i = 0; i < 3000; i++) {
        sum += ofBase(bases[i % 3], i) + ofSource(shelf) + ofGiver(gives);
    }

    print(sum);
    assert(sum == 65000);
    print("done.");
}
main();

// -mm=rc: a value read out of a field or an element, used after a call that gives the place a new value (#2492):
// `o.name + o.change()`. The store freed the block the value was, and the `+` read freed memory. The function holds
// what it read until its last use.
class Child { constructor(public name: string) {} }
class Named {
    name: string = "";
    items: string[] = [];
    child: Child = new Child("");
    junk: string[] = [];
    churn(k: number): void {
        // the freed block is given out again
        for (let i = 0; i < 64; i++) this.junk.push("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz" + (k + i));
    }
    change(k: number): string { this.name = "changed"; this.churn(k); return "!"; }
    changeItem(k: number): string { this.items[0] = "changed"; this.churn(k); return "!"; }
    changeChild(k: number): string { this.child = new Child("changed"); this.churn(k); return "!"; }
}

const OLD = "the old value of the field, 49 characters long 0";
function two(a: string, b: string): string { return a + b; }
function nameOf(c: Child, b: string): string { return c.name + b; }

function main() {
    const o = new Named();
    let bad = 0;
    for (let k = 0; k < 20; k++) {
        const want = OLD + k + "!";
        o.name = OLD + k;
        if (o.name + o.change(k) != want) { bad |= 1; }
        o.name = OLD + k;
        if (two(o.name, o.change(k)) != want) { bad |= 2; }
        o.name = OLD + k;
        if (`${o.name}${o.change(k)}` != want) { bad |= 4; }
        o.name = OLD + k;
        const pair = [o.name, o.change(k)];
        if (pair[0] + pair[1] != want) { bad |= 8; }
        o.items = [OLD + k];
        if (o.items[0] + o.changeItem(k) != want) { bad |= 16; }
        o.child = new Child(OLD + k);
        if (o.child.name + o.changeChild(k) != want) { bad |= 32; }
        o.child = new Child(OLD + k);
        if (nameOf(o.child, o.changeChild(k)) != want) { bad |= 64; }
        o.name = OLD + k;
        if ((o.name == o.change(k)) || o.name != "changed") { bad |= 128; }
        o.name = OLD + k;
        let s = "";
        s += o.name + o.change(k);
        if (s != want) { bad |= 256; }
        o.name = OLD + k;
        const t = { a: o.name, b: o.change(k) };
        if (t.a + t.b != want) { bad |= 512; }
        o.name = OLD + k;
        if ((k >= 0 ? o.name : "") + o.change(k) != want) { bad |= 1024; }
    }
    if (bad != 0) print("bad", bad);
    assert(bad == 0, "a value read before a call that assigns its place");
    print("done.");
}

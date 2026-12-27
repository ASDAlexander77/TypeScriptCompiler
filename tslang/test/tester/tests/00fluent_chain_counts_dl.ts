// A method that gives back `this`, called in a chain (#2567): under rc each call counted the object up for its
// caller, who counted it down again - for a receiver that something else holds all the while (a parameter, a
// field, a global) the pairs go.
class Acc {
    private _v: number = 0;
    get value(): number { return this._v; }
    add(x: number): Acc { this._v += x; return this; }
    twice(): Acc { return this.add(this._v); }
}

class Holder {
    acc = new Acc();
    name = "h";
    // lets go of the object the chain is on
    swap(): Acc { const old = this.acc; this.acc = new Acc(); return old; }
}

let shared = new Acc();

export function chain(a: Acc, n: int): number {
    for (let r = 0; r < n; r++) a.add(1).add(2).add(-1);
    return a.value;
}

export function chainOfGlobal(n: int): number {
    for (let r = 0; r < n; r++) shared.add(1).add(2).add(-1);
    return shared.value;
}

export function chainOfField(h: Holder, n: int): number {
    for (let r = 0; r < n; r++) h.acc.add(1).twice().add(-1);
    return h.acc.value;
}

function same(s: string): string { return s; }

export function texts(s: string, n: int): number {
    let c: number = 0;
    for (let r = 0; r < n; r++) c += same(same(same(s))).length;
    return c;
}

// what is made in the chain has no other holder: its counts are what frees it
function made(n: int): number {
    let c: number = 0;
    for (let r = 0; r < n; r++) c += new Acc().add(r).add(1).value + same(same("r" + r)).length;
    return c;
}

// the object is let go of in the middle of the chain
function swapped(h: Holder, n: int): number {
    let c: number = 0;
    for (let r = 0; r < n; r++) c += h.swap().add(r).add(1).value;
    return c;
}

function kept(a: Acc): Acc[] {
    const list: Acc[] = [];
    for (let r = 0; r < 3; r++) list.push(a.add(1).add(1));
    return list;
}

function main() {
    const a = new Acc();
    assert(chain(a, 1000) == 2000 && chain(a, 0) == 2000, "a parameter");
    assert(chainOfGlobal(1000) == 2000, "a global");
    const h = new Holder();
    assert(chainOfField(h, 10) == 1023 && h.name == "h", "a field");
    assert(texts("abc", 100) == 300, "texts");
    assert(made(100) == 4950 + 100 + 190 + 100, "made in the chain");
    assert(swapped(h, 100) == 4950 + 100 + 1023, "let go of in the chain");
    const list = kept(a);
    assert(list.length == 3 && list[0] == a && list[2].value == 2006, "kept");
    shared = new Acc();
    assert(chainOfGlobal(5) == 10, "another global");
    print("done.");
}

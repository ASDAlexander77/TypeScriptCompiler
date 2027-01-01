// An element of an untyped table of numbers given to a list that is a field of something declared further down (#3030)
const FRACTIONS = [2.0, 0.5];
const WHOLE = [2, 5];
const NESTED = [[2, 5], [0.5, 7]];

class A {
    list: number[] = [];
    maybe?: number[] = [];
    add() { this.list.unshift(NESTED[1][0]); return this; }
}

function same(name: string, list: number[], expected: string) {
    let text = "";
    for (const v of list) text += v + "|";
    if (text != expected) { print("got", name, text); throw "failed"; }
}

const a = new A();
for (let i = 0; i < 2; i++) a.list.push(FRACTIONS[i]);
a.list.push(WHOLE[1]);
a.add();
same("field", a.list, "0.5|2|0.5|5|");

a.maybe!.push(WHOLE[0]);
same("optional field", a.maybe!, "2|");

const o = { list: [1.5], inner: { list: [0.25] } };
o.list.push(WHOLE[1]);
o.inner.list.push(FRACTIONS[1]);
same("literal", o.list, "1.5|5|");
same("literal in a literal", o.inner.list, "0.25|0.5|");

function inFunction() {
    const table = [2, 5];
    const b = new A();
    b.list.push(table[1]);
    same("in a function", b.list, "5|");
}

inFunction();
print("done.");

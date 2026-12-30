// A file's own `const` object given as an interface is the same object under every model (#2790): under -mm=own a
// function that took it by an interface was given a copy, and what it wrote was lost
interface Named { k: string; w: number }

let seen = 0;
const plain = { k: "a" + seen, w: 3.5 };
const withMethod = { w: 1.5, up() { this.w++; } };

function writeTo(s: Named) {
    s.w = 8;
}

interface HasW { w: number }

function addTo(s: HasW) {
    s.w += 1;
}

interface Up { w: number; up(): void }

function callUp(s: Up) {
    s.up();
    s.w += 10;
}

function churn() {
    for (let i = 0; i < 200; i++) {
        const other = { k: "zz" + i, w: i };
        seen += other.w;
    }
}

writeTo(plain);
assert(plain.w == 8, "written through a parameter");

function inside() {
    writeTo(plain);
    addTo(plain);
}

plain.w = 0;
inside();
assert(plain.w == 9, "written from a function");

// a function that writes the constant's own field too
function both() {
    const other: Named = plain;
    plain.w = 2;
    assert(other.w == 2, "read by the other name in a function");
    other.w = 3;
    assert(plain.w == 3, "written by the other name in a function");
    writeTo(plain);
}

both();
assert(plain.w == 8, "both ways");

callUp(withMethod);
assert(withMethod.w == 12.5, "a method and a field");

class Writer {
    write(s: Named) {
        s.w = 20;
    }
}

new Writer().write(plain);
assert(plain.w == 20, "written by a method");

// another name of it
const same: Named = plain;
plain.w = 5;
assert(same.w == 5, "read by the other name");
same.w = 6;
assert(plain.w == 6, "written by the other name");

// held for a while and let go: the object stays
let held: Named | null = null;
held = plain;
held = null;
churn();
assert(plain.k == "a0" && plain.w == 6, "let go by a variable");

let another: Named = { k: "q" + seen, w: 1 };
another = plain;
another = { k: "r" + seen, w: 2 };
churn();
assert(plain.k == "a0" && plain.w == 6 && another.w == 2, "replaced in a variable");

let list: Named[] = [];
list.push(plain);
list = [];
churn();
assert(plain.k == "a0" && plain.w == 6, "let go by an array");

class Holder {
    t: Named | null = null;
}

const holder = new Holder();
holder.t = plain;
holder.t = null;
churn();
assert(plain.k == "a0" && plain.w == 6, "let go by a field");

// a call in a literal
const results = { r: (writeTo(plain), plain.w), a: [1, 2] };
assert(results.r == 8, "a call in a literal");

print("done.");

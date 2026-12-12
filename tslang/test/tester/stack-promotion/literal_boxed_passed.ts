// An object literal with a method, passed to a parameter of an object type: the call is given a copy of its
// fields, read through a reference to the box's own storage - a view of the box, not a conversion. Only read
// there, it goes on the stack.
function use(o: { x: number; y: number; len(): number }) {
    return o.x + o.y;
}

function sum(n: number) {
    let t: number = 0;
    for (let i = 0; i < n; i++) {
        const o = { x: i as number, y: i + 1, len(): number { return this.x + this.y; } };
        t += use(o);
    }
    return t;
}

function main() {
    assert(sum(100) == 10000);
    print("done.");
}

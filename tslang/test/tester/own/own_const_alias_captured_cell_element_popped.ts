// -mm=own (#1427): an element read through an alias of a captured local, the local's array then popped in place: the
// element is counted (it may be released there), as when read from the local itself
class B { v: number; constructor(v: number) { this.v = v; } }
function call(f: () => void) { f(); }
function churn(): number { let t: number = 0; for (let i = 0; i < 100; i++) { const c = new B(i); t += c.v; } return t; }
function main() {
    const bs: B[] = [new B(1), new B(2), new B(3)];
    const s = bs;
    const b = s[2];
    bs.pop();
    churn();
    print(b.v, s.length);
    call(() => print(bs.length));
    assert(b.v == 3);
    print("done.");
}

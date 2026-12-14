// -mm=own (#1427): an element read through an alias of a captured local, which a closure then empties in place: refused
class B { v: number; constructor(v: number) { this.v = v; } }
function call(f: () => void) { f(); }
function main() {
    const bs: B[] = [new B(1), new B(2), new B(3)];
    const s = bs;
    const b = s[0];
    call(() => { bs.pop(); bs.pop(); bs.pop(); });
    print(b.v, s.length);
}

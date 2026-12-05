// TSLANG 235 under -mm=own: walks down a linked list - a cursor that starts from a `const` holding the head, one
// that steps through a call lending its argument back (`const e = nn(p); p = e.next`), and a `let` given one of two
// consts. Each runs as under gc and rc; nodes are made at run time.
class L {
    i: int;
    next: L | null = null;
    constructor(i: int) { this.i = i; }
}

function nn(n: L | null): L { return n!; }

function walkParam(a: L): int {
    let p: L | null = a;
    let s: int = 0;
    while (p !== null) {
        const e = nn(p);
        s += e.i;
        p = e.next;
    }
    return s;
}

let G: int = 1;

function main() {
    const argc: int = G;
    const a = new L(argc - 1);
    const b = new L(argc);
    b.next = new L(argc + 1);
    a.next = b;

    let s: int = 0;
    for (let q: L | null = a; q; q = q.next) s += q.i;

    let p: L | null = a;
    let steps: int = 0;
    while (p !== null) {
        let n: int = 1;
        while (n > 0 || p !== null) {
            const e = nn(p);
            p = e.next;
            n--;
            if (p === null) {
                break;
            }
        }
        steps++;
        if (steps > 10) {
            break;
        }
    }

    const c = new L(7);
    let r: L = a;
    if (argc > 5) r = c;

    print(s, steps, walkParam(a), r.i, c.i);
    assert(s == 3 * argc && steps == 1 && walkParam(a) == s && r.i == argc - 1 && c.i == 7);
    print("done.");
}

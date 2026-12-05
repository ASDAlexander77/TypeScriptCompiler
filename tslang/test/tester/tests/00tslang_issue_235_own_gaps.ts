// TSLANG 235 under -mm=own, the borrow-inference gaps: walks own refused though nothing is freed.
// - a `let` never assigned that borrows a field, given to a call lending it back inside a loop (`let c = this.head;
//   while (..) { const e = nn(c); .. }`): a `const` with a slot;
// - a copy of a walking local that the loop condition did not narrow (`while (p) { const e = p; p = e.next; }`,
//   `const e = p!` under `n > 0 || p !== null`): it borrows what the walk borrows;
// - a `let` given a lending call's result of a walking local, and stepped (`let z = nn(c); z = z!.next`).
// Each runs as under gc and rc; nodes are made at run time.
class L {
    i: int;
    next: L | null = null;
    constructor(i: int) { this.i = i; }
}

function nn(n: L | null): L { return n!; }

class H {
    head: L | null = null;

    sumHead(times: int): int {
        let c = this.head;
        let s: int = 0;
        while (times > 0) {
            const e = nn(c);
            s += e.i;
            times--;
        }
        return s;
    }

    secondIsLast(): boolean {
        let c = this.head;
        c = c!.next;
        const e = nn(c);
        let z: L | null = e;
        z = z!.next;
        return z === null;
    }
}

function walkTruthy(a: L): int {
    let s: int = 0;
    let p: L | null = a;
    while (p) {
        const e = p;
        p = e.next;
        s += e.i;
    }
    return s;
}

function walkCounted(a: L): int {
    let s: int = 0;
    let p: L | null = a;
    let n: int = 1;
    while (n > 0 || p !== null) {
        const e = p!;
        p = e.next;
        n--;
        s += e.i;
    }
    return s;
}

function walkNested(a: L): int {
    let p: L | null = a;
    let steps: int = 0;
    while (p !== null) {
        let n: int = 1;
        while (n > 0 || p !== null) {
            const e = p!;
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
    return steps;
}

let G: int = 1;

function main() {
    const h = new H();
    h.head = new L(G);
    h.head!.next = new L(G + 1);

    const a = new L(G - 1);
    a.next = new L(G);
    a.next!.next = new L(G + 1);

    const r1 = h.sumHead(3);
    const r2 = h.secondIsLast();
    const r3 = walkTruthy(a);
    const r4 = walkCounted(a);
    const r5 = walkNested(a);
    print(r1, r2, r3, r4, r5);
    assert(r1 == 3 && r2 && r3 == 3 && r4 == 3 && r5 == 1);
    print("done.");
}

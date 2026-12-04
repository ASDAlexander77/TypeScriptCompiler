// TSLANG 235: a variable a test narrowed before a loop, written in the loop. The narrowed name was the value the test
// read, once: the loop's condition and its next turns read that value again, not what the loop stored (`p = p.next`
// never moved on; a linked-list merge sort pointed its links back at themselves and hung). In the loop and after it,
// the name is the variable again.

class L {
    i: int;
    next: L | null = null;
    constructor(i: int) { this.i = i; }
}

function nn(n: L | null): L { return n!; }

function list3(): L {
    const a = new L(0);
    const b = new L(1);
    const c = new L(2);
    a.next = b;
    b.next = c;
    return a;
}

// narrowed by an `if`; read in the condition, on the second turn and after the loop
function afterIf(): string {
    let p: L | null = list3();
    let s = "";
    if (p !== null) {
        let n: int = 0;
        while (n < 2) { s += `${p!.i} `; p = p!.next; n++; }
        s += `after ${p === null ? -1 : nn(p).i}`;
    }

    return s;
}

// an early return narrows; `do`, `for` (condition and incrementor) and `for...of`
function afterReturn(head: L | null): string {
    let p: L | null = head;
    if (p === null) {
        return "none";
    }

    let s = "";
    do { s += `${p!.i}`; p = p!.next; } while (p !== null);
    s += "|";

    p = head;
    for (; p !== null; p = p.next) { s += `${p.i}`; }
    s += "|";

    p = head;
    const xs: int[] = [1, 2];
    for (const x of xs) { s += `${nn(p).i}`; p = nn(p).next; }
    s += `|${nn(p).i}`;
    return s;
}

// the narrowing of an enclosing loop's condition, read by an inner loop that writes the variable
function innerLoop(): int {
    let p: L | null = list3();
    let steps: int = 0;
    while (p !== null) {
        let n: int = 1;
        while (n > 0 || p !== null) {
            const e = nn(p);
            p = e.next;
            n--;
            if (p === null) { break; }
        }

        steps++;
        if (steps > 10) { break; }
    }

    return steps;
}

// the merge sort of three.js's earcut z-order pass (the program the issue was found in)
class ZN {
    i: int;
    z: int;
    prevZ: ZN | null = null;
    nextZ: ZN | null = null;
    constructor(i: int, z: int) { this.i = i; this.z = z; }
}

function zn(n: ZN | null): ZN { return n!; }

function sortLinked(listIn: ZN) {
    let list: ZN | null = listIn;
    let numMerges: int = 0;
    let inSize: int = 1;
    do {
        let p: ZN | null = list;
        list = null;
        let tail: ZN | null = null;
        numMerges = 0;
        while (p !== null) {
            numMerges++;
            let q: ZN | null = p;
            let pSize: int = 0;
            for (let i: int = 0; i < inSize; i++) {
                pSize++;
                q = zn(q).nextZ;
                if (q === null) { break; }
            }

            let qSize: int = inSize;
            while (pSize > 0 || (qSize > 0 && q !== null)) {
                let e: ZN = zn(p);
                let takeP = false;
                if (pSize != 0) {
                    if (qSize == 0 || q === null) { takeP = true; } else if (zn(p).z <= zn(q).z) { takeP = true; }
                }

                if (takeP) { e = zn(p); p = e.nextZ; pSize--; } else { e = zn(q); q = e.nextZ; qSize--; }
                if (tail !== null) { zn(tail).nextZ = e; } else { list = e; }
                e.prevZ = tail;
                tail = e;
            }

            p = q;
        }

        zn(tail).nextZ = null;
        inSize *= 2;
    } while (numMerges > 1);
}

function mergeSort(): string {
    const zs: int[] = [5, 3, 9, 1, 7, 2];
    const nodes: ZN[] = [];
    for (let i = 0; i < zs.length; i++) { nodes.push(new ZN(i, zs[i])); }
    for (let i = 0; i + 1 < nodes.length; i++) { nodes[i].nextZ = nodes[i + 1]; nodes[i + 1].prevZ = nodes[i]; }
    sortLinked(nodes[0]);
    let s = "";
    for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const pz = n.prevZ;
        const nz = n.nextZ;
        s += `${n.i}:${pz === null ? -1 : zn(pz).i}/${nz === null ? -1 : zn(nz).i} `;
    }

    return s;
}

function main() {
    const a = afterIf();
    print(a);
    assert(a == "0 1 after 2");

    const r = afterReturn(list3());
    print(r);
    assert(r == "012|012|01|2");
    assert(afterReturn(null) == "none");

    const steps = innerLoop();
    print(steps);
    assert(steps == 1);

    const m = mergeSort();
    print(m);
    assert(m == "0:1/4 1:5/0 2:4/-1 3:-1/5 4:0/2 5:3/1 ");

    print("done.");
}

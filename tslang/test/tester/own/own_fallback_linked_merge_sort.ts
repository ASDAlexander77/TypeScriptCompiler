// -mm=own --own-fallback=count: earcut's z-order merge sort, a linked list with back-links sorted in place (#1201,
// TSLANG 235). Single ownership refuses it: `e = nn(p)` is a result `nn` lends, given to `e` again on each path and
// moved into `tail.nextZ`, and `tail` is declared `null`. With the flag each result `nn` lends to such a `let` is given
// a count right after the call, and `let tail = null` holds nothing, as a `let` declared without a value; the list is
// sorted as under gc.
class ZN {
    i: int;
    z: int;
    prevZ: ZN | null = null;
    nextZ: ZN | null = null;
    constructor(i: int, z: int) { this.i = i; this.z = z; }
}
function nn(n: ZN | null): ZN { return n!; }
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
                q = nn(q).nextZ;
                if (q === null) { break; }
            }
            let qSize: int = inSize;
            while (pSize > 0 || (qSize > 0 && q !== null)) {
                let e: ZN = nn(p);
                let takeP = false;
                if (pSize != 0) {
                    if (qSize == 0 || q === null) { takeP = true; } else if (nn(p).z <= nn(q).z) { takeP = true; }
                }
                if (takeP) { e = nn(p); p = e.nextZ; pSize--; } else { e = nn(q); q = e.nextZ; qSize--; }
                if (tail !== null) { nn(tail).nextZ = e; } else { list = e; }
                e.prevZ = tail;
                tail = e;
            }
            p = q;
        }
        nn(tail).nextZ = null;
        inSize *= 2;
    } while (numMerges > 1);
}
function order(nodes: ZN[]): string {
    let s = "";
    for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const pz = n.prevZ;
        const nz = n.nextZ;
        s += `${n.i}:${pz === null ? -1 : nn(pz).i}/${nz === null ? -1 : nn(nz).i} `;
    }

    return s;
}

function main() {
    for (let round = 0; round < 100; round++) {
        const zs: int[] = [5, 3, 9, 1, 7, 2];
        const nodes: ZN[] = [];
        for (let i = 0; i < zs.length; i++) {
            nodes.push(new ZN(i, zs[i]));
        }

        for (let i = 0; i + 1 < nodes.length; i++) {
            nodes[i].nextZ = nodes[i + 1];
            nodes[i + 1].prevZ = nodes[i];
        }

        sortLinked(nodes[0]);
        assert(order(nodes) == "0:1/4 1:5/0 2:4/-1 3:-1/5 4:0/2 5:3/1 ", "sorted");
        // (the back-links make a cycle: broken here, so each round's list is freed)
        for (let i = 0; i < nodes.length; i++) {
            nodes[i].nextZ = null;
            nodes[i].prevZ = null;
        }
    }

    print("done.");
}

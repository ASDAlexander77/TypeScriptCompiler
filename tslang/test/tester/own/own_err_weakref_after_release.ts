// -mm=own rejects (accepted by the deferred release from TSLANG 247 until USER RULING 2026-12-10 removed it; a
// count cannot hold it - the local reads it through the WeakRef, it owns nothing):
// a WeakRef's object, read through `deref()`, whose owner field is cleared before the read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class Node { v = 1; }
class Holder { w: WeakRef<Node> | null = null; n: Node | null = null; kept: Node | null = null; }
function f(): number { const h = new Holder(); const n = new Node(); h.w = new WeakRef(n); h.n = n; const p = h.w.deref(); h.n = null; churn(); return p ? p.v : 0; }
function main() { let t: number = 0; for (let i = 0; i < 1000; i++) t += f(); print(f(), t); }

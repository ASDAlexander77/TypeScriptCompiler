// rc and -mm=own (#1413): a call that throws before a stack object is made again in a loop (`reset`) gets no pad that
// gives back what the object holds - the last turn's, given back already where its scope ended - while one after it
// does. Checked by the sum (a double release frees the K the next turn reads) and by memory under rc.
class V { x: number; constructor(x: number) { this.x = x; } }
class K { v: V = new V(1); big: number[] = []; constructor() { for (let i = 0; i < 64; i++) this.big.push(i); } }
class H { k: K; constructor(k: K) { this.k = k; } }
@noinline function mkK(): K { return new K(); }
@noinline function thr(i: number): number { if (i % 2 == 0) throw new V(9); return 1; }
@noinline function thrSome(i: number): number { if (i % 4 == 1) throw new V(9); return 1; }
function churn() { const hold: K[] = []; for (let i = 0; i < 16; i++) { hold.push(new K()); } }
function throwsBeforeMadeAgain(n: number): number {
    let s = 0;
    for (let j = 0; j < 3; j++) {
        if (j == 2) thr(n);
        const h = new H(mkK());
        churn();
        s += h.k.v.x + h.k.big[j] + j;
        if (j == 1) thrSome(n);
    }
    return s;
}
function main() {
    let sum = 0;
    for (let n = 0; n < 2000; n++) {
        try { sum += throwsBeforeMadeAgain(n); } catch (e) { sum += 1; }
    }
    print(sum);
}

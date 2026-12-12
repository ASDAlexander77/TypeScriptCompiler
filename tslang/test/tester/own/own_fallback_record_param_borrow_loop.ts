// -mm=own --own-fallback=count (#1305, mm_fuzz 2342r): a literal assigned to a parameter in a loop, its field borrowing
// `p7.v` while `items: [p8.v]` reads the field of the literal of the turn before - whose `p7.v` the turn's `p7 = mk()`
// freed. The read's uses through the record were killed when `p7.v` was read again, so nothing saw it: the read of
// `p8.v` was counted after the free, and the program crashed. The record, kept in `p8`, is now reported (and counted, as
// rc's record holding its fields) for as long as it is the one read; it prints 27 as gc does.
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
interface IY { v: V; items: V[]; }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
function f6(p7: N, p8: IY): number {
    let acc: number = 0;
    for (let j10 = 0; j10 < 3; j10++) {
        churn();
        p7 = mk(j10 + 5);
        p8 = { v: p7.v, items: [p8.v] };
        acc += p8.items[0].x;
    }
    return acc + p7.v.x;
}
function main() { print(f6(mk(5), { v: mv(9), items: [mv(2)] })); print("done."); }

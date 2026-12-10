// -mm=own rejects: `f` borrows the parameter `p`, which it captures, and runs after `p` is given to `keep`, which
// keeps it (and frees it when it assigns its own parameter). A local captured so was refused already; a parameter the
// function owns was taken for one its caller lends, and `f` read the freed node (mm_fuzz --classes 775138). With
// --own-fallback=count, `p` is held with a count until `use` returns, and `f` reads it alive.
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function keep(q: N): N { q = mk(5); return mk(1); }

function use(p: N): number {
    const f = (x: N): number => x.v.x + p.v.x;
    const r = keep(p);
    return f(r);
}

function main() {
    print(use(mk(2)));
}

// What is made for a literal, a push or a call, with no name, waits for the elements after it: where one of those throws, it is
// given back (#2693). Run by the address sanitizer too, under rc and own
class D { v = 1; t = "t" + 1; }
class K { a: string; b: string; constructor(a: string, b: string) { this.a = a; this.b = b; } }
type T = { x: string, y: string };
function mk(n: number): string { return "made" + n; }
function mo(): D { return new D(); }
function ms(n: number): string[] { return ["s" + n, "r" + n]; }
function bad(): string { if (n0 > 0) throw 1; return "b" + 1; }
function badd(): D { if (n0 > 0) throw 1; return new D(); }
function bads(): string[] { if (n0 > 0) throw 1; return ["q" + 1]; }
function two(a: string, b: string): number { return a.length + b.length; }
function rest(...a: string[]): number { return a.length; }
function lens(a: string[]): number { return a.length; }
function xl(a: T): number { return a.x.length; }
let n0 = 1;
function arr_() { const l = [mk(1), bad()]; print(l.length); }
function arr3_() { const l = [mk(1), mk(2), bad(), mk(3)]; print(l.length); }
function arrmid_() { const l = [mk(1), "x", mk(2), bad()]; print(l.length); }
function arrobj_() { const l = [mo(), badd()]; print(l.length); }
function arrnew_() { const l = [new D(), badd()]; print(l.length); }
function arrarg_() { print(lens([mk(1), bad()])); }
function arrspread_() { const l = [...ms(1), bad()]; print(l.length); }
function arrspread2_() { const l = [mk(1), ...ms(1), bad()]; print(l.length); }
function arrspread3_() { const l = [mk(1), ...bads()]; print(l.length); }
function arrnest_() { const l = [[mk(1)], [mk(2), bad()]]; print(l.length); }
function arrconcat_() { const l = ["a" + n0, bad()]; print(l.length); }
function tuple_() { const l: [string, string] = [mk(1), bad()]; print(l[0]); }
function tuplemix_() { const l: [string, D, string] = [mk(1), new D(), bad()]; print(l[0]); }
function obj_() { const l = { x: mk(1), y: bad() }; print(l.x); }
function objt_() { const l: T = { x: mk(1), y: bad() }; print(l.x); }
function objd_() { const l = { x: mo(), y: bad() }; print(l.x.v); }
function objarg_() { print(xl({ x: mk(1), y: bad() })); }
function objnest_() { const l = { x: mk(1), y: { z: mk(2), w: bad() } }; print(l.x); }
function objarr_() { const l = { x: mk(1), y: [mk(2), bad()] }; print(l.x); }
function objspread_() { const a = { q: mk(1) }; const l = { ...a, x: mk(2), y: bad() }; print(l.x); }
function arrofobj_() { const l = [{ x: mk(1), y: mk(2) }, { x: mk(3), y: bad() }]; print(l.length); }
function arrlocal_() { const s = mk(1); const l = [s, bad()]; print(l.length); }
function arrfield_() { const d = new D(); const l = [d.t, bad()]; print(l.length); }
function objlocal_() { const s = mk(1); const l = { x: s, y: bad() }; print(l.x); }
function restargs_() { print(rest(mk(1), bad())); }
function restarg3_() { print(rest(mk(1), mk(2), bad())); }
function args_() { print(two(mk(1), bad())); }
function ctorargs_() { const k = new K(mk(1), bad()); print(k.a); }
function template_() { print(`${mk(1)}-${mk(2)}-${bad()}`); }
function push_() { const l: string[] = []; l.push(mk(1), bad()); print(l.length); }
function ret_() { const g = () => { return [mk(1), bad()]; }; print(g().length); }
function reto_() { const g = (): T => { return { x: mk(1), y: bad() }; }; print(g().x); }
function loop_() { for (let i = 0; i < 3; i++) { const l = [mk(i), i == 2 ? bad() : "k" + i]; print(l.length); } }
function cond_() { const l = [mk(1), n0 > 0 ? bad() : "z" + 1]; print(l.length); }
function trylocal_() { let k = 0; try { const l = [mk(1), bad()]; k = l.length; } catch (e) { k = -1; } print(k); throw 2; }
function closure_() { const s = mk(1); const l = [() => s, () => bad()]; const m = [l[0](), l[1]()]; print(m.length); }
function union_() { const l: (string | D)[] = [mk(1), mo(), bad()]; print(l.length); }
function anyarr_() { const l: any[] = [mk(1), bad()]; print(l.length); }
function optf_() { const l: { x?: string, y: string } = { x: mk(1), y: bad() }; print(l.y); }
function run(f: () => void): number { try { f(); } catch (e) { return 1; } return 0; }
function main() {
    let caught = 0;
    for (let i = 0; i < 3; i++) {
        caught += run(arr_); caught += run(arr3_); caught += run(arrmid_); caught += run(arrobj_); caught += run(arrnew_);
        caught += run(arrarg_); caught += run(arrspread_); caught += run(arrspread2_); caught += run(arrspread3_); caught += run(arrnest_);
        caught += run(arrconcat_); caught += run(tuple_); caught += run(tuplemix_); caught += run(obj_); caught += run(objt_);
        caught += run(objd_); caught += run(objarg_); caught += run(objnest_); caught += run(objarr_); caught += run(objspread_);
        caught += run(arrofobj_); caught += run(arrlocal_); caught += run(arrfield_); caught += run(objlocal_); caught += run(restargs_);
        caught += run(restarg3_); caught += run(args_); caught += run(ctorargs_); caught += run(template_); caught += run(push_);
        caught += run(ret_); caught += run(reto_); caught += run(loop_); caught += run(cond_); caught += run(trylocal_);
        caught += run(closure_); caught += run(union_); caught += run(anyarr_); caught += run(optf_);
    }
    assert(caught == 117, "each threw");
    n0 = 0;
    caught = 0;
    caught += run(arr_); caught += run(arr3_); caught += run(arrmid_); caught += run(arrobj_); caught += run(arrnew_);
    caught += run(arrarg_); caught += run(arrspread_); caught += run(arrspread2_); caught += run(arrspread3_); caught += run(arrnest_);
    caught += run(arrconcat_); caught += run(tuple_); caught += run(tuplemix_); caught += run(obj_); caught += run(objt_);
    caught += run(objd_); caught += run(objarg_); caught += run(objnest_); caught += run(objarr_); caught += run(objspread_);
    caught += run(arrofobj_); caught += run(arrlocal_); caught += run(arrfield_); caught += run(objlocal_); caught += run(restargs_);
    caught += run(restarg3_); caught += run(args_); caught += run(ctorargs_); caught += run(template_); caught += run(push_);
    caught += run(ret_); caught += run(reto_); caught += run(loop_); caught += run(cond_); caught += run(trylocal_);
    caught += run(closure_); caught += run(union_); caught += run(anyarr_); caught += run(optf_);
    // (trylocal_ throws at its end)
    assert(caught == 1, "none threw");
    print("done.");
}

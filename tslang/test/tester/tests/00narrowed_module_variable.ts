// A module's variable that a test narrowed is read afresh after a call, which a function of the file may have given another
// value: checked where the narrowed type is needed (a TypeError), and seen by a second test (#2692). So is a local that a
// closure assigns, and a field of a union of interfaces or with an optional of a union (#2697)
class C { v = 1; }
class D extends C { w = 2; }
interface A { kind: "a"; x: number; } interface B { kind: "b"; y: string; }
let threw = 0;
function threwIn(f: () => void): boolean { try { f(); } catch (e) { return true; } return false; }
let m_null: C | null = new C();
function change_null() { m_null = null; }
function same_null() { m_null = new C(); }
function mod_null() {
    let seen = 0;
    if (m_null !== null) { same_null(); if (m_null !== null) seen = 1; }
    assert(seen == 1, "mod_null: the same type");
    if (m_null !== null) { change_null(); if (m_null !== null) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_null: tested again");
    m_null = new C();
    if (m_null !== null) { change_null(); const z = m_null.v; print("not checked: mod_null", z); }
}
function loc_null() {
    let x: C | null = new C();
    const change = () => { x = null; };
    const same = () => { x = new C(); };
    let seen = 0;
    if (x !== null) { same(); if (x !== null) seen = 1; }
    assert(seen == 1, "loc_null: the same type");
    if (x !== null) { change(); if (x !== null) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_null: tested again");
    x = new C();
    if (x !== null) { change(); const z = x.v; print("not checked: loc_null", z); }
}
class O_null { x: C | null = new C(); }
function change_o_null(o: O_null) { o.x = null; }
function same_o_null(o: O_null) { o.x = new C(); }
function fld_null() {
    const o = new O_null();
    let seen = 0;
    if (o.x !== null) { same_o_null(o); if (o.x !== null) seen = 1; }
    assert(seen == 1, "fld_null: the same type");
    if (o.x !== null) { change_o_null(o); if (o.x !== null) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_null: tested again");
    o.x = new C();
    if (o.x !== null) { change_o_null(o); const z = o.x.v; print("not checked: fld_null", z); }
}
let m_undef: C | undefined = new C();
function change_undef() { m_undef = undefined; }
function same_undef() { m_undef = new C(); }
function mod_undef() {
    let seen = 0;
    if (m_undef) { same_undef(); if (m_undef) seen = 1; }
    assert(seen == 1, "mod_undef: the same type");
    if (m_undef) { change_undef(); if (m_undef) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_undef: tested again");
    m_undef = new C();
    if (m_undef) { change_undef(); const z = m_undef.v; print("not checked: mod_undef", z); }
}
function loc_undef() {
    let x: C | undefined = new C();
    const change = () => { x = undefined; };
    const same = () => { x = new C(); };
    let seen = 0;
    if (x) { same(); if (x) seen = 1; }
    assert(seen == 1, "loc_undef: the same type");
    if (x) { change(); if (x) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_undef: tested again");
    x = new C();
    if (x) { change(); const z = x.v; print("not checked: loc_undef", z); }
}
class O_undef { x: C | undefined = new C(); }
function change_o_undef(o: O_undef) { o.x = undefined; }
function same_o_undef(o: O_undef) { o.x = new C(); }
function fld_undef() {
    const o = new O_undef();
    let seen = 0;
    if (o.x) { same_o_undef(o); if (o.x) seen = 1; }
    assert(seen == 1, "fld_undef: the same type");
    if (o.x) { change_o_undef(o); if (o.x) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_undef: tested again");
    o.x = new C();
    if (o.x) { change_o_undef(o); const z = o.x.v; print("not checked: fld_undef", z); }
}
let m_numstr: number | string = 5;
function change_numstr() { m_numstr = "text"; }
function same_numstr() { m_numstr = 6; }
function mod_numstr() {
    let seen = 0;
    if (typeof m_numstr === "number") { same_numstr(); if (typeof m_numstr === "number") seen = 1; }
    assert(seen == 1, "mod_numstr: the same type");
    if (typeof m_numstr === "number") { change_numstr(); if (typeof m_numstr === "number") seen = 2; else seen = 3; }
    assert(seen == 3, "mod_numstr: tested again");
    m_numstr = 5;
    if (typeof m_numstr === "number") { change_numstr(); const z = m_numstr + 1; print("not checked: mod_numstr", z); }
}
function loc_numstr() {
    let x: number | string = 5;
    const change = () => { x = "text"; };
    const same = () => { x = 6; };
    let seen = 0;
    if (typeof x === "number") { same(); if (typeof x === "number") seen = 1; }
    assert(seen == 1, "loc_numstr: the same type");
    if (typeof x === "number") { change(); if (typeof x === "number") seen = 2; else seen = 3; }
    assert(seen == 3, "loc_numstr: tested again");
    x = 5;
    if (typeof x === "number") { change(); const z = x + 1; print("not checked: loc_numstr", z); }
}
class O_numstr { x: number | string = 5; }
function change_o_numstr(o: O_numstr) { o.x = "text"; }
function same_o_numstr(o: O_numstr) { o.x = 6; }
function fld_numstr() {
    const o = new O_numstr();
    let seen = 0;
    if (typeof o.x === "number") { same_o_numstr(o); if (typeof o.x === "number") seen = 1; }
    assert(seen == 1, "fld_numstr: the same type");
    if (typeof o.x === "number") { change_o_numstr(o); if (typeof o.x === "number") seen = 2; else seen = 3; }
    assert(seen == 3, "fld_numstr: tested again");
    o.x = 5;
    if (typeof o.x === "number") { change_o_numstr(o); const z = o.x + 1; print("not checked: fld_numstr", z); }
}
let m_strnum: number | string = "text";
function change_strnum() { m_strnum = 5; }
function same_strnum() { m_strnum = "texts"; }
function mod_strnum() {
    let seen = 0;
    if (typeof m_strnum === "string") { same_strnum(); if (typeof m_strnum === "string") seen = 1; }
    assert(seen == 1, "mod_strnum: the same type");
    if (typeof m_strnum === "string") { change_strnum(); if (typeof m_strnum === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "mod_strnum: tested again");
    m_strnum = "text";
    if (typeof m_strnum === "string") { change_strnum(); const z = m_strnum.length; print("not checked: mod_strnum", z); }
}
function loc_strnum() {
    let x: number | string = "text";
    const change = () => { x = 5; };
    const same = () => { x = "texts"; };
    let seen = 0;
    if (typeof x === "string") { same(); if (typeof x === "string") seen = 1; }
    assert(seen == 1, "loc_strnum: the same type");
    if (typeof x === "string") { change(); if (typeof x === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "loc_strnum: tested again");
    x = "text";
    if (typeof x === "string") { change(); const z = x.length; print("not checked: loc_strnum", z); }
}
class O_strnum { x: number | string = "text"; }
function change_o_strnum(o: O_strnum) { o.x = 5; }
function same_o_strnum(o: O_strnum) { o.x = "texts"; }
function fld_strnum() {
    const o = new O_strnum();
    let seen = 0;
    if (typeof o.x === "string") { same_o_strnum(o); if (typeof o.x === "string") seen = 1; }
    assert(seen == 1, "fld_strnum: the same type");
    if (typeof o.x === "string") { change_o_strnum(o); if (typeof o.x === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "fld_strnum: tested again");
    o.x = "text";
    if (typeof o.x === "string") { change_o_strnum(o); const z = o.x.length; print("not checked: fld_strnum", z); }
}
let m_strnull: string | null = "text";
function change_strnull() { m_strnull = null; }
function same_strnull() { m_strnull = "texts"; }
function mod_strnull() {
    let seen = 0;
    if (m_strnull !== null) { same_strnull(); if (m_strnull !== null) seen = 1; }
    assert(seen == 1, "mod_strnull: the same type");
    if (m_strnull !== null) { change_strnull(); if (m_strnull !== null) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_strnull: tested again");
    m_strnull = "text";
    if (m_strnull !== null) { change_strnull(); const z = m_strnull.length; print("not checked: mod_strnull", z); }
}
function loc_strnull() {
    let x: string | null = "text";
    const change = () => { x = null; };
    const same = () => { x = "texts"; };
    let seen = 0;
    if (x !== null) { same(); if (x !== null) seen = 1; }
    assert(seen == 1, "loc_strnull: the same type");
    if (x !== null) { change(); if (x !== null) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_strnull: tested again");
    x = "text";
    if (x !== null) { change(); const z = x.length; print("not checked: loc_strnull", z); }
}
class O_strnull { x: string | null = "text"; }
function change_o_strnull(o: O_strnull) { o.x = null; }
function same_o_strnull(o: O_strnull) { o.x = "texts"; }
function fld_strnull() {
    const o = new O_strnull();
    let seen = 0;
    if (o.x !== null) { same_o_strnull(o); if (o.x !== null) seen = 1; }
    assert(seen == 1, "fld_strnull: the same type");
    if (o.x !== null) { change_o_strnull(o); if (o.x !== null) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_strnull: tested again");
    o.x = "text";
    if (o.x !== null) { change_o_strnull(o); const z = o.x.length; print("not checked: fld_strnull", z); }
}
let m_numundef: number | undefined = 5;
function change_numundef() { m_numundef = undefined; }
function same_numundef() { m_numundef = 6; }
function mod_numundef() {
    let seen = 0;
    if (m_numundef !== undefined) { same_numundef(); if (m_numundef !== undefined) seen = 1; }
    assert(seen == 1, "mod_numundef: the same type");
    if (m_numundef !== undefined) { change_numundef(); if (m_numundef !== undefined) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_numundef: tested again");
    m_numundef = 5;
    if (m_numundef !== undefined) { change_numundef(); const z = m_numundef + 1; print("not checked: mod_numundef", z); }
}
function loc_numundef() {
    let x: number | undefined = 5;
    const change = () => { x = undefined; };
    const same = () => { x = 6; };
    let seen = 0;
    if (x !== undefined) { same(); if (x !== undefined) seen = 1; }
    assert(seen == 1, "loc_numundef: the same type");
    if (x !== undefined) { change(); if (x !== undefined) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_numundef: tested again");
    x = 5;
    if (x !== undefined) { change(); const z = x + 1; print("not checked: loc_numundef", z); }
}
class O_numundef { x: number | undefined = 5; }
function change_o_numundef(o: O_numundef) { o.x = undefined; }
function same_o_numundef(o: O_numundef) { o.x = 6; }
function fld_numundef() {
    const o = new O_numundef();
    let seen = 0;
    if (o.x !== undefined) { same_o_numundef(o); if (o.x !== undefined) seen = 1; }
    assert(seen == 1, "fld_numundef: the same type");
    if (o.x !== undefined) { change_o_numundef(o); if (o.x !== undefined) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_numundef: tested again");
    o.x = 5;
    if (o.x !== undefined) { change_o_numundef(o); const z = o.x + 1; print("not checked: fld_numundef", z); }
}
let m_inst: C = new D();
function change_inst() { m_inst = new C(); }
function same_inst() { m_inst = new D(); }
function mod_inst() {
    let seen = 0;
    if (m_inst instanceof D) { same_inst(); if (m_inst instanceof D) seen = 1; }
    assert(seen == 1, "mod_inst: the same type");
    if (m_inst instanceof D) { change_inst(); if (m_inst instanceof D) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_inst: tested again");
    m_inst = new D();
    if (m_inst instanceof D) { change_inst(); const z = (m_inst as D).w; print("not checked: mod_inst", z); }
}
function loc_inst() {
    let x: C = new D();
    const change = () => { x = new C(); };
    const same = () => { x = new D(); };
    let seen = 0;
    if (x instanceof D) { same(); if (x instanceof D) seen = 1; }
    assert(seen == 1, "loc_inst: the same type");
    if (x instanceof D) { change(); if (x instanceof D) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_inst: tested again");
    x = new D();
    if (x instanceof D) { change(); const z = (x as D).w; print("not checked: loc_inst", z); }
}
class O_inst { x: C = new D(); }
function change_o_inst(o: O_inst) { o.x = new C(); }
function same_o_inst(o: O_inst) { o.x = new D(); }
function fld_inst() {
    const o = new O_inst();
    let seen = 0;
    if (o.x instanceof D) { same_o_inst(o); if (o.x instanceof D) seen = 1; }
    assert(seen == 1, "fld_inst: the same type");
    if (o.x instanceof D) { change_o_inst(o); if (o.x instanceof D) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_inst: tested again");
    o.x = new D();
    if (o.x instanceof D) { change_o_inst(o); const z = (o.x as D).w; print("not checked: fld_inst", z); }
}
let m_instu: C | D | null = new D();
function change_instu() { m_instu = null; }
function same_instu() { m_instu = new D(); }
function mod_instu() {
    let seen = 0;
    if (m_instu instanceof D) { same_instu(); if (m_instu instanceof D) seen = 1; }
    assert(seen == 1, "mod_instu: the same type");
    if (m_instu instanceof D) { change_instu(); if (m_instu instanceof D) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_instu: tested again");
    m_instu = new D();
    if (m_instu instanceof D) { change_instu(); const z = m_instu.w; print("not checked: mod_instu", z); }
}
function loc_instu() {
    let x: C | D | null = new D();
    const change = () => { x = null; };
    const same = () => { x = new D(); };
    let seen = 0;
    if (x instanceof D) { same(); if (x instanceof D) seen = 1; }
    assert(seen == 1, "loc_instu: the same type");
    if (x instanceof D) { change(); if (x instanceof D) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_instu: tested again");
    x = new D();
    if (x instanceof D) { change(); const z = x.w; print("not checked: loc_instu", z); }
}
class O_instu { x: C | D | null = new D(); }
function change_o_instu(o: O_instu) { o.x = null; }
function same_o_instu(o: O_instu) { o.x = new D(); }
function fld_instu() {
    const o = new O_instu();
    let seen = 0;
    if (o.x instanceof D) { same_o_instu(o); if (o.x instanceof D) seen = 1; }
    assert(seen == 1, "fld_instu: the same type");
    if (o.x instanceof D) { change_o_instu(o); if (o.x instanceof D) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_instu: tested again");
    o.x = new D();
    if (o.x instanceof D) { change_o_instu(o); const z = o.x.w; print("not checked: fld_instu", z); }
}
let m_kind: A | B = { kind: "a", x: 1 };
function change_kind() { m_kind = { kind: "b", y: "s" }; }
function same_kind() { m_kind = { kind: "a", x: 2 }; }
function mod_kind() {
    let seen = 0;
    if (m_kind.kind === "a") { same_kind(); if (m_kind.kind === "a") seen = 1; }
    assert(seen == 1, "mod_kind: the same type");
    if (m_kind.kind === "a") { change_kind(); if (m_kind.kind === "a") seen = 2; else seen = 3; }
    assert(seen == 3, "mod_kind: tested again");
    m_kind = { kind: "a", x: 1 };
    if (m_kind.kind === "a") { change_kind(); const z = m_kind.x; print("not checked: mod_kind", z); }
}
function loc_kind() {
    let x: A | B = { kind: "a", x: 1 };
    const change = () => { x = { kind: "b", y: "s" }; };
    const same = () => { x = { kind: "a", x: 2 }; };
    let seen = 0;
    if (x.kind === "a") { same(); if (x.kind === "a") seen = 1; }
    assert(seen == 1, "loc_kind: the same type");
    if (x.kind === "a") { change(); if (x.kind === "a") seen = 2; else seen = 3; }
    assert(seen == 3, "loc_kind: tested again");
    x = { kind: "a", x: 1 };
    if (x.kind === "a") { change(); const z = x.x; print("not checked: loc_kind", z); }
}
class O_kind { x: A | B = { kind: "a", x: 1 }; }
function change_o_kind(o: O_kind) { o.x = { kind: "b", y: "s" }; }
function same_o_kind(o: O_kind) { o.x = { kind: "a", x: 2 }; }
function fld_kind() {
    const o = new O_kind();
    let seen = 0;
    if (o.x.kind === "a") { same_o_kind(o); if (o.x.kind === "a") seen = 1; }
    assert(seen == 1, "fld_kind: the same type");
    if (o.x.kind === "a") { change_o_kind(o); if (o.x.kind === "a") seen = 2; else seen = 3; }
    assert(seen == 3, "fld_kind: tested again");
    o.x = { kind: "a", x: 1 };
    if (o.x.kind === "a") { change_o_kind(o); const z = o.x.x; print("not checked: fld_kind", z); }
}
let m_arr: number[] | null = [1, 2];
function change_arr() { m_arr = null; }
function same_arr() { m_arr = [1]; }
function mod_arr() {
    let seen = 0;
    if (m_arr) { same_arr(); if (m_arr) seen = 1; }
    assert(seen == 1, "mod_arr: the same type");
    if (m_arr) { change_arr(); if (m_arr) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_arr: tested again");
    m_arr = [1, 2];
    if (m_arr) { change_arr(); const z = m_arr.length; print("not checked: mod_arr", z); }
}
function loc_arr() {
    let x: number[] | null = [1, 2];
    const change = () => { x = null; };
    const same = () => { x = [1]; };
    let seen = 0;
    if (x) { same(); if (x) seen = 1; }
    assert(seen == 1, "loc_arr: the same type");
    if (x) { change(); if (x) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_arr: tested again");
    x = [1, 2];
    if (x) { change(); const z = x.length; print("not checked: loc_arr", z); }
}
class O_arr { x: number[] | null = [1, 2]; }
function change_o_arr(o: O_arr) { o.x = null; }
function same_o_arr(o: O_arr) { o.x = [1]; }
function fld_arr() {
    const o = new O_arr();
    let seen = 0;
    if (o.x) { same_o_arr(o); if (o.x) seen = 1; }
    assert(seen == 1, "fld_arr: the same type");
    if (o.x) { change_o_arr(o); if (o.x) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_arr: tested again");
    o.x = [1, 2];
    if (o.x) { change_o_arr(o); const z = o.x.length; print("not checked: fld_arr", z); }
}
let m_any: any = "text";
function change_any() { m_any = 5; }
function same_any() { m_any = "texts"; }
function mod_any() {
    let seen = 0;
    if (typeof m_any === "string") { same_any(); if (typeof m_any === "string") seen = 1; }
    assert(seen == 1, "mod_any: the same type");
    if (typeof m_any === "string") { change_any(); if (typeof m_any === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "mod_any: tested again");
    m_any = "text";
    if (typeof m_any === "string") { change_any(); const z = m_any.length; print("not checked: mod_any", z); }
}
function loc_any() {
    let x: any = "text";
    const change = () => { x = 5; };
    const same = () => { x = "texts"; };
    let seen = 0;
    if (typeof x === "string") { same(); if (typeof x === "string") seen = 1; }
    assert(seen == 1, "loc_any: the same type");
    if (typeof x === "string") { change(); if (typeof x === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "loc_any: tested again");
    x = "text";
    if (typeof x === "string") { change(); const z = x.length; print("not checked: loc_any", z); }
}
class O_any { x: any = "text"; }
function change_o_any(o: O_any) { o.x = 5; }
function same_o_any(o: O_any) { o.x = "texts"; }
function fld_any() {
    const o = new O_any();
    let seen = 0;
    if (typeof o.x === "string") { same_o_any(o); if (typeof o.x === "string") seen = 1; }
    assert(seen == 1, "fld_any: the same type");
    if (typeof o.x === "string") { change_o_any(o); if (typeof o.x === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "fld_any: tested again");
    o.x = "text";
    if (typeof o.x === "string") { change_o_any(o); const z = o.x.length; print("not checked: fld_any", z); }
}
let m_fn: (() => number) | null = () => 7;
function change_fn() { m_fn = null; }
function same_fn() { m_fn = () => 8; }
function mod_fn() {
    let seen = 0;
    if (m_fn) { same_fn(); if (m_fn) seen = 1; }
    assert(seen == 1, "mod_fn: the same type");
    if (m_fn) { change_fn(); if (m_fn) seen = 2; else seen = 3; }
    assert(seen == 3, "mod_fn: tested again");
    m_fn = () => 7;
    if (m_fn) { change_fn(); const z = m_fn(); print("not checked: mod_fn", z); }
}
function loc_fn() {
    let x: (() => number) | null = () => 7;
    const change = () => { x = null; };
    const same = () => { x = () => 8; };
    let seen = 0;
    if (x) { same(); if (x) seen = 1; }
    assert(seen == 1, "loc_fn: the same type");
    if (x) { change(); if (x) seen = 2; else seen = 3; }
    assert(seen == 3, "loc_fn: tested again");
    x = () => 7;
    if (x) { change(); const z = x(); print("not checked: loc_fn", z); }
}
class O_fn { x: (() => number) | null = () => 7; }
function change_o_fn(o: O_fn) { o.x = null; }
function same_o_fn(o: O_fn) { o.x = () => 8; }
function fld_fn() {
    const o = new O_fn();
    let seen = 0;
    if (o.x) { same_o_fn(o); if (o.x) seen = 1; }
    assert(seen == 1, "fld_fn: the same type");
    if (o.x) { change_o_fn(o); if (o.x) seen = 2; else seen = 3; }
    assert(seen == 3, "fld_fn: tested again");
    o.x = () => 7;
    if (o.x) { change_o_fn(o); const z = o.x(); print("not checked: fld_fn", z); }
}
let m_three: number | string | null = 5;
function change_three() { m_three = null; }
function same_three() { m_three = 6; }
function mod_three() {
    let seen = 0;
    if (typeof m_three === "number") { same_three(); if (typeof m_three === "number") seen = 1; }
    assert(seen == 1, "mod_three: the same type");
    if (typeof m_three === "number") { change_three(); if (typeof m_three === "number") seen = 2; else seen = 3; }
    assert(seen == 3, "mod_three: tested again");
    m_three = 5;
    if (typeof m_three === "number") { change_three(); const z = m_three + 1; print("not checked: mod_three", z); }
}
function loc_three() {
    let x: number | string | null = 5;
    const change = () => { x = null; };
    const same = () => { x = 6; };
    let seen = 0;
    if (typeof x === "number") { same(); if (typeof x === "number") seen = 1; }
    assert(seen == 1, "loc_three: the same type");
    if (typeof x === "number") { change(); if (typeof x === "number") seen = 2; else seen = 3; }
    assert(seen == 3, "loc_three: tested again");
    x = 5;
    if (typeof x === "number") { change(); const z = x + 1; print("not checked: loc_three", z); }
}
class O_three { x: number | string | null = 5; }
function change_o_three(o: O_three) { o.x = null; }
function same_o_three(o: O_three) { o.x = 6; }
function fld_three() {
    const o = new O_three();
    let seen = 0;
    if (typeof o.x === "number") { same_o_three(o); if (typeof o.x === "number") seen = 1; }
    assert(seen == 1, "fld_three: the same type");
    if (typeof o.x === "number") { change_o_three(o); if (typeof o.x === "number") seen = 2; else seen = 3; }
    assert(seen == 3, "fld_three: tested again");
    o.x = 5;
    if (typeof o.x === "number") { change_o_three(o); const z = o.x + 1; print("not checked: fld_three", z); }
}
let m_opt3: number | string | undefined = "text";
function change_opt3() { m_opt3 = undefined; }
function same_opt3() { m_opt3 = "texts"; }
function mod_opt3() {
    let seen = 0;
    if (typeof m_opt3 === "string") { same_opt3(); if (typeof m_opt3 === "string") seen = 1; }
    assert(seen == 1, "mod_opt3: the same type");
    if (typeof m_opt3 === "string") { change_opt3(); if (typeof m_opt3 === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "mod_opt3: tested again");
    m_opt3 = "text";
    if (typeof m_opt3 === "string") { change_opt3(); const z = m_opt3.length; print("not checked: mod_opt3", z); }
}
function loc_opt3() {
    let x: number | string | undefined = "text";
    const change = () => { x = undefined; };
    const same = () => { x = "texts"; };
    let seen = 0;
    if (typeof x === "string") { same(); if (typeof x === "string") seen = 1; }
    assert(seen == 1, "loc_opt3: the same type");
    if (typeof x === "string") { change(); if (typeof x === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "loc_opt3: tested again");
    x = "text";
    if (typeof x === "string") { change(); const z = x.length; print("not checked: loc_opt3", z); }
}
class O_opt3 { x: number | string | undefined = "text"; }
function change_o_opt3(o: O_opt3) { o.x = undefined; }
function same_o_opt3(o: O_opt3) { o.x = "texts"; }
function fld_opt3() {
    const o = new O_opt3();
    let seen = 0;
    if (typeof o.x === "string") { same_o_opt3(o); if (typeof o.x === "string") seen = 1; }
    assert(seen == 1, "fld_opt3: the same type");
    if (typeof o.x === "string") { change_o_opt3(o); if (typeof o.x === "string") seen = 2; else seen = 3; }
    assert(seen == 3, "fld_opt3: tested again");
    o.x = "text";
    if (typeof o.x === "string") { change_o_opt3(o); const z = o.x.length; print("not checked: fld_opt3", z); }
}
let m_bool: boolean | string = true;
function change_bool() { m_bool = "s"; }
function mod_bool() {
    if (typeof m_bool === "boolean") { change_bool(); const z: boolean = m_bool; print("not checked: mod_bool", z); }
}
class O_bool { x: boolean | string = true; }
function change_o_bool(o: O_bool) { o.x = "s"; }
function fld_bool() {
    const o = new O_bool();
    if (typeof o.x === "boolean") { change_o_bool(o); const z: boolean = o.x; print("not checked: fld_bool", z); }
}
let shown: number | string = 5;
let kept: C | null = new C();
function change_shown() { shown = "text"; kept = null; }
function typeName(a: any): string { return typeof a; }
// what takes a value of any type takes the one the variable holds now
function anyTaken() {
    if (typeof shown === "number" && kept !== null) {
        change_shown();
        assert(`${shown}` == "text", "a template");
        assert(typeName(shown) == "string", "an any parameter");
        const a: any = shown;
        assert(typeof a == "string", "an any variable");
        print(shown, kept);
    }
}
function main() {
    anyTaken();
    assert(threwIn(mod_bool), "mod_bool is checked");
    assert(threwIn(fld_bool), "fld_bool is checked");
    assert(threwIn(mod_null), "mod_null is checked");
    assert(threwIn(loc_null), "loc_null is checked");
    assert(threwIn(fld_null), "fld_null is checked");
    assert(threwIn(mod_undef), "mod_undef is checked");
    assert(threwIn(loc_undef), "loc_undef is checked");
    assert(threwIn(fld_undef), "fld_undef is checked");
    assert(threwIn(mod_numstr), "mod_numstr is checked");
    assert(threwIn(loc_numstr), "loc_numstr is checked");
    assert(threwIn(fld_numstr), "fld_numstr is checked");
    assert(threwIn(mod_strnum), "mod_strnum is checked");
    assert(threwIn(loc_strnum), "loc_strnum is checked");
    assert(threwIn(fld_strnum), "fld_strnum is checked");
    assert(threwIn(mod_strnull), "mod_strnull is checked");
    assert(threwIn(loc_strnull), "loc_strnull is checked");
    assert(threwIn(fld_strnull), "fld_strnull is checked");
    assert(threwIn(mod_numundef), "mod_numundef is checked");
    assert(threwIn(loc_numundef), "loc_numundef is checked");
    assert(threwIn(fld_numundef), "fld_numundef is checked");
    assert(threwIn(mod_inst), "mod_inst is checked");
    assert(threwIn(loc_inst), "loc_inst is checked");
    assert(threwIn(fld_inst), "fld_inst is checked");
    assert(threwIn(mod_instu), "mod_instu is checked");
    assert(threwIn(loc_instu), "loc_instu is checked");
    assert(threwIn(fld_instu), "fld_instu is checked");
    assert(threwIn(mod_kind), "mod_kind is checked");
    assert(threwIn(loc_kind), "loc_kind is checked");
    assert(threwIn(fld_kind), "fld_kind is checked");
    assert(threwIn(mod_arr), "mod_arr is checked");
    assert(threwIn(loc_arr), "loc_arr is checked");
    assert(threwIn(fld_arr), "fld_arr is checked");
    assert(threwIn(mod_any), "mod_any is checked");
    assert(threwIn(loc_any), "loc_any is checked");
    assert(threwIn(fld_any), "fld_any is checked");
    assert(threwIn(mod_fn), "mod_fn is checked");
    assert(threwIn(loc_fn), "loc_fn is checked");
    assert(threwIn(fld_fn), "fld_fn is checked");
    assert(threwIn(mod_three), "mod_three is checked");
    assert(threwIn(loc_three), "loc_three is checked");
    assert(threwIn(fld_three), "fld_three is checked");
    assert(threwIn(mod_opt3), "mod_opt3 is checked");
    assert(threwIn(loc_opt3), "loc_opt3 is checked");
    assert(threwIn(fld_opt3), "fld_opt3 is checked");
    print("done.");
}

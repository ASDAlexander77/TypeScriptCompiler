// `break` and `continue` out of a switch, a loop and a labelled block (#2935)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_sw1() {
    function f(v: number) { out: switch (v) { case 1: for (;;) { break out; } case 2: return "two"; } return "after"; }
    note(f(1));
}
in_sw1();
check("sw1", "after|");

function in_sw2() {
    function f(v: number) { let s = ""; out: switch (v) { case 1: s += "1"; break out; case 2: s += "2"; } return s; }
    note(f(1), f(2));
}
in_sw2();
check("sw2", "1 2|");

function in_sw3() {
    function f(v: number) { let s = ""; out: switch (v) { case 1: s += "1"; if (v == 1) break out; case 2: s += "2"; } return s; }
    note(f(1), f(2));
}
in_sw3();
check("sw3", "1 2|");

function in_sw4() {
    function f(v: number) { let s = ""; out: switch (v) { case 1: s += "1"; { break out; } case 2: s += "2"; default: s += "d"; } s += "!"; return s; }
    note(f(1), f(2), f(3));
}
in_sw4();
check("sw4", "1! 2d! d!|");

function in_sw5() {
    function f(v: number) { let s = ""; out: for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; if (i == 1) break out; continue out; case 2: s += "2"; } s += "."; } return s; }
    note(f(1), f(2), f(3));
}
in_sw5();
check("sw5", "01 2.2.2. ...|");

function in_sw6() {
    function f(v: number) { let s = ""; out: { switch (v) { case 1: s += "1"; while (true) { break out; } case 2: s += "2"; } s += "x"; } return s; }
    note(f(1), f(2), f(3));
}
in_sw6();
check("sw6", "1 2x x|");

function in_s1() {
    function f(v: number) { let s = ""; out: for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; if (i == 1) break out; continue out; case 2: s += "2"; } s += "."; } return s; }
    note(f(1)); note(f(2)); note(f(3));
}
in_s1();
check("s1", "01|2.2.2.|...|");

function in_s2() {
    function f(v: number) { let s = ""; out: for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; if (i == 1) break out; } s += "."; } return s; }
    note(f(1)); note(f(3));
}
in_s2();
check("s2", "0.1|...|");

function in_s3() {
    function f(v: number) { let s = ""; out: for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; continue out; } s += "."; } return s; }
    note(f(1)); note(f(3));
}
in_s3();
check("s3", "012|...|");

function in_s4() {
    function f(v: number) { let s = ""; for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; continue; } s += "."; } return s; }
    note(f(1)); note(f(3));
}
in_s4();
check("s4", "012|...|");

function in_s5() {
    function f(v: number) { let s = ""; out: for (let i = 0; i < 3; i++) { if (v == 1) { s += i; if (i == 1) break out; continue out; } s += "."; } return s; }
    note(f(1)); note(f(3));
}
in_s5();
check("s5", "01|...|");

function in_s6() {
    function f(v: number) { let s = ""; out: while (true) { switch (v) { case 1: s += "a"; break out; default: s += "b"; break out; } } return s; }
    note(f(1)); note(f(3));
}
in_s6();
check("s6", "a|b|");

function in_s7() {
    function f(v: number) { let s = ""; for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; return s; } s += "."; } return s; }
    note(f(1)); note(f(3));
}
in_s7();
check("s7", "0|...|");

function in_s8() {
    function f(v: number) { let s = ""; switch (v) { case 1: s += v; break; case 2: s += "2"; } return s; }
    note(f(1)); note(f(2)); note(f(3));
}
in_s8();
check("s8", "1|2||");

function in_s9() {
    function f(v: number) { let s = ""; for (let i = 0; i < 3; i++) { switch (v) { case 1: s += i; break; case 2: s += "2"; } s += "."; } return s; }
    note(f(1)); note(f(2)); note(f(3));
}
in_s9();
check("s9", "0.1.2.|2.2.2.|...|");

function in_nested_labels() {
    function f() { let s = ""; a: for (let i = 0; i < 3; i++) { b: for (let j = 0; j < 3; j++) { c: { if (j == 1) break c; if (i == 1) continue a; if (i == 2) break a; s += i + "" + j; } s += "."; if (j == 1) break b; } s += "|"; } return s; } note(f());
}
in_nested_labels();
check("nested_labels", "00..||");

function in_label_try_finally() {
    function f() { let s = ""; out: for (let i = 0; i < 3; i++) { try { switch (i) { case 0: continue out; case 1: while (true) { break out; } } } finally { s += "f" + i; } s += "x"; } return s; } note(f());
}
in_label_try_finally();
check("label_try_finally", "f0f1|");

print("done.");

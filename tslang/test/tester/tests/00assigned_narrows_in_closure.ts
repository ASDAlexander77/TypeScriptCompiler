// ...and not one a closure assigns (#2941); -mm=own refuses such a parameter
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_pa4() {
    function f(v: string | number) { const g = () => { v = 9; }; v = "abc"; g(); return typeof v; } note(f(1));
}
in_pa4();
check("pa4", "number|");

function in_pa5() {
    function f(v: string | number) { const g = () => v; v = "abc"; return v.length + (g() == "abc" ? 1 : 0); } note(f(1));
}
in_pa5();
check("pa5", "4|");

function in_st9() {
    function f(v: string | number) { const g = () => { v = 9; }; { v = "abc"; g(); } return typeof v; } note(f(1));
}
in_st9();
check("st9", "number|");

function in_st13() {
    function f(v: string | number) { const g = () => { v = 9; }; v = "abc"; g(); return typeof v; } note(f(1));
}
in_st13();
check("st13", "number|");

function in_st17() {
    function* g(v: string | number) { { v = "abc"; yield 1; } yield typeof v == "string" ? v.length : 0; } for (const x of g(1)) note(x);
}
in_st17();
check("st17", "1|3|");

function in_ie10() {
    function f(v: string | number, n: number) { const g = () => { v = 9; }; if (n) { v = "a"; g(); } else v = "b"; return typeof v; } note(f(1, 1), f(1, 0));
}
in_ie10();
check("ie10", "number string|");

print("done.");

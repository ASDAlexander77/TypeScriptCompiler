// A callback of a generic function, made in a block of the module's code, captures the block's variables (#2711)
function each<T>(a: T[], f: (x: T) => void) { for (const x of a) f(x); }
function map<T, U>(a: T[], f: (x: T) => U): U[] { const r: U[] = []; for (const x of a) r.push(f(x)); return r; }
function fold<T, U>(a: T[], f: (s: U, x: T) => U, start: U): U { let s = start; for (const x of a) s = f(s, x); return s; }

let out = "";
const few = [1, 2];
{ let s = 5; each(few, x => { out += s + x + ","; }); }
{ let s = 5; each(few, function (x) { s += x; }); out += s + ";"; }
for (let i = 0; i < 2; i++) { const r = map(few, x => x * 10 + i); out += r[0] + "," + r[1] + ";"; }
for (const w of ["a", "b"]) out += fold(few, (s, x) => s + w + x, "<") + ">";
if (few.length) { const deep = 3; each(few, x => { each(few, y => { out += x * y + deep + " "; }); }); }
{
    let c = 0;
    const down = (x: number): number => { c++; return x ? up(x - 1) : c; };
    function up(x: number): number { c += 100; return x ? down(x - 1) : c; }
    out += down(2);
}

function main() {
    const expected = "6,7,8;10,20;11,21;<a1a2><b1b2>4 5 5 7 102";
    if (out != expected) print("failed", out);
    assert(out == expected);
    print("done.");
}

// new Array(n).fill(v) of every kind of value v (#2028, #2057): numbers and strings in every model; objects: new_array_fill_shared (gc, rc)
// and, under own, the "second owner" error (tests/own_library_call_errors/new_array_fill_*)
class Grid { cells: number[]; constructor(n: number) { this.cells = new Array(n).fill(0); } }
function make(n: number, v: string): string[] { return new Array(n).fill(v); }

function main() {
    const a = new Array(3).fill(7);
    a[0] = 1;
    assert(a.join() == "1,7,7", "numbers");
    assert(new Array<number>(2).fill(1.5).join() == "1.5,1.5" && Array(2).fill(0).join() == "0,0", "typed, no new");
    const s = new Array(3).fill("x");
    s[0] = "y";
    const t = "q" + s.length;
    assert(s.join() == "y,x,x" && new Array(2).fill(t).join() == "q3,q3", "strings");
    assert(make(2, "z").join() == "z,z" && new Grid(3).cells.join() == "0,0,0", "returned, field");
    print("done.");
}

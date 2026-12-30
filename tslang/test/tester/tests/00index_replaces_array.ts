// The index of an element gives the place its array was read from another array (#2757): the first is read
let got = "";
function put(text: any) { got += `${text};`; }

class O {
    items: string[] = ["a" + 1, "b" + 2];
    pair: number[] = [5, 6];
    rows: string[][] = [["e" + 1], ["f" + 2]];
    change(): number { this.items = ["c" + 3, "d" + 4]; this.pair = [7, 8]; this.rows = [["g" + 3], ["h" + 4]]; return 1; }
}

let G: string[] = ["a" + 1, "b" + 2];
function replace(): number { G = ["c" + 3, "d" + 4]; return 1; }

function fields() {
    put(new O().items[1]);
    const o = new O(); put(o.items[o.change()]); put(o.items[o.change()]);
    const p = new O(); put(p.pair[p.change()]); put(p.pair[p.change()]);
    const q = new O(); put(q.rows[q.change()][0]); put(q.rows[0][q.change() - 1]);
    const r = new O(); put(r.items[r.change()] + r.items[r.change()]); put(r.items[r.change()].length);
    const w = new O(); w.pair[w.change()] = 3; put(w.pair[1]);
}

function globals() { put(G[replace()]); put(G[replace()] + G[replace()]); }

// ...and one that gives it another tuple (#2759)
class T { tup: [string, string] = ["t" + 1, "u" + 2]; change(): number { this.tup = ["v" + 3, "w" + 4]; return 0; } }
function tuples() { const o = new T(); put(o.tup[o.change()]); put(o.tup[o.change() + 1]); }

fields();
globals();
tuples();
assert(got == "b2;b2;d4;6;8;f2;g3;b2d4;2;8;b2;d4d4;t1;w4;", got);
print("done.");

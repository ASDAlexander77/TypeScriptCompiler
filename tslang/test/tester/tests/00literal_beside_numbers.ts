// a list of whole numbers beside a number[] in `?:` is a number[] too (#2882)
class Data { d: number[] = [0.5]; pick(own: boolean): number { const s = own ? this.d : [3]; return s[0] + s.length; } }
function make(n: number): number[] { return [n, n + 0.5]; }
function sum(a: number[]): number { let t: number = 0; for (const x of a) t += x; return t; }

function written(n: number): number { const s = n > 0 ? make(n) : [1]; s[0] = 2.5; s.push(4); return s[0] + s.length; }
function writtenFirst(n: number): number { const s = n > 0 ? [n, 2] : make(n); s[1] = 0.25; return s[0] + s[1]; }
function both(n: number): number { const s = n > 0 ? [1] : [2.5]; s[0] = s[0] / 2; return s[0]; }
function narrowed(u: number[] | null): number { const s = u === null ? [1] : u; s[0] = s[0] + 0.5; return s[0]; }
function pushed(n: number): number { const l: number[][] = []; for (let i = 0; i < n; i++) l.push(i > 1 ? make(i) : [i]); let r: number = 0; for (const x of l) r += sum(x); return r; }
function chain(n: number): number[] { const r = n === 0 ? [1, 0] : n === 1 ? [0, 1] : n === 2 ? make(2) : [-1]; r[0] += 0.5; return r; }
function nested(n: number): number { const m = n > 0 ? [make(1), make(2)] : [[1, 2], [3, 4]]; m[0][1] = 0.5; return m[0][1] + m[1][0]; }

function main() {
    assert(written(1) == 5.5 && written(0) == 4.5, "written");
    assert(writtenFirst(3) == 3.25 && writtenFirst(0) == 0.25, "written, literal first");
    assert(both(1) == 0.5 && both(0) == 1.25, "two literals");
    assert(narrowed(null) == 1.5 && narrowed([7]) == 7.5, "narrowed");
    assert(pushed(4) == 12, "pushed");
    assert(chain(0)[0] == 1.5 && chain(1)[1] == 1 && chain(2)[1] == 2.5 && chain(3)[0] == -0.5, "chain");
    assert(nested(1) == 2.5 && nested(0) == 3.5, "nested");
    const d = new Data();
    assert(d.pick(true) == 1.5 && d.pick(false) == 4 && d.d[0] == 0.5, "field");
    print("done.");
}
main();

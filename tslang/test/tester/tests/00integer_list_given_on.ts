// a list of whole numbers given to what changes a number[] is that list, not a copy: a method of an object made after it, a
// generic function also given a number, a list in it
class Store { d: number[] = []; take(a: number[]) { this.d = a; } first(): number { return this.d[0]; } }
function set<T>(a: T[], v: T) { a[0] = v; }
function first(a: number[], v: number) { a[0] = v; }
function half(x: number): number { return x / 2; }

function main() {
    const b = [3, 1, 2]; set(b, half(5)); assert(b[0] == 2.5 && b[1] == 1, "generic");
    const w = [3, 1, 2]; set(w, 7); assert(w[0] == 7, "generic, whole");
    const g = [[0, 0], [0, 0]]; first(g[1], 0.5); assert(g[1][0] == 0.5 && g[0][0] == 0, "nested");
    const o = { t: [1, 2] }; first(o.t, 0.5); assert(o.t[0] == 0.5, "in an object");
    const cube = [[[0, 0]], [[0, 0]]]; first(cube[1][0], 1.5); assert(cube[1][0][0] == 1.5 && cube[0][0][0] == 0, "nested twice");
    print("done.");
}

function kept() {
    const c = [3, 1, 2];
    const s = new Store();
    s.take(c);
    s.d[0] = 5;
    assert(s.first() == 5, "method");
}
main();
kept();

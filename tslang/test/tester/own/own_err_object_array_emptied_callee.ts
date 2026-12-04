// -mm=own, TSLANG 237: emptying an `int[]` ends no borrow; a call that empties the `F[]` a borrow was
// read from still does.
class F { v = 2.0; }
class T { list: F[] = [new F()]; get(i: int): F { return this.list[i]; } clear() { this.list.length = 0; } }
function run(t: T): number { const f = t.get(0); t.clear(); return f.v; }
function main() { print(run(new T())); }

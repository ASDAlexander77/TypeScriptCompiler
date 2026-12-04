// -mm=own, TSLANG 236: a result read through `this.h.f` ends when a call replaces `this.h`, the place
// it is read through.
class F { v = 2.0; }
class H { f: F = new F(); }
class T { h: H = new H(); get(): F { return this.h.f; } reset() { this.h = new H(); } }
function run(t: T): number { const f = t.get(); t.reset(); return f.v; }
function main() { print(run(new T())); }

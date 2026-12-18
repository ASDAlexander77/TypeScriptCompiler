// a Box<number> stored in a Box<any>: its T is held unboxed, the other's boxed - an error, not a crash (#1917)
class Box<T> { constructor(public v: T) {} }
function mk(): Box<number> { const b = new Box<number>(5); return b; }
function main() {
    let b = new Box<any>("s");
    b = mk();
    print(b.v);
}

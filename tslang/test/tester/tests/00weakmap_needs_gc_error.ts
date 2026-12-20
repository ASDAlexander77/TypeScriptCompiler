// WeakMap and WeakSet are built on the garbage collector's weak links: under another memory model `new WeakMap()` is
// refused saying so (#1973), not with an error inside the library's code.
function main() {
    const cache = new WeakMap<object, number>();
    const k = {};
    cache.set(k, 1);
    print(cache.get(k));
}

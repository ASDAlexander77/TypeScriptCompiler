// A conditional type over a type that may be undefined (`number | undefined`, held as an optional type): `undefined
// extends V` is true of it, and a type extends it if it extends its element (#1989: `undefined extends V` was false).
type A<V> = undefined extends V ? string : number;
type B<V> = [undefined] extends [V] ? string : number;
type D<V> = [V] extends [NonNullable<V>] ? number : string;
type E<V> = [V] extends [number | undefined] ? string : number;

function probe<V>(): string {
    let r = "";
    r += __fits<string, A<V>>("") ? "A" : "-";
    r += __fits<string, B<V>>("") ? "B" : "-";
    r += __fits<string, D<V>>("") ? "D" : "-";
    r += __fits<string, E<V>>("") ? "E" : "-";
    return r;
}

function main() {
    assert(probe<number | undefined>() == "ABDE", "number | undefined");
    assert(probe<number>() == "---E", "number");
    assert(probe<string | undefined>() == "ABD-", "string | undefined");
    assert(probe<string>() == "----", "string");
    print("done.");
}

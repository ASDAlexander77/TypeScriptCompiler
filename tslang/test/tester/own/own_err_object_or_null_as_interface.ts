// an `object | null` read as an interface: it compiled, and crashed (#3119)
interface I { a: string }
function read(o: object | null) {
    if (o) print((o as I).a);
}
read({ a: "q" + 1 });

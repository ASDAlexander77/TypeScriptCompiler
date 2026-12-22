// JSON.stringify of unions that hold a dictionary, one of them recursive (#2118), and Object.values of a record of a
// union (#2123: each value was given twice, or threw)
type Json = string | number | Json[] | { [k: string]: Json };

class Box { constructor(public v: number) {} }
function boxOf(x: string | Box) { return (x as Box).v; }

type Objects<T> = T extends string | any[] ? never : T;
type IsNever<T> = [T] extends [never] ? string : number;

function main() {
    const j: Json = { a: [1, "x", { b: 2 }] };
    assert(JSON.stringify(j) == '{"a":[1,"x",{"b":2}]}', "a recursive union");

    const mixed: Record<string, string | string[]> = { a: "x", b: ["y"] };
    const values = Object.values(mixed);
    assert(values.length == 2, "one value for each key");
    assert(JSON.stringify(values) == '["x",["y"]]', "the values as JSON");
    // a union asserted to be the class among its members
    assert(boxOf(new Box(5)) == 5, "a class of a union with a string");
    // no member of a union is left: never, not an empty tuple
    const none: IsNever<Objects<string | string[]>> = "never";
    assert(none == "never", "a conditional type of none");
    print("done.");
}

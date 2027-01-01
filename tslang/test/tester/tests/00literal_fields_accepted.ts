// where an object literal may have fields its type has not, as in TypeScript (#2921): asserted, spread, given through a variable,
// returned by a function with no written result, for a type parameter, `{}`, `object`, `any`, a union's members
type P = { a: number; b?: string };
interface Empty { }
interface Sub extends Empty { a: number }
class Base { a: number = 1; }
class Derived extends Base { b?: string; get c() { return 1; } m() { return 2; } }

function id<T>(v: T): T { return v; }
function con<T extends { a: number }>(v: T): T { return v; }
function two<T>(a: T, b: T): T { return a; }
function cb(f: () => P): number { return f().a; }
function em(o: {}): number { return 1; }
function un(o: P | number | string[]): number { return typeof o == "number" ? o : 0; }
function part(o: { a?: number; b?: string }): number { return o.a ?? -1; }
function pick(o: { [K in keyof P as K]: P[K] }): number { return o.a; }

class Box<T> { constructor(public v: T) { } }

function main() {
    const asserted = { a: 1, z: 1 } as P;
    const spread: P = { a: 2, ...{ z: 1 } };
    const wide = { a: 3, z: 1 };
    const through: P = wide;
    print(asserted.a, spread.a, through.a);

    const arrow: () => P = () => ({ a: 4, z: 1 });
    print(arrow().a, cb(() => ({ a: 5, z: 1 })), cb(() => { return { a: 6, z: 1 }; }));
    print(id({ a: 7, z: 8 }).z, con({ a: 9, z: 10 }).z);



    const none: {} = { z: 1 };
    const obj: object = { z: 1 };
    print(em({ z: 1 }), none != null, obj != null);

    const s: Sub = { a: 17 };
    print(s.a, un({ a: 1, b: "x" }), un(18), part({ b: "x" }), part({ a: 19 }), pick({ a: 20 }));
    print(new Box({ a: 21, z: 22 }).v.z);

    const list: P[] = [...[1, 2].map((x) => ({ a: x, z: 1 }))];
    print(list.length, list[1].a);
    print("done.");
}

main();

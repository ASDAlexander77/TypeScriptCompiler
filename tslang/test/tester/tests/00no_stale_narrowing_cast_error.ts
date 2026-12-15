// A program failing for its own reason reports that reason alone (#1473). A type guard narrowing an `object`
// to a class (`isOf<A, object>(x)`) is not made - an `object` carries no type information - and its failed
// cast is no error of the program's. The cast's error stayed postponed and was printed, at the guard's argument,
// whenever the program failed for any other reason.

function isOf<V extends T, T>(t: T): t is V {
    return true;
}

class A {
    a = 1;
}

function main() {
    const x: object = new A();
    if (isOf<A, object>(x)) {
        print("A");
    }

    const n: number = "not a number";
}

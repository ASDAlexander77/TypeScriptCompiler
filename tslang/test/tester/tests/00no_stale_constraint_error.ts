// A program failing for its own reason reports that reason alone (#1470). A constraint naming a type
// parameter after it (`V extends T, T`, as the default library's `__is` is declared) was read before T was
// known while the call's type arguments were zipped: "can't find type by name: T" stayed postponed and was
// printed, at the function's declaration, whenever the program failed for any other reason.

function isOf<V extends T, T>(t: T): t is V {
    return true;
}

class A {
    a = 1;
}

class B extends A {
    b = 2;
}

function main() {
    const x: A = new B();
    if (isOf<B, A>(x)) {
        print("B");
    }

    const n: number = "not a number";
}

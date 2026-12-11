// a namespace's code runs where the namespace is in the code around it, as in JavaScript (#1193)
// (the nested namespaces name Program.order in full: a bare outer name is not found from one, #1218)
namespace Program {
    export let order = "";

    order += "a";
    namespace Outer {
        Program.order += "b";
        export namespace Inner {
            Program.order += "c";
            namespace Deepest {
                Program.order += "d";
            }
            Program.order += "e";
        }
        Program.order += "f";
    }
    order += "g";

    // a namespace with no code of its own
    namespace Quiet {
        namespace Loud {
            Program.order += "h";
        }
    }

    // a `var` declared by a block of the namespace's code (TSLANG 173): the code made before the declarations are
    // tried again; the namespace in it still runs, once
    namespace WithBlockVar {
        for (var i = 0; i < 1; i++) {
            Program.order += "i";
        }
        export function count() { return i; }
        namespace After {
            Program.order += "j";
        }
    }

    // `namespace A.B { ... }`: B's code runs where A is
    namespace Dotted.Name {
        Program.order += "k";
    }

    order += "l";
}

// a global's initializer and a class's static after a namespace see what its code did
namespace A {
    export let v = 1;
    v = 2;
}
namespace B {
    export const w = A.v;
}
class C {
    static s = A.v;
}
namespace Values {
    namespace In {
        export let v = 1;
        v = 2;
    }
    export const w = In.v;
}

function main() {
    print(Program.order);
    assert(Program.order == "abcdefghijkl", "namespaces run where they are, once each");
    assert(Program.WithBlockVar.count() == 1, "the namespace's var");
    assert(B.w == 2 && C.s == 2, "a global and a static after a namespace");
    assert(Values.w == 2, "a global after a nested namespace");
    print("done.");
}

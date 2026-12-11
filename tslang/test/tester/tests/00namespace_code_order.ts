// a namespace's code runs where the namespace is in the code around it, as in JavaScript (#1193)
let order = "";

order += "a";
namespace Outer {
    order += "b";
    export namespace Inner {
        order += "c";
        namespace Deepest {
            order += "d";
        }
        order += "e";
    }
    order += "f";
}
order += "g";

// a namespace with no code of its own runs the code of the one in it
namespace Quiet {
    namespace Loud {
        order += "h";
    }
}

// a `var` declared by a block of the namespace's code (TSLANG 173): the code made before the declarations are
// tried again; the namespace in it still runs, once
namespace WithBlockVar {
    for (var i = 0; i < 1; i++) {
        order += "i";
    }
    export function count() { return i; }
    namespace After {
        order += "j";
    }
}

// `namespace A.B { ... }`: B's code runs where A is
namespace Dotted.Name {
    order += "k";
}

order += "l";

function main() {
    print(order);
    assert(order == "abcdefghijkl", "namespaces run where they are, once each");
    assert(WithBlockVar.count() == 1, "the namespace's var");
    print("done.");
}

// a namespace nested in another names the outer one's variables, functions and types unqualified (#1218)
namespace P {
    export let order = "";
    let hidden = 10;
    function five() { return 5; }
    interface I { a: number }
    enum E { X = 3 }
    class C { v = 7 }
    let shadowed = 1;

    namespace Q {
        order += "b";
        export const sum = hidden + five();
        export const i: I = { a: 1 };
        export const e = E.X;
        export const c = new C().v;
        let shadowed = 2;
        export const seen = shadowed;
    }

    export namespace R {
        export function g() { order += "c"; return hidden; }
        export namespace S {
            export function deep() { return hidden + E.X; }
        }
    }

    namespace A.B { order += "d"; }

    export const sum = Q.sum;
    export const types = Q.i.a + Q.e + Q.c;
    export const seen = Q.seen;
    export const outer = shadowed;
}

function main() {
    assert(P.R.g() == 10, "a function of a nested namespace");
    assert(P.order == "bdc", "assigned from nested namespaces");
    assert(P.sum == 15, "a local variable and a function");
    assert(P.types == 11, "an interface, an enum and a class");
    assert(P.seen == 2 && P.outer == 1, "an inner name shadows the outer one");
    assert(P.R.S.deep() == 13, "two levels down");
    print("done.");
}

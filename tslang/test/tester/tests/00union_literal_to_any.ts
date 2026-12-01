// A union of literals of one type (`c ? 2 : 3` is `2 | 3`) given to `any`: it is that type's value, not a pointer,
// and its box was tagged by testing it for null ("'llvm.icmp' op requires all operands to have the same type")
function one(a: any) { return typeof a; }
function rest(...args: any[]) { return args.length; }
function asAny(c: boolean): any { return c ? 2 : 3; }

function main() {
    for (let i = 0; i < 2; i++) {
        const c = i == 0;
        const x: any = c ? 2 : 3;
        assert(x == (c ? 2 : 3), "const any");
        assert(one(c ? 2 : 3) == one(2), "parameter: boxed as its literals are");
        assert(rest(1, c ? 2 : 3) == 2, "rest");
        assert(asAny(c) == (c ? 2 : 3), "returned");
        const s: any = c ? "a" : "b";
        assert(s == (c ? "a" : "b"), "strings");
    }

    print("done.");
}

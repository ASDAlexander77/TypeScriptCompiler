// #1501, run with --strict-null-checks=false: `A | B | null` holds null in its members' own pointers
type Candidate = { mode: "a"; output: number } | { mode: "b" };

class A { x = 1; }
class B { y = "b"; }

function isNull(v: A | B | null) { return v === null; }

function main() {
    let last: Candidate | null = null;
    assert(last === null, "declared null");
    last = { mode: "b" };
    assert(last !== null, "given an object");
    last = null;
    assert(last === null, "assigned null");

    let v: A | B | null = null;
    assert(v === null, "class union null");
    v = new B();
    assert(v !== null, "class union B");
    assert(isNull(null) && !isNull(new A()), "null argument");

    print("done.");
}

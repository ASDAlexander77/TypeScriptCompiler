// The same string join twice in one function, each a new string released on its own. Two joins of the same
// constants (`"" + {}` is "" + "[object Object]") were merged into one string, which was then released twice (caught by
// the wasm heap under -mm=rc, release programs); they are a constant now. Joins of the same values made at run time too.
function joinTwice(a: string, b: string) {
    assert(a + b == "xy", "1");
    assert(a + b == "xy", "2");
    const s1 = a + b;
    const s2 = a + b;
    assert(s1 == s2, "3");
    print(a + b, a + b);
}

function fromLocal() {
    let v = "q";
    v = v + "1";
    assert("" + v == "q1", "4");
    assert("" + v == "q1", "5");
    assert(`${v}` == "q1" && `${v}` == "q1", "6");
}

function fromObject() {
    const o = { a: 1 };
    assert("" + o == "[object Object]", "7");
    assert("" + o == "[object Object]", "8");
    const t: [number, string] = [1, "a"];
    assert("" + t == "1,a", "9");
    assert("" + t == "1,a", "10");
}

function main() {
    joinTwice("x", "y");
    fromLocal();
    fromObject();
    print("done.");
}

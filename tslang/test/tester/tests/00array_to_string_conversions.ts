// TSLANG_ISSUES 263: an array given for a string is an error, but where TypeScript converts it - a template,
// `+` with a string, String(x), a string-typed `any` - it still becomes its joined text
function len(s: string): int {
    return s.length;
}

class Named {
    toString() {
        return "named";
    }
}

function main() {
    const names: string[] = ["a", "b"];
    const t = `${names}`;
    assert(t == "a,b", "template");
    const p = "" + names;
    assert(p == "a,b", "plus");
    assert(len(`${names}`) == 3, "template argument");
    const n = new Named();
    assert(`${n}` == "named", "class template");
    assert("" + n == "named", "class plus");
    print("done.");
}

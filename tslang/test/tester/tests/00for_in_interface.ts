// for-in and Object.keys of an interface value: the keys of the object it holds, not the interface's alone (#1663).
// Not under -mm=own, which reads no value by key
interface Named {
    a: number;
    b: string;
}

interface Other {
    b: string;
}

class Plain implements Named {
    a: number = 1;
    b = "t";
    extra = true;
    private hidden = 5;
    size() {
        return 2;
    }
}

class Derived extends Plain {
    more = "m";
}

function keys(x: Named): string {
    let s = "";
    for (const k in x) s += k + ",";
    return s;
}

function keysOfOther(x: Other | null): string {
    let s = "";
    for (const k in x) s += k + ",";
    return s;
}

function first(x: Named): string {
    for (const k in x) {
        if (k == "a") continue;
        return k;
    }

    return "";
}

function readAll(x: any): string {
    let s = "";
    for (const k in x) s += k + "=" + x[k] + ",";
    return s;
}

function main() {
    const wide = { a: 1.5, b: "t", c: "more" };
    assert(keys({ a: 1, b: "t" }) == "a,b,");
    assert(keys(wide) == "a,b,c,");
    assert(keys(new Plain()) == "a,b,extra,");
    assert(keys(new Derived()) == "a,b,extra,more,");
    assert(first(wide) == "b");

    const named: Named = wide;
    assert(keysOfOther(named) == "a,b,c," && keysOfOther(null) == "");
    assert(Object.keys(named).length == 3 && Object.keys(named)[2] == "c");
    assert(readAll(named) == "a=1.5,b=t,c=more,");

    let n = 0;
    for (let i = 0; i < 100; i++) {
        const x: Named = i % 2 == 0 ? new Plain() : { a: i, b: "n" + i };
        for (const k in x) n += k.length;
    }

    assert(n == 450);
    print("done.");
}

main();

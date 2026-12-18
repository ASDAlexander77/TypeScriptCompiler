// `a.with(i, v)` (#1784), `m?.join()` of a `T[] | null` (#1788), `p.split("=") as [string, string]` (#1791), `new Set(text)`
// (#1780), `flat(n)` (#1783) and `flat()` of arrays of two kinds (#1785), String of an abstract class's value (#1775)

abstract class Fee {
    abstract fee(): number;
}

class Named extends Fee {
    fee() {
        return 1;
    }

    toString() {
        return "named";
    }
}

class Plain extends Fee {
    fee() {
        return 2;
    }
}

function found(text: string): string[] | null {
    return text.length ? text.split(",") : null;
}

function main() {
    assert([1, 2, 3].with(1, 9).join() == "1,9,3", "with");
    const a = [1, 2];
    assert(a.with(-1, 5).join() == "1,5" && a.join() == "1,2", "with a negative index, a copy");

    assert(found("a,b")?.join("|") == "a|b", "?.join of an array");
    assert(found("")?.join("|") === undefined, "?.join of null");

    const kv = "a=1".split("=") as [string, string];
    assert(kv[0] == "a" && kv[1] == "1", "split as a tuple");
    const m = new Map("a=1;b=2".split(";").map(p => p.split("=") as [string, string]));
    assert(m.get("b") == "2" && m.size == 2, "a map of the pairs");

    const letters = new Set("banana");
    assert(letters.size == 3 && Array.from(letters).join("") == "ban", "a set of characters");

    assert([[[1, 2]], [[3]]].flat(2).join() == "1,2,3", "flat(2)");
    assert([1, [2, [3, [4]]]].flat(2).length == 4, "flat(2) of mixed levels");
    assert([[1], [2, [3]]].flat().length == 3, "flat of arrays of two kinds");

    const fees: Fee[] = [new Named(), new Plain()];
    assert(String(fees[0]) == "named" && `${fees[0]}` == "named", "the subclass's toString");
    assert(String(fees[1]) == "[object Object]", "none");

    print("done.");
}

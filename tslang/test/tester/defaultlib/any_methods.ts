// the methods of an array, a string and a number called on an `any` that holds one (#1749)
class Own {
    find(k: string) {
        return "found " + k;
    }

    join() {
        return "own join";
    }
}

let calls = 0;
function numbers(): any {
    calls++;
    return [3, 1, 2];
}

function text(v: any) {
    return "" + v;
}

function errorOf(f: () => void) {
    try {
        f();
    } catch (e) {
        return (e as Error).name;
    }

    return "none";
}

function main() {
    const a: any = [1, 2, 3];
    assert(text(a.join("-")) == "1-2-3", "join");
    assert(text(a.map((x: any) => x * 2).join()) == "2,4,6", "map");
    assert(a.every((x: any) => x > 0) && !a.some((x: any) => x > 3), "every, some");
    assert(a.slice(1).length == 2 && a.indexOf(2) == 1 && a.includes(3) && a.at(-1) == 3, "slice, indexOf, includes, at");

    const k = 10;
    let total = 0;
    a.forEach((x: any, i: number) => {
        total += x * k + i;
    });
    assert(total == 63, "forEach");

    const users: any = [{ id: 1, on: true }, { id: 2, on: false }, { id: 3, on: true }];
    assert(text(users.filter((u: any) => u.on).map((u: any) => u.id).join("|")) == "1|3", "a chain");
    assert(numbers().reduce((x: any, y: any) => x + y, 0) == 6 && calls == 1, "called once");

    // an array made in its box keeps its elements after a method was called on it: under rc it was freed there
    for (let i = 0; i < 20; i++) {
        const other: any = [{ id: 100 }, { id: 200 }, { id: 300 }];
        assert(text(users.map((u: any) => u.id).join("|")) == "1|2|3", "the array is kept");
        assert(text(other.map((u: any) => u.id).join("|")) == "100|200|300", "another one");
    }

    const s: any = "a,b,c";
    assert(s.split(",").length == 3 && s.indexOf("b") == 2 && !s.includes("z"), "a string");
    assert(text(s.toUpperCase()) == "A,B,C" && text(s.slice(2, 3)) == "b", "a string's text");
    const n: any = 3.14159;
    assert(text(n.toFixed(2)) == "3.14", "a number");

    // an object's own methods of those names
    const own: any = new Own();
    assert(text(own.find("q")) == "found q" && text(own.join()) == "own join", "its own");
    assert(errorOf(() => {
        const o: any = { v: 1 };
        o.map((x: any) => x);
    }) == "TypeError", "an object has none");
    print("done.");
}

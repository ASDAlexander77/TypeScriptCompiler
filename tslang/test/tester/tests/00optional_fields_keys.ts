// An optional field an object was not given is no key of it (#1696), and Object.assign keeps what the target has (#1688)

type Options = { name: string, size?: number, tag?: string };

function joined(texts: string[]) {
    let result = "";
    for (const text of texts) result += text + ";";
    return result;
}

function testKeys() {
    const o: Options = { name: "n" };
    assert(joined(Object.keys(o)) == "name;", "keys");
    assert(Object.values(o).length == 1, "values");
    let walked = "";
    for (const key in o) walked += key;
    assert(walked == "name", "for...in");
    assert(!("size" in o) && "name" in o, "in");

    const p: Options = { name: "p", size: 0 };
    assert(joined(Object.keys(p)) == "name;size;", "keys of a given one");
    walked = "";
    for (const key in p) walked += key + ";";
    assert(walked == "name;size;", "for...in of a given one");
    assert("size" in p && !("tag" in p), "in of a given one");
}

type Partial<T> = { [K in keyof T]?: T[K] };

function update(target: { x: number, y: number }, change: Partial<{ x: number, y: number }>) {
    Object.assign(target, change);
}

function testAssign() {
    const point = { x: 1, y: 2 };
    update(point, { y: 5 });
    assert(point.x == 1 && point.y == 5, "a Partial keeps the rest");
    update(point, { x: 0 });
    assert(point.x == 0 && point.y == 5, "a zero is given");
}

testKeys();
testAssign();
print("done.");

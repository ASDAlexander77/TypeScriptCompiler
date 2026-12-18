// USER RULINGS 2026-12-18: JSON.parse gives an `any` (#1782); push and the other methods that change an array work on an
// `any` that holds one (#1773); Object.freeze freezes an object of fixed fields (#1787); a string is walked by its
// characters (#1777); a base method its subclass overrides returns a number (#1781)

class Shape {
    area() {
        return 0;
    }
}

class Circle extends Shape {
    constructor(private r: number) {
        super();
    }

    area() {
        return Math.PI * this.r * this.r;
    }
}

function main() {
    const o = JSON.parse('{"a":1,"b":[true,null,"s"],"c":{"d":2.5}}');
    assert(o.a == 1 && o.c.d == 2.5 && o.b.length == 3 && o.b[2] == "s", "fields by name");
    assert(JSON.stringify(o) == '{"a":1,"b":[true,null,"s"],"c":{"d":2.5}}', "and back");
    const list = JSON.parse("[1, 2]");
    assert(list.length == 2, "an array");

    const ints: any = [1, 2];
    ints.push(3);
    assert(ints.length == 3, "push on an any of ints");
    const strings: any = ["b", "a"];
    strings.sort();
    assert(strings[0] == "a", "sort on an any of strings");
    assert(strings.pop() == "b" && strings.length == 1, "pop");
    const anys: any = [];
    anys.push("x");
    anys.unshift(1);
    assert(anys.length == 2 && anys[0] == 1, "unshift on an any of anys");

    const frozen = Object.freeze({ x: 1 });
    assert(Object.isFrozen(frozen) && !Object.isFrozen({ y: 1 }), "isFrozen");
    let threw = false;
    try {
        (frozen as { x: number }).x = 2;
    } catch (e) {
        threw = true;
    }

    assert(threw && frozen.x == 1, "a write to a frozen object throws");
    const open = { x: 1 };
    open.x = 2;
    assert(open.x == 2, "an object not frozen is written");

    const text = "h\u00e9llo \u65e5\u672c";
    assert([...text].length == 8, "spread by characters");
    let walked = 0;
    for (const c of text) {
        walked++;
    }

    assert(walked == 8 && Array.from(text).length == 8 && new Set(text).size == 7, "for...of, Array.from, Set");

    const shapes: Shape[] = [new Circle(1), new Shape()];
    assert(shapes[0].area() > 3.14 && shapes[0].area() < 3.15, "the override's fraction");
    assert(new Circle(1).area() > 3.14 && shapes[1].area() == 0, "through the class itself");

    print("done.");
}

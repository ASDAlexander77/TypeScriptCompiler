// `filter` with a type predicate gives what the predicate says (#1607), each element narrowed as a test narrows it. Not under
// -mm=own, which hands no element that owns something on twice
class Cat {
    lives = 9;
}

class Dog {
    name = "dog";
}

type Shape = { kind: "a", x: number } | { kind: "b", y: string };

function isText(v: number | string): v is string {
    return typeof v === "string";
}

function main() {
    let text = "";
    for (const t of [1, "a" + 1, "bc"].filter(isText)) {
        text += t.length;
    }

    const pets: (Cat | Dog)[] = [new Cat(), new Dog()];
    for (const c of pets.filter((v): v is Cat => v instanceof Cat)) {
        text += c.lives;
    }

    for (const d of pets.filter((v): v is Dog => v instanceof Dog)) {
        text += d.name;
    }

    const shapes: Shape[] = [{ kind: "a", x: 1 }, { kind: "b", y: "q" }];
    for (const s of shapes.filter((v): v is { kind: "b", y: string } => v.kind === "b")) {
        text += s.y;
    }

    const maybe: (Cat | null)[] = [new Cat(), null];
    for (const c of maybe.filter((v): v is Cat => v !== null)) {
        text += c.lives;
    }

    assert(text == "229dogq9", text);
    print("done.");
}

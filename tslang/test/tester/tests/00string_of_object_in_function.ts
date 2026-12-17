// String(obj) in a function whose result is found from its body (#1704)

class Person {
    constructor(private name: string) {
    }

    toString() {
        return "<" + this.name + ">";
    }
}

class Tagged {
    get [Symbol.toStringTag]() {
        return "tag";
    }
}

const text = (p: Person) => String(p);

function twice(p: Person) {
    const s = String(p);
    return s + s;
}

const tag = (t: Tagged) => String(t);

assert(text(new Person("a")) == "<a>", "an arrow");
assert(twice(new Person("b")) == "<b><b>", "a function");
assert(tag(new Tagged()) == "tag", "a toStringTag");
print("done.");

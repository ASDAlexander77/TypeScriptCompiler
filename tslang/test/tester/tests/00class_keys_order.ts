// The keys of a class's object are in JavaScript's order: its constructor's parameter properties before its other
// fields - they are assigned before the field initializers run - and a base's keys before its own (#2599). They were
// in the order of the declarations, the parameter properties where the constructor is.

class Base {
    b = 1;

    constructor(public first: string) {
    }
}

class User extends Base {
    secret = 7;
    tags = ["a", "b"];

    constructor(public name: string, public age: number) {
        super("f");
    }
}

// the constructor first: as declared
class Early {
    constructor(public p: number) {
    }

    q = 2;
}

// no parameter property: as declared
class Plain {
    x = 1;
    y: number = 2;

    constructor(z: number) {
        this.y = z;
    }
}

function keysOf<T>(value: T): string {
    let s = "";
    for (const key in value) {
        s += key + ";";
    }

    return s;
}

function joined(keys: string[]): string {
    let s = "";
    for (let i = 0; i < keys.length; i++) {
        s += (i > 0 ? "," : "") + keys[i];
    }

    return s;
}

function main() {
    const u = new User("u", 3);
    assert(keysOf(u) == "first;b;name;age;secret;tags;", "for...in");
    assert(joined(Object.keys(u)) == "first,b,name,age,secret,tags", "Object.keys");

    // the fields are where they were: what is read by name is what was written
    assert(u.first == "f" && u.b == 1 && u.name == "u" && u.age == 3 && u.secret == 7 && u.tags.length == 2);
    u.name = "v";
    u.secret = 8;
    assert(u.name == "v" && u.secret == 8 && u.age == 3);

    assert(keysOf(new Early(1)) == "p;q;");
    assert(keysOf(new Plain(5)) == "x;y;");
    assert(keysOf(new Base("x")) == "first;b;");

    // through a value of type any: the same order
    if (__MEMORY_MODEL__ !== "own") {
        const a: any = u;
        let s = "";
        for (const key in a) {
            s += key + ";";
        }

        assert(s == "first;b;name;age;secret;tags;", "any");
        assert(joined(Object.keys(a)) == "first,b,name,age,secret,tags", "Object.keys of any");
        const b: Base = u;
        const viaBase: any = b;
        assert(joined(Object.keys(viaBase)) == "first,b,name,age,secret,tags", "held as its base");
    }

    print("done.");
}

main();

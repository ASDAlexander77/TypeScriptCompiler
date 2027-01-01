// an interface value read by the type of the object it holds (`__read_held_object`), as the default library's
// JSON.stringify does it under -mm=own (#1740)
interface Named {
    name: string;
}

interface Sized extends Named {
    size: number;
}

interface Tree {
    label: string;
    children: Tree[];
}

interface Other {
    other: number;
}

class User {
    private id = 7;
    tags = ["a", "b"];

    constructor(public name: string) {
    }
}

class Plain implements Named {
    constructor(public name: string) {
    }
}

class Derived extends Plain {
    more = "m";
}

class Crate<T> {
    constructor(public name: string, public content: T) {
    }
}

class Unrelated implements Other {
    other: number = 1;
}

namespace Text {
    export function ofValue<T>(value: T): string {
        if (typeof value == "string") {
            return "'" + <string>value + "'";
        } else if (typeof value == "number") {
            return `${value}`;
        } else if (typeof value == "array") {
            let s = "[";
            for (const element of value) {
                s += ofValue(element) + ",";
            }

            return s + "]";
        } else if (typeof value == "interface") {
            return __read_held_object<string>(value, ofValue);
        } else {
            let s = "{";
            for (const key in value) {
                s += key + ":" + ofValue(value[key]) + ",";
            }

            return s + "}";
        }
    }

    // `given` by its own type: the branch of a `typeof` may know its kind only
    function ofMember<T>(value: T): string {
        const given: T = value;
        if (typeof value == "interface") {
            return __read_held_object<string>(given, ofValue);
        } else {
            return `${value}`;
        }
    }

    export function ofEach<T>(list: T[]): string {
        let s = "";
        for (const element of list) {
            s += ofMember(element) + ";";
        }

        return s;
    }
}

function make(n: number): Named {
    return n == 0 ? new User("made") : { name: "literal" + n, ...{ extra: n } };
}

function main() {
    const u: Named = new User("u");
    const textOfUser = Text.ofValue(u);
    print(textOfUser);
    assert(textOfUser == "{name:'u',id:7,tags:['a','b',],}", "a class's object");
    assert(Text.ofValue(u) == textOfUser && u.name == "u", "the object is only lent");

    const s: Sized = { name: "s", size: 2 };
    assert(Text.ofValue(s) == "{name:'s',size:2,}", "an object literal");
    const n: Named = s;
    assert(Text.ofValue(n) == "{name:'s',size:2,}", "through the interface it extends");

    const list: Named[] = [make(0), make(1), make(2)];
    let all = "";
    for (let i = 0; i < 3; i++) {
        all += Text.ofValue(list[i]);
    }

    print(all);
    assert(all == "{name:'made',id:7,tags:['a','b',],}{name:'literal1',extra:1,}{name:'literal2',extra:2,}", "returned");

    const tree: Tree = { label: "r", children: [{ label: "a", children: [] }, { label: "b", children: [{ label: "c", children: [] }] }] };
    print(Text.ofValue(tree));
    assert(Text.ofValue(tree) == "{label:'r',children:[{label:'a',children:[],},{label:'b',children:[{label:'c',children:[],},],},],}", "a tree");

    const plain: Named = new Plain("p");
    const derived: Named = new Derived("d");
    const texts: Named = new Crate<string>("c", "s");
    const numbers: Named = new Crate<number[]>("c", [1.5]);
    print(Text.ofValue(plain), Text.ofValue(derived), Text.ofValue(texts), Text.ofValue(numbers));
    assert(Text.ofValue(plain) == "{name:'p',}" && Text.ofValue(derived) == "{name:'d',more:'m',}", "a base's and its subclass's");
    assert(Text.ofValue(texts) == "{name:'c',content:'s',}" && Text.ofValue(numbers) == "{name:'c',content:[1.5,],}", "a generic class's");

    const either: (number | Named)[] = [1, u, 2];
    assert(Text.ofEach(either) == "1;" + textOfUser + ";2;", "in a union");
    const none: (number | string)[] = [1, "a"];
    assert(Text.ofEach(none) == "1;a;", "a union without an interface");

    const o: Other = new Unrelated();
    assert(o.other == 1);
    print("done.");
}

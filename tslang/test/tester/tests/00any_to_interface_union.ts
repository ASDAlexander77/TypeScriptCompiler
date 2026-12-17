// An `any` cast to a union with an interface in it (#1700)

interface Named {
    name: string;
}

class Counter {
    n = 1;
}

class Person implements Named {
    name = "p";
}

function describe(value: any): string {
    const v = <Named | Counter>value;
    return v instanceof Counter ? "counter" : (<Named>v).name;
}

function text(value: any): string {
    const v = <Named | string>value;
    return typeof v == "string" ? v : v.name;
}

const named: Named = new Person();
assert(describe(new Counter()) == "counter", "the class");
assert(describe(named) == "p", "the interface");
assert(text("s") == "s" && text(named) == "p", "with a string");
assert(text(new Person()) == "p", "a class that implements it");

const list = [named, { name: "m", size: 2 }];
const anyList: any = list;
assert(anyList[1].name == "m" && anyList.length == 2, "an array of them");
print("done.");

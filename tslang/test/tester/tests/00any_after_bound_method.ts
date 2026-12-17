// An object read through `any` after one of its methods was taken as a value: its type's descriptor, made for the bound
// method first, had no keys under -mm=rc (#1703)

class Person {
    name = "p";

    describe() {
        return this.name + "!";
    }
}

const person = new Person();
const describe = person.describe;
assert(describe() == "p!", "the method");
assert((person as any).name == "p", "a field");
const box: any = person;
assert(box.name == "p", "in a variable");
print("done.");

// An `any` that holds an array of objects, given as an array of an object type or an interface laid out in another way: each
// element is read as one of it. They were read as they lay, garbage or a crash

interface Named { name: string }
class Person implements Named { constructor(public age: number, public name: string) { } }

function main() {
    const a: any = [{ n: 5, s: "a" }, { n: 6, s: "b" }];
    const texts: { s: string }[] = a;
    assert(texts.length == 2 && texts[0].s == "a" && texts[1].s == "b", "fewer fields");
    const nums: { n: number }[] = a;
    assert(nums[1].n == 6, "an integer read as a number");
    const either: { n: string | number }[] = a;
    assert(either[0].n === 5, "a union");
    const boxed: { n: any }[] = a;
    assert(boxed[0].n == 5, "an any");

    const people: any = [new Person(1, "x"), new Person(2, "y")];
    const named: Named[] = people;
    assert(named.length == 2 && named[1].name == "y", "class objects as an interface");
    const same: Person[] = people;
    assert(same[0].age == 1, "as what they are");

    const none: any = [];
    const empty: { s: string }[] = none;
    assert(empty.length == 0, "an empty array");
}

main();
print("done.");

// An `any` given to a `T | null`, a `T | undefined` or both is what it holds, or nothing: it was read as a T whatever it is.
// A null was 0 in a `number | null`, and an object, an array or a function crashed or read garbage

type Point = { x: number; y: number };
interface Named { name: string }
class Person implements Named { constructor(public name: string) { } }

function num(v: any): number | null { return v; }
function str(v: any): string | undefined { return v; }
function flag(v: any): boolean | null | undefined { return v; }
function point(v: any): Point | null { return v; }
function list(v: any): number[] | null { return v; }
function texts(v: any): string[] | undefined { return v; }
function named(v: any): Named | null { return v; }
function person(v: any): Person | undefined { return v; }
function fn(v: any): ((n: number) => number) | null { return v; }

function main() {
    const none: any = null;
    assert(num(none) === null && num(5) === 5 && num(0) === 0, "number | null");
    assert(str(none) == null && str("s") === "s", "string | undefined");
    assert(flag(none) == null && flag(false) === false && flag(true) === true, "boolean | null | undefined");

    const p: any = { x: 1, y: 2 };
    assert(point(none) === null && point(p)!.y == 2, "an object type");
    const xs: any = [4, 5];
    assert(list(none) === null && list(xs)![1] == 5, "numbers");
    const ss: any = ["a", "b"];
    assert(texts(none) == null && texts(ss)!.length == 2 && texts(ss)![1] == "b", "strings");

    const who: any = new Person("ann");
    assert(named(none) === null && named(who)!.name == "ann", "an interface");
    assert(person(none) == null && person(who)!.name == "ann", "a class");
    const f: any = (n: number) => n + 1;
    assert(fn(none) === null && fn(f)!(2) == 3, "a function");

    let held: number | null = 1;
    held = none;
    assert(held === null, "assigned");
}

main();
print("done.");

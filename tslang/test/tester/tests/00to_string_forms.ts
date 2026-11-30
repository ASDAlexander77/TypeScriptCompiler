// String's form of a value, as JavaScript's toString (user ruling 2026-11-30; console.log and print print the
// inspect form instead, print_inspect_forms.ts): an array or a tuple is its elements joined by ",", an object
// "[object Object]" unless it has a toString of its own. The literal ones printed `[ 1, 2 ]` and `{ a: 1 }`, and
// a run-time array of objects held in `any` threw "Can't cast from any type".
function main() {
    // arrays, literal and made at run time
    assert("" + [1, 2] == "1,2", "a literal array");
    assert(`${[1, 2]}` == "1,2", "a literal array in a template");
    const a: number[] = [];
    a.push(3);
    a.push(4);
    assert("" + a == "3,4", "a run-time array");
    assert(<string>[1, [2, 3]] == "1,2,3", "an array in an array is joined too");

    // a tuple is an array
    const t: [number, string] = [1, "a"];
    assert("" + t == "1,a", "a tuple");

    // objects
    assert("" + { a: 1 } == "[object Object]", "an object literal");
    assert("" + {} == "[object Object]", "an empty object literal");
    const m = { a: 1, f() { return 1; } };
    assert("" + m == "[object Object]", "an object with a method");
    const c = { toString() { return "Hi"; } };
    assert("" + c == "Hi", "an object's own toString");

    // what an `any` holds, known at run time
    const o: any = { v: 1 };
    assert("" + o == "[object Object]", "an object in any");
    const xs: any[] = [{ v: 1 }, 2, "s"];
    const x0: any = xs;
    assert("" + x0 == "[object Object],2,s", "an array of objects in any");

    print("done.");
}

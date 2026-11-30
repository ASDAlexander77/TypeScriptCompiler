// String's form of a value, as JavaScript's toString (user ruling 2026-11-30; console.log and print print the
// inspect form instead, print_inspect_forms.ts): an array or a tuple is its elements joined by ",", an object
// "[object Object]" unless it has a toString of its own. The literal ones printed `[ 1, 2 ]` and `{ a: 1 }`.
// What an `any` holds: 00to_string_forms_any.ts.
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

    print("done.");
}

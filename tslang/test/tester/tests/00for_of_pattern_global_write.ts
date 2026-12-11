// a `for...of` with a pattern over a global array whose body writes another global, at the module's top level and
// in a function: under -mm=own the write was taken to free the element the pattern reads (#1208)
interface A {
    name: string;
    n: number;
}

let as: A[] = [{ name: "a1", n: 1 }, { name: "a2", n: 2 }];
let text = "";
let total = 0;

for (let { name, n } of as) {
    text += name;
    total += n;
}

function again() {
    for (const { name } of as) {
        text += name;
    }
}

function main() {
    again();
    assert(text == "a1a2a1a2", "names");
    assert(total == 3, "numbers");
    print("done.");
}

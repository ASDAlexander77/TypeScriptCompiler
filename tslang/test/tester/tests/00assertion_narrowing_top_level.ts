// An assertion function with a type (`asserts n is T`) called in the top-level code narrows what follows it, as in a
// function. The discovery pass declared the narrowed name in the outermost scope, and the module's generation then read
// the erased value: a crash, "operation's operand is unlinked", or a nonsense type (#1461)

let y: number | string = 0;
print(y);

declare function isNumberValue(n: any): asserts n is number;
function isNumber(n: any): asserts n is number {
    if (typeof n != "number") throw "not a number";
}

isNumber(y);
const twice = y * 2;

let z: number | string = 20;
function isOne(n: number | string): asserts n is number {
    if (typeof n != "number") throw "not a number";
}

isOne(z);
const sum = z + twice;

function main() {
    assert(twice == 0, "narrowed y");
    assert(sum == 20, "narrowed z");
    print("done.");
}

// An element stored at a negative index stops the program (GitHub #1151): a RangeError with the default library;
// before, the store went below the array's elements.
function main() {
    const n: number[] = [];
    for (let i = 0; i < 4; i++) n.push(i + 0.5);
    print("printed before", n.length);
    let k = -1;
    n[k] = 5;
    print("not reached");
}

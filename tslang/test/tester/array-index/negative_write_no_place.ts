// An element stored at a negative index of an array with no place to grow (`(c ? a : b)[k] = v`) stops the
// program, as a store through a place does (GitHub #1151).
function main() {
    const a = [1, 2];
    const b = [3, 4];
    let k = -1;
    const c = k < 0;
    print("printed before");
    (c ? a : b)[k] = 5;
    print("not reached");
}

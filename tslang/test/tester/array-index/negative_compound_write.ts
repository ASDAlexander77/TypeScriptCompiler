// `a[k] += v` at a negative index stops the program, as a store there does (GitHub #1151).
class H {
    a: number[] = [1, 2];
}

function main() {
    const h = new H();
    print("printed before");
    let k = -3;
    h.a[k] += 5;
    print("not reached");
}

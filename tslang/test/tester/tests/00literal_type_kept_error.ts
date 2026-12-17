// #1763: a variable given a value of a written literal type keeps that type
type Rate = 1.25 | 2.1;
function f(b: boolean) {
    const y: Rate = b ? 1.25 : 2.1;
    let x = y;
    x = 7.5;
    return x;
}
function main() {
    print(f(false));
}

// two parameters of one name: an error, as in strict JavaScript and tsc (#1906)
function f(a: number, a: number) {
    return a;
}

function main() {
    print(f(1, 2));
}

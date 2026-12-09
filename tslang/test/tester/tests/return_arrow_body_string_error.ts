// An arrow whose body is a string, typed to return a number, is an error (TS2322).
function main() {
    const f = (): number => "s";
    f();
}

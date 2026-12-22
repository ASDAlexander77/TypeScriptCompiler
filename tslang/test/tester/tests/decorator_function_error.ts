// A function as a decorator: an error that names it (it was left out, and the program ran without it, #2182). The
// decorators of the compiler and of the default library (@dllimport, @final, ...) are not functions, and stay.
function logged(target: any, key: string) { }

class A {
    @logged m(a: number) { return a; }
}

function main() {
    new A().m(3);
}

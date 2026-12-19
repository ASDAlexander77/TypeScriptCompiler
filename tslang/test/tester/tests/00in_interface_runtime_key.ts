// `"k" in x` of an interface that does not have k asks the object it holds, at run time (#1945): it was false, which
// broke the `in` type guard to an interface that extends it.
interface Greeter {
    greet(name: string): string;
}

interface Polite extends Greeter {
    thank(): string;
}

class En implements Polite {
    greet(n: string) {
        return n;
    }

    thank() {
        return "Thanks";
    }
}

class Plain implements Greeter {
    greet(n: string) {
        return "hi " + n;
    }
}

function isPolite(g: Greeter): g is Polite {
    return "thank" in g;
}

function main() {
    const g: Greeter = new En();
    assert("thank" in g, "a method of the object");
    assert("greet" in g, "a method of the interface");
    assert(isPolite(g), "type guard");
    assert(!isPolite(new Plain()), "not there");
    assert(!("nope" in g), "nothing of that name");
    print("done.");
}

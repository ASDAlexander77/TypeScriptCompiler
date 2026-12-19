// An object of a class is no object of an unrelated class it lacks a method of: a call on it ran the other class's
// method on it (#1928), and a set-like class given to a library Set's method crashed (#1916). tsc: "Property 'other'
// is missing in type 'A'".
class A {
    has(v: any) {
        return true;
    }
}

class B {
    has(v: number) {
        return false;
    }

    other() {
        return 1;
    }
}

function f(s: B) {
    return s.has(1);
}

function main() {
    print(f(new A()));
}

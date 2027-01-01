// Functions that each declare a class or an interface of the same name: a generic method asks the classes of its own scope (#3031)
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

function first(): string {
    interface IO<T> { map<U>(f: (v: T) => U): IO<U>; get(): T; }
    class A<T> implements IO<T> {
        v: T;
        constructor(v: T) { this.v = v; }
        map<U>(f: (v: T) => U): IO<U> { return new A<U>(f(this.v)); }
        get(): T { return this.v; }
    }
    const io: IO<number> = new A<number>(1);
    return io.map((v) => "k" + v).get();
}

function second(): number {
    interface IO<T> { map<U>(f: (v: T) => U): IO<U>; get(): T; }
    class A<T> implements IO<T> {
        w: T;
        constructor(v: T) { this.w = v; }
        map<U>(f: (v: T) => U): IO<U> { return new A<U>(f(this.w)); }
        get(): T { return this.w; }
    }
    const io: IO<string> = new A<string>("zzz");
    return io.map((v) => v.length).get();
}

function third(): number {
    class A { k = 5; }
    return new A().k;
}

same("scopes", `${first()} ${second()} ${third()}`, "k1 3 5");
print("done.");

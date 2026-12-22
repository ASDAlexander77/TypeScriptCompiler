// A class that holds locals of its function, made in a static member of its own, where they are not known (#2364)
function make(start: number) {
    class Counter {
        n = start;
        static of() { return new Counter(); }
    }

    return Counter.of().n;
}

print(make(1));

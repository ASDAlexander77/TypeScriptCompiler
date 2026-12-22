// A generic class declared in a function is made where it is used, so its members can't hold the function's locals:
// a field initializer that reads one is an error naming the variable.
function make(start: number) {
    class Counter<T> {
        value = start;
        constructor(public t: T) {}
    }

    return new Counter<string>("a").value;
}

function main() {
    print(make(1));
    print("done.");
}

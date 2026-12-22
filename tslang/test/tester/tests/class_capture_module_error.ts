// A class of the module can't extend one that holds locals of a function: nothing makes them for it (#2364)
function make(tag: string) {
    return class {
        show() { return tag; }
    };
}

class Derived extends make("a") {
}

print(new Derived().show());

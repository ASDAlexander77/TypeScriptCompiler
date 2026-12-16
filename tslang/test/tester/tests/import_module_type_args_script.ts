// a script: its names are the program's, at the top level

class L {
    other = "the script's";
}

class Box<T> {
    constructor(public x: T) {
    }
}

interface Holder<T> {
    held: T;
}

function wrap<T>(x: T) {
    return new Box<T>(x);
}

class Shape {
    n = 4;
}

function sides() {
    return new Shape().n;
}

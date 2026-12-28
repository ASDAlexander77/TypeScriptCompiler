// A class of the program that extends TypeError, whose only reader by key is in an object linked beside it
// (object_reader.ts): nothing here reads or boxes a TypeError. It has its keys as this module takes the adapter of
// RangeError, and one made here would throw a TypeError.
declare function show(e: Error): string;

class MyError extends TypeError {
    code = 42;
}

function check(n: number): void {
    if (n > 5) {
        throw new RangeError("big");
    }
}

check(1);
console.log(show(new MyError("a")));
console.log("ALL DONE");

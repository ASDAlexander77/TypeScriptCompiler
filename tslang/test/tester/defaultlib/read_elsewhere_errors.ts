import { readKey } from './read_elsewhere_errors_reader';

// A subclass of the default library's Error, read by key as an Error in another module, has its own keys (#2624)
class MyError extends Error {
    public code = 7;
}

class DeepError extends MyError {
    public more = "x";
}

function check(what: string, got: string, expected: string) {
    if (got != expected) {
        throw new Error(what + ": got " + got + ", expected " + expected);
    }
}

function main() {
    check("subclass", readKey(new MyError("m"), "code"), "true 7");
    check("its subclass", readKey(new DeepError("d"), "more"), "true x");
    check("its subclass, the base's", readKey(new DeepError("d"), "code"), "true 7");
    check("the message", readKey(new DeepError("d"), "message"), "true d");
    check("an Error", readKey(new Error("e"), "code"), "false undefined");
    try {
        throw new MyError("thrown");
    } catch (e) {
        check("caught", readKey(e as Error, "code"), "true 7");
    }

    console.log("done.");
}

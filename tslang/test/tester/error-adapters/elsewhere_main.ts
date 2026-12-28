// Subclasses of the library's Error read by key in another module, as an Error, one or two imports down. Nothing in
// elsewhere_middle.ts reads its MiddleError so: the driver generates that module a second time (generateReadElsewhere), and
// what is taken from the default library has to be taken then too.
import { MiddleError, throughMiddle, readerErrorOfMiddle } from './elsewhere_middle';
import { read, keysOf, write } from './elsewhere_reader';

class MainError extends TypeError {
    public code = 5;
}

class DeepError extends MiddleError {
    public more = "x";
}

function check(what: string, got: string, expected: string) {
    console.log(what, got);
    if (got != expected) {
        throw new Error(what + ": got " + got + ", expected " + expected);
    }
}

function main() {
    check("main's, one down", read(new MainError("m"), "code"), "true 5");
    check("main's, two down", throughMiddle(new MainError("m"), "code"), "true 5");
    check("the middle's", read(new MiddleError("m"), "code"), "true 7");
    check("a subclass of the middle's", throughMiddle(new DeepError("d"), "more"), "true x");
    check("its base's key", read(new DeepError("d"), "code"), "true 7");
    check("the message", read(new DeepError("d"), "message"), "true d");
    check("the library's", read(new Error("e"), "code"), "false undefined");
    check("the library's name", read(new RangeError("e"), "name"), "true RangeError");
    check("written", write(new DeepError("d"), "code", 8), "written 8");
    check("not written", write(new Error("e"), "code", 8), "TypeError");
    console.log("keys", keysOf(new MainError("m")), keysOf(new DeepError("d")), keysOf(new Error("e")));

    // the deepest module's class, read here
    const e: any = readerErrorOfMiddle();
    const k = "de" + "pth".substring(0, 3);
    check("the reader's", `${k in e} ${e[k]}`, "true 2");
    console.log("ALL DONE");
}

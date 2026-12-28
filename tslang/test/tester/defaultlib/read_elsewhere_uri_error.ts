import { readKey } from './read_elsewhere_errors_reader';

// A subclass of an Error the default library derives (URIError extends Error), read by key as an Error in another module,
// has its own keys: this module did not say that a URIError is an Error (#2640). Nothing here names Error itself, which
// had this module looked through anyway: so a file apart from read_elsewhere_errors.ts, and a TypeError thrown
class MyUriError extends URIError {
    public limit = 10;
}

function check(what: string, got: string, expected: string) {
    if (got != expected) {
        throw new TypeError(what + ": got " + got + ", expected " + expected);
    }
}

function main() {
    check("its own", readKey(new MyUriError("u"), "limit"), "true 10");
    check("the message", readKey(new MyUriError("u"), "message"), "true u");
    console.log("done.");
}

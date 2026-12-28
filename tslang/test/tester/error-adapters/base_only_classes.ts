// Classes of errors that this module does not read by key (base_only_main.ts does, as an Error)
class OwnTypeError extends TypeError {
    public limit = 10;
}

class OwnRangeError extends RangeError {
    public least = 20;
}

export function makeTypeError(): Error {
    return new OwnTypeError("type");
}

export function makeRangeError(): Error {
    return new OwnRangeError("range");
}

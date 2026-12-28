class MyTypeError extends TypeError {
    public limit = 10;
}

export function make(): Error {
    return new MyTypeError("t");
}

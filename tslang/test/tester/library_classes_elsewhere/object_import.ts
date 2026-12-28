class Limited extends URIError {
    public limit = 10;
}
export function make(): Error {
    return new Limited("b");
}

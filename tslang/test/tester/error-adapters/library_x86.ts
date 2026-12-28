// Stands for the default library built for 32-bit Windows (CASE=x86 of error-adapters-defaultlib.cmake): its Error
// classes by their names, which are all that names their keys adapters.
class Error {
    public name: string = "Error";
    public message?: string;

    constructor(message?: string) {
        this.message = message;
    }
}

class RangeError extends Error {
    constructor(message?: string) {
        super(message);
        this.name = "RangeError";
    }
}

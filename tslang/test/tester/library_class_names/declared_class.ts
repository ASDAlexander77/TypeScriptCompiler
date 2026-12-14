// a class named as a declared class of the default library's (#1417): an error, not merged with it
class ErrorEvent {
    constructor(public b: int, public c: int) {}
}

function main() {
    print(new ErrorEvent(1, 2).c);
}

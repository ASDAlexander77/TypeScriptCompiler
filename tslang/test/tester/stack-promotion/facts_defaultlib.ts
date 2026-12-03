// Borrow facts from the default library: String.fromCharCode's rest array is built here and only read there.
// See borrow-facts-defaultlib.cmake. (Math.max was the call here until it was compiled inline, with no array.)

function word(n: number) {
    return String.fromCharCode(n, n + 1, n + 2, n + 3);
}

function main() {
    print(word(65));
}

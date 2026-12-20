// Object destructuring of a string by numeric keys: `const { 0: first } = "hello"` reads the character there, a string as
// `s[0]` is (#1966: "a numeric property name can't be read").
function main() {
    const { length, 0: first, 1: second } = "hello";
    assert(length == 5 && first == "h" && second == "e", "a literal");
    const word = "abc";
    const { 2: last } = word;
    assert(last == "c" && first + second == "he", "a variable; the characters are strings");
    print("done.");
}

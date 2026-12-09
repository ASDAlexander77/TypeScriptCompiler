// An initializer's own error is the only one: "Can't resolve variable 'a' type" no longer follows it.
function main() {
    let a: string = 5;
    print(a);
}

// Two type aliases that hold an array of each other: neither has one type to name (#1616).
type A = number | B[];
type B = string | A[];

function main() {
    const a: A = 1;
    print("ok");
}

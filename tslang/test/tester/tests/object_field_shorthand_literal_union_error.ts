// a field of type "a" | "b" takes only those two: a string given by shorthand (`{ kind }`) is an error (TS2322)
type Pair = { kind: "a" | "b"; name: string };

function main() {
    let kind = "a";
    kind = kind + "x";
    const pair: Pair = { kind, name: "n" };
    print(pair.kind);
}

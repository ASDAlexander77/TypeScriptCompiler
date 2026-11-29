// a field of type "bar" takes only "bar": a string given to it in an object literal is an error, as in TypeScript
// (TS2322), as `let x: "bar" = s` is
interface Item { type: "bar"; }

function main() {
    let s = "ba";
    s = s + "r";
    const item: Item = { type: s };
    print(item.type);
}

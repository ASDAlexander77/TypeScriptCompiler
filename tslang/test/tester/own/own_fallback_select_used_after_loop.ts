// -mm=own --own-fallback=count: `n` used after it is moved into a select (`set ? n : m`), in a loop. Counted, `n` keeps
// rc's release, so the select and its other value are counted with it (countedGroup): rc's retain of what it
// selects stays, and the object selected and returned is not freed by `n`'s release (it crashed, looped).
let SEEN = 0;
class Node {
    name = "";
}
function pick(set: boolean, i: number) {
    const n = new Node();
    n.name = "n" + i;
    const m = new Node();
    const r = set ? n : m;
    SEEN += n.name.length;
    return r;
}
function main() {
    let t = 0;
    for (let i = 0; i < 3000; i++) { t += pick(i % 2 == 0, i).name.length; }
    print(t, SEEN);
}

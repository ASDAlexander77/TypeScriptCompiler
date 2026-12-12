// -mm=own --own-fallback=count: a `let` destructured from an array's element (`let [a] = pair`), used after the array is given a
// new one, is counted, as under rc: the old array gives back only its own count of the element. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
function step(i: number) {
    let pair = [new V(i), new V(i + 1)];
    let [a] = pair;
    pair = [new V(i + 2)];
    return (a ? a.x + a.a.length : 0) + pair[0].x;
}
function main() { let t: number = 0; for (let i = 0; i < 30000; i++) { t += step(i); } print(t); }

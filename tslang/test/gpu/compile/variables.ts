// The program's variables a kernel reads go with each launch after its arguments, by name: big (i64, kind -2),
// count (int, 0), half (float, 0), on (boolean, 0), scale (number, -1); the seed (-3) after them. Read through a
// helper too.
declare namespace Math {
    function random(): number;
}

let scale = 2.5;
let count: int = 3;
let on = true;
let half: float = 0.5;
let big: i64 = 5000000000;

function scaled(x: number): number {
    return x * scale;
}

@kernel
function k(i: int, a: number[]) {
    a[i] = scaled(i) + count + (on ? 1 : 0) + half + big + Math.random();
}

function main() {
    const a: number[] = [0, 0];
    gpuLaunch(k, 2, a);
}

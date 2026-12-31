// npuLaunch: an int local given a fraction (the CPU drops it, #1498): an error

@kernel
function k(i: int, x: f16[], out: f16[], lo: number) {
 let p: int = 0; p = p + x[i]; out[i] = p;
}
function main() {
 const x: f16[] = [1, 2.5, 3];
 const out: f16[] = [0, 0, 0];
 npuLaunch(k, 3, x, out, 2);
}

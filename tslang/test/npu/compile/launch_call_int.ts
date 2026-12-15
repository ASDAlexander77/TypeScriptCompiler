// npuLaunch: a function a kernel calls with an int parameter (the CPU drops a fraction): f16 and number only
function f(v: int) { return v; }
@kernel
function k(i: int, x: f16[], out: f16[], lo: number) {
 out[i] = f(x[i]);
}
function main() {
 const x: f16[] = [1, 2.5, 3];
 const out: f16[] = [0, 0, 0];
 npuLaunch(k, 3, x, out, 2);
}

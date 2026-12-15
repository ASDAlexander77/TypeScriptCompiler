// npuLaunch: a function a kernel calls writing a global: its own locals only
let count: f16 = 0; function f(v: f16) { count = v; return v; }
@kernel
function k(i: int, x: f16[], out: f16[], lo: number) {
 out[i] = f(x[i]);
}
function main() {
 const x: f16[] = [1, 2.5, 3];
 const out: f16[] = [0, 0, 0];
 npuLaunch(k, 3, x, out, 2);
}

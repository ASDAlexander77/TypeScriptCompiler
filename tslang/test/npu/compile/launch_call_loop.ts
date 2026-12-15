// npuLaunch: a called function's loop variable named as the kernel's index: the function's own
function f(v: f16) { let p = v; for (let i = 0; i < 3; i++) p = p * v + i; return p; }
@kernel
function k(i: int, x: f16[], out: f16[], lo: number) {
 out[i] = f(x[i]);
}
function main() {
 const x: f16[] = [1, 2.5, 3];
 const out: f16[] = [0, 0, 0];
 npuLaunch(k, 3, x, out, 2);
}

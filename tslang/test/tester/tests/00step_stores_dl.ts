// Stores at a step, a sieve's: LLVM made each turn a vector of tested single stores, five times slower (#2770). With the
// default library only (test-step-stores-ir)
const N = 100000;
export function crossU8(): number { const s = new Uint8Array(N); let c = 0; for (let k = 2; k < N; k++) { if (s[k]) continue; c++; if (k < 1000) for (let j = k * k; j < N; j += k) s[j] = 1; } return c; }
export function crossI32(): number { const s = new Int32Array(N); let c = 0; for (let k = 2; k < N; k++) { if (s[k]) continue; c++; if (k < 1000) for (let j = k * k; j < N; j += k) s[j] = 1; } return c; }
export function filled(s: Uint8Array): void { for (let j = 0; j < s.length; j++) s[j] = 1; }
assert(crossU8() == 9592 && crossI32() == 9592);
const f = new Uint8Array(100); filled(f);
assert(f[0] == 1 && f[99] == 1);
print("done.");

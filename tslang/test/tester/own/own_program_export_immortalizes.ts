// -mm=own: a program's exported function that keeps a callback for good needs no @immortalizes (USER RULING
// 2026-12-10): every caller is in this module. Built as a library, still the error.
type Callback = (n: number) => void;
let handlers: Callback[] = [];
export function onTick(h: Callback): void { handlers.push(h); }
function setup(): void { const total = [0.0]; onTick((n: number) => { total[0] += n; print(total[0]); }); }
function main() { setup(); for (const h of handlers) h(1); for (const h of handlers) h(2); }

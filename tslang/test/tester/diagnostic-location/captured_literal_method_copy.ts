// An object literal whose methods use variables of the function around it, given to a type with methods: every
// model gives it as the same object, its variables with it (#1257; -mm=own too since object-literal references).
function run(options: { something(b?: string): void }) { options.something("x"); }
function main() { let n = 0; run({ something(b?: string) { n = 5; } }); }

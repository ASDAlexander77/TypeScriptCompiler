// An object literal whose methods use variables of the function around it, copied to a type with methods: an error
// under -mm=own, which keeps object types as values (elsewhere the literal is given as the same object, #1257).
function run(options: { something(b?: string): void }) { options.something("x"); }
function main() { let n = 0; run({ something(b?: string) { n = 5; } }); }

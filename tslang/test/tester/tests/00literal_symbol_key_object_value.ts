// An object literal whose computed key is a declared `unique symbol` and whose value is an array or object (`{ [s]: [] }`):
// the key is refused, and the literal went on to box a tuple it never made - a crash (tsc's
// uniqueSymbolPropertyDeclarationEmit). It is the key's error.
declare const s: unique symbol;

function main() {
    const o = { [s]: [] };
}

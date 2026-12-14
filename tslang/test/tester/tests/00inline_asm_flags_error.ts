// inline_asm's flags are volatile, intel and alignStack: another name is an error, not an operand of the asm
function main() {
    inline_asm("nop", "", { fast: true });
}

// TSLANG_ISSUES 263: a string[] given for a string parameter was turned into its comma-joined text (the
// callee got "Performance,Balanced,Quality"); TypeScript rejects it (TS2345)
function takesString(items: string): int {
    return items.length;
}

const NAMES: string[] = ["Performance", "Balanced", "Quality"];

function main() {
    print(takesString(NAMES));
}

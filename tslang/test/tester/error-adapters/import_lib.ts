// The module import_main.ts imports: it throws an error the other catches, and catches one the other throws.
export function fail(what: string): void {
    throw new TypeError("no " + what);
}

export function describe(act: () => void): string {
    try {
        act();
    } catch (e: any) {
        let keys = "";
        for (const k in e) {
            keys += " " + k;
        }

        e["message"] = e["message"] + "!";
        return e["name"] + ": " + e["message"] + keys;
    }

    return "nothing thrown";
}

// (what of its own keys another module sees is #2624: compared here, not said to be right)
export class CodedError extends Error {
    public code = 5;
}

export function failCoded(asError: boolean): void {
    const e = new CodedError("coded");
    if (asError) {
        const plain: Error = e;
        throw plain;
    }

    throw e;
}

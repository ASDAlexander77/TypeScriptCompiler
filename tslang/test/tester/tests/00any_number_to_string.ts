// #1573: an `any` narrowed to a number and made a string of: -mm=own took the number for the box
function text(n: number): string {
    const i: any = n;
    if (typeof i === "number") {
        const s = i + "a";
        const t = "" + i;
        return `${i}${s}${t}`;
    }
    return "";
}

function flag(b: boolean): string {
    const i: any = b;
    return typeof i === "boolean" ? `${i}` : "";
}

function main() {
    assert(text(2.5) == "2.52.5a2.5", "a number");
    assert(flag(true) == "true", "a boolean");
    const whole: any = 5;
    if (typeof whole === "number") {
        const n: number = whole;
        assert(`${n}` == "5" && `${<number>whole}` == "5", "read into a number");
    }
    const word: any = "w" + text(1);
    if (typeof word === "string") assert(`${word}!` == "w11a1!", "a string is still borrowed");
    print("done.");
}

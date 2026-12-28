// An object of a program's class that makes a number (valueOf), written to a number of an error through any. The
// library's adapter was compiled where no such class was known.
class Celsius {
    constructor(private degrees: number) {
    }

    public valueOf(): number {
        return this.degrees;
    }
}

function write(e: any, k: string, value: any): void {
    try {
        e[k] = value;
        console.log("written", k, <number>e[k]);
    } catch (x) {
        console.log("refused", k, (<Error>x).name, (<Error>x).message);
    }
}

function main() {
    const warm: any = new Celsius(21);
    try {
        throw new Error("too warm");
    } catch (e: any) {
        write(e, "line", warm);
        write(e, "message", warm);
        write(e, "line", 5);
        console.log(e["line"], e["message"]);
        write(e, "cause", warm);
    }

    console.log(<number>warm);
    console.log("ALL DONE");
}

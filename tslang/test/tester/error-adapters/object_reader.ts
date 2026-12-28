// Reads an error by key through any. Built by itself to an object, which makes the adapters it needs (object_main.ts).
function show(e: Error): string {
    const x: any = e;
    const key: string = "co" + "de";
    return `${key in x} ${x[key]} ${Object.keys(x).length}`;
}

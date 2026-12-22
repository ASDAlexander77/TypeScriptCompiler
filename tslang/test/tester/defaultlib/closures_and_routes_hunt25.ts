// one closure given where fewer parameters are taken, and called too: its captures are its own still (#2380)
function counted(): string {
    let n = 0;
    const run = () => { n++; return n; };
    [1, 2].map(run);
    const byText = (f: (s: string) => number) => f("a");
    return `${byText(run)} ${run()}`;
}
console.log(counted());

// a router: a match's groups made a Record (#2381)
class Router {
    private routes: { re: RegExp; keys: string[]; run: (params: Record<string, string>) => string }[] = [];
    add(path: string, run: (params: Record<string, string>) => string) {
        const keys: string[] = [];
        const re = new RegExp("^" + path.replace(/:(\w+)/g, (_, key) => { keys.push(key); return "([^/]+)"; }) + "$");
        this.routes.push({ re, keys, run });
    }
    handle(path: string): string {
        for (const { re, keys, run } of this.routes) {
            const m = re.exec(path);
            if (m) return run(Object.fromEntries(keys.map((k, i) => [k, m[i + 1]])));
        }
        return "404";
    }
}
const router = new Router();
router.add("/users/:id/posts/:pid", p => `${p.id}-${p.pid}`);
router.add("/", () => "home");
console.log(router.handle("/users/7/posts/9"), router.handle("/"), router.handle("/x"));
const texts: Record<string, string> = { a: "1", b: "2" };
const values = (r: Record<string, string | undefined>) => Object.values(r);
console.log(values(texts));
// out of an any
const maybe: Record<string, string | undefined> = texts;
const boxed: any = maybe;
const unboxed = boxed as Record<string, string>;
console.log(unboxed.a, unboxed.b.length);
const back = (texts as any) as Record<string, string | undefined>;
console.log(back.a, back.z);

// the arguments of a call kept (#2383)
function later<A extends unknown[]>(f: (...a: A) => void) {
    let last: A | undefined;
    return { call(...a: A) { last = a; }, run() { if (last) f(...last); last = undefined; } };
}
const shown = later((a: number, b: string) => console.log("later", a, b));
shown.run();
shown.call(1, "x");
shown.call(2, "y");
shown.run();
shown.run();

// ...and one given to Promise.all twice (#2374)
async function main() {
    let n = 0;
    const run = async () => { n++; };
    await Promise.all(Array.from({ length: 3 }, run));
    await Promise.all([1, 2].map(run));
    console.log("ran", n);
    console.log("done.");
}
main();

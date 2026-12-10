// --own-report: a closure pushed into a keeper (`handlers`) is made immortal
type Callback = (n: number) => void;
let handlers: Callback[] = [];

@immortalizes("h")
export function onTick(h: Callback): void {
    handlers.push(h);
}

function setup(): void {
    const total = [0.0];
    onTick((n: number) => { total[0] += n; print(total[0]); });
}

function main() {
    setup();
    for (const h of handlers) h(1);
    for (const h of handlers) h(2);
}

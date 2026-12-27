// #2603: Holder.refill, of another module, overwrites the very field `d` borrows: refused, as in one module
import { Dev, Holder } from "./own_facts2603_prof";
function use(h: Holder): int {
    const d = h.slot!;
    h.refill(d);
    return d.handle;
}
function main() { print(use(new Holder())); }
main();

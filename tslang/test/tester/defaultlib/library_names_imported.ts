// #3018: interfaces named as classes of the library, imported from a module of the program
import { Worker, Headers, mk } from "./library_names_module";

const k: Worker = mk(3);
const h: Headers = { a: "h" };
console.log(k.n, h.a);
console.log("done.");

// Errors made in another module and boxed here as an Error, their base's base. They are read by key in the default
// library only: a module that reads by key itself asks for the keys of more classes.
import { makeRangeError, makeTypeError } from "./base_only_classes";

const typeError: any = makeTypeError();
console.log(new URLSearchParams(typeError).toString());
const rangeError: any = makeRangeError();
console.log(new URLSearchParams(rangeError).toString());
console.log("ALL DONE");

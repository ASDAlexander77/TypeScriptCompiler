// As base_only_main.ts, the other way round: the classes are the program's file's, and the module it imports boxes them.
import { show } from "./base_only_reader";

class OwnTypeError extends TypeError {
    public limit = 10;
}

class OwnRangeError extends RangeError {
    public least = 20;
}

console.log(show(new OwnTypeError("type")));
console.log(show(new OwnRangeError("range")));
console.log("ALL DONE");

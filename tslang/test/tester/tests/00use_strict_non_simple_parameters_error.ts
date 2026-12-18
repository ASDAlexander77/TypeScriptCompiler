// "use strict" in a function whose parameters have a default value: an error, as in JavaScript and tsc (#1905)
function f(a = 1) {
    "use strict";
    return a;
}

function main() {
    print(f());
}

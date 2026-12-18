// a value with a length and no elements spread into a call (Reflect.apply given an array-like) (#1921)
function fn() {}
function main() { const o = { length: 0 }; fn(...o); }

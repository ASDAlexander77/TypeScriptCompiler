// next says `this`, the object: a function put in its place would be called with it (#2221)
const k = { n: 2, next(v: number) { return v + this.n; } };
k.next = function (v) { return v * 10; };
console.log(k.next(4));

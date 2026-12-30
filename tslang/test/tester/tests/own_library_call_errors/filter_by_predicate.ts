class Shape { name = "s"; }
class Rect extends Shape { w = 2; }
function f(l: Shape[]) { const rs = l.filter((s): s is Rect => s instanceof Rect); let t = 0; for (const r of rs) t += r.w; return t; }
console.log(f([new Rect()]));

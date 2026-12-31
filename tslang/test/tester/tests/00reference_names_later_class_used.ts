// (of 00reference_names_later_class.ts: `Late`, `Shape` and `Color` are declared there)
function makeLate(): Late { return new Late(); }
function makeLateFor<T>(x: T): Late { const l = new Late(); return l; }
function colorOf(s: Shape): Color { return s.n > 2 ? Color.Red : Color.Blue; }
interface HasLate { l: Late }
class Early { n: number = 5; }

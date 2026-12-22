type Handler = (e: { type: string }) => void;
class Emitter {
    private hs = new Map<string, Handler[]>();
    on(t: string, h: Handler) { const l = this.hs.get(t) ?? []; l.push(h); this.hs.set(t, l); }
}
function main() { new Emitter().on("a", e => print(e.type)); }

// Text to the model's tokens and back: byte-level BPE, as tokenizer.json of SmolLM2 describes it. Each byte is a
// character of its own (a space is Ġ), a word starts as its bytes, and the pair of parts that comes first in the list
// of merges is joined until none is left.

export class Tokenizer {
    private ids = new Map<string, int>();
    private ranks = new Map<string, int>();
    private texts: string[] = [];
    private letters: string[] = []; // each byte's character
    private bytes = new Map<string, int>(); // and back

    constructor(path: string) {
        let extra = 256;
        for (let b = 0; b < 256; b++) {
            const shown = (b > 32 && b < 127) || (b > 160 && b != 173);
            const letter = String.fromCharCode(shown ? b : extra++);
            this.letters.push(letter);
            this.bytes.set(letter, b);
        }
        const model = JsonValue.parse(fs.readTextFileSync(path)).get("model");
        const vocab = model.get("vocab"), merges = model.get("merges");
        const names = vocab.keys();
        for (let i = 0; i < names.length; i++) this.texts.push("");
        for (let i = 0; i < names.length; i++) {
            const id = vocab.get(names[i]).asNumber() as int;
            this.ids.set(names[i], id);
            this.texts[id] = names[i];
        }
        for (let i = 0; i < merges.length; i++) this.ranks.set(merges.get(i).asString(), i);
    }

    private word(text: string, into: int[]) {
        const parts: string[] = [];
        for (let i = 0; i < text.length; i++) parts.push(this.letters[text.charCodeAt(i) & 255]);
        while (parts.length > 1) {
            let best = -1, rank = 1 << 30;
            for (let i = 0; i + 1 < parts.length; i++) {
                const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
                if (r !== undefined && r < rank) {
                    best = i;
                    rank = r;
                }
            }
            if (best < 0) break;
            parts[best] = parts[best] + parts[best + 1];
            parts.splice(best + 1, 1);
        }
        for (const part of parts) {
            const id = this.ids.get(part);
            if (id !== undefined) into.push(id);
        }
    }

    // words, each with the space before it, digits one by one, runs of signs and of spaces
    encode(text: string): int[] {
        const r: int[] = [];
        const kind = (i: int) => {
            if (i >= text.length) return 0;
            const c = text.charCodeAt(i);
            return c == 32 || (c >= 9 && c <= 13) ? 1 : c >= 48 && c <= 57 ? 2
                : (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c > 127 || c < 0 ? 3 : 4;
        };
        let i = 0;
        while (i < text.length) {
            const from = i;
            if (kind(i) == 1) {
                while (kind(i) == 1) i++;
                // the last space belongs to the word after it
                const next = kind(i);
                const joins = (next == 3 || next == 4) && text.charCodeAt(i - 1) == 32;
                if (joins) i--;
                if (i > from) {
                    this.word(text.substring(from, i), r);
                    continue;
                }
                i++;
            }
            const start = kind(i);
            if (start == 2) i++;
            else if (start == 4 && text.charCodeAt(i) == 39 && i == from) {
                // 's 't 'm 'd 're 've 'll
                const two = text.substring(i + 1, i + 3), one = text.substring(i + 1, i + 2);
                if (two == "re" || two == "ve" || two == "ll") i += 3;
                else if (one == "s" || one == "t" || one == "m" || one == "d") i += 2;
                else while (kind(i) == 4) i++;
            } else while (kind(i) == start) i++;
            this.word(text.substring(from, i), r);
        }
        return r;
    }

    decode(ids: int[]): string {
        const r: int[] = [];
        for (const id of ids) {
            const text = this.texts[id];
            // a string is UTF-8 here, and these characters are of 1 or 2 bytes
            for (let i = 0; i < text.length; i++) {
                const from = i;
                if ((text.charCodeAt(i) & 255) >= 192) i++;
                const b = this.bytes.get(text.substring(from, i + 1));
                if (b !== undefined) r.push(b);
            }
        }
        const bytes = new Uint8Array(r.length);
        for (let i = 0; i < r.length; i++) bytes[i] = r[i];
        return new TextDecoder().decode(bytes);
    }
}

// The weights of a model downloaded from Hugging Face: a .safetensors file, which is 8 bytes of the header's size, the
// header (JSON: each array's name, type, sizes and place) and the numbers. SmolLM2's are bfloat16: the upper half of
// an f32, so there are 65536 of them, and a table has the number of each.

export class Weights {
    private bytes: Uint8Array;
    private header: JsonValue;
    private start: int = 0;
    private numbers: f32[] = [];

    constructor(path: string) {
        this.bytes = fs.readFileSync(path);
        let size = 0;
        for (let i = 3; i >= 0; i--) size = size * 256 + this.bytes[i];
        let text = "";
        for (let i = 0; i < size; i++) text += String.fromCharCode(this.bytes[8 + i]);
        this.header = JsonValue.parse(text);
        this.start = 8 + size;
        for (let b = 0; b < 65536; b++) {
            const exponent = (b >> 7) & 255, fraction = (b & 127) / 128.0;
            const size = exponent == 0 ? fraction * Math.pow(2, -126) : (1 + fraction) * Math.pow(2, exponent - 127);
            this.numbers.push(<f32>(b >= 32768 ? -size : size));
        }
    }

    private place(name: string): int {
        const entry = this.header.get(name);
        if (entry.isNull() || entry.get("dtype").asString() != "BF16") throw new Error("no bfloat16 array " + name);
        return this.start + (entry.get("data_offsets").get(0).asNumber() as int);
    }

    private count(name: string): int {
        const offsets = this.header.get(name).get("data_offsets");
        return ((offsets.get(1).asNumber() - offsets.get(0).asNumber()) / 2) as int;
    }

    // the array's numbers; `rows` of them only, of `width` each, when they are given
    single(name: string): f32[] {
        const at = this.place(name), n = this.count(name);
        const r: f32[] = [];
        r.length = n;
        for (let i = 0; i < n; i++) r[i] = this.numbers[this.bytes[at + i * 2] + this.bytes[at + i * 2 + 1] * 256];
        return r;
    }

    half(name: string): f16[] {
        const at = this.place(name), n = this.count(name);
        const r: f16[] = [];
        r.length = n;
        for (let i = 0; i < n; i++)
            r[i] = <f16>this.numbers[this.bytes[at + i * 2] + this.bytes[at + i * 2 + 1] * 256];
        return r;
    }
}

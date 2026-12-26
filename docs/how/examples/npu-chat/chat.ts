// Asks SmolLM2-135M-Instruct a question (README.md):
//   chat <folder of the model> "a question" [--npu] [--gpu] [--gpu-f16] [--gpu-q4] [--cpu]
// on the NPU when none is named. The first one named writes the answer; each other is given the same tokens, and says
// how many of them it would have written itself. The CPU uses one thread.

import { Tokenizer } from "./tokenizer";
import { Weights } from "./weights";
import { Model, vocab } from "./model";
import { NpuModel, many, places } from "./npu";
import { GpuModel } from "./gpu";

const starts = 1, ends = 2; // <|im_start|> and <|im_end|>

function add(to: int[], tokens: int[]) {
    for (const t of tokens) to.push(t);
}

// the conversation as the model was trained to read it
function asked(t: Tokenizer, question: string): int[] {
    const r: int[] = [starts];
    add(r, t.encode("system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"));
    r.push(ends);
    add(r, t.encode("\n"));
    r.push(starts);
    add(r, t.encode("user\n" + question));
    r.push(ends);
    add(r, t.encode("\n"));
    r.push(starts);
    add(r, t.encode("assistant\n"));
    return r;
}

function likeliest(logits: f16[]): int {
    let best = 0;
    for (let i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = i;
    return best;
}

function likeliest32(logits: f32[]): int {
    let best = 0;
    for (let i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = i;
    return best;
}

// what runs the model: read and run give the token that is likeliest next
interface Device {
    name: string;
    warm(prompt: int[]): void;
    read(prompt: int[]): int;
    run(token: int, place: int): int;
}

class Npu implements Device {
    name = "NPU";
    private model: NpuModel;

    constructor(w: Weights) {
        this.model = new NpuModel(w);
    }

    warm(prompt: int[]) { // the first run of all waits for the NPU's compiler
        this.model.read(prompt, 0, 1, 0);
        this.model.run(prompt[0], 0);
    }

    read(prompt: int[]): int {
        for (let p = 0; p < prompt.length; p += many)
            this.model.read(prompt, p, prompt.length - p < many ? prompt.length - p : many, p);
        return likeliest(this.model.logits);
    }

    run(token: int, place: int): int {
        this.model.run(token, place);
        return likeliest(this.model.logits);
    }
}

class Gpu implements Device {
    name = "GPU";
    private model: GpuModel;

    constructor(w: Weights, kind: string) {
        this.name = "GPU, " + kind;
        this.model = new GpuModel(w, kind);
    }

    warm(prompt: int[]) { // the first launches wait for the GPU's compiler
        this.model.read(prompt, 0);
        this.model.run(prompt[0], 0);
    }

    read(prompt: int[]): int {
        this.model.read(prompt, 0);
        return likeliest32(this.model.logits);
    }

    run(token: int, place: int): int {
        this.model.run(token, place);
        return likeliest32(this.model.logits);
    }
}

class Cpu implements Device {
    name = "CPU, one thread";
    private model: Model;

    constructor(w: Weights) {
        this.model = new Model(w);
    }

    warm(prompt: int[]) {
    }

    read(prompt: int[]): int {
        for (let p = 0; p < prompt.length; p++) this.model.run(prompt[p], p);
        return likeliest32(this.model.logits);
    }

    run(token: int, place: int): int {
        this.model.run(token, place);
        return likeliest32(this.model.logits);
    }
}

function device(name: string, w: Weights): Device {
    if (name == "--gpu") return new Gpu(w, "f32");
    if (name == "--gpu-f16") return new Gpu(w, "f16");
    if (name == "--gpu-q4") return new Gpu(w, "q4_0");
    if (name == "--cpu") return new Cpu(w);
    return new Npu(w);
}

function perToken(ms: number, count: int): string {
    return count == 0 ? "" : ", " + (ms / count).toFixed(1) + " ms a token";
}

function main() {
    const args = process.argv();
    const names: string[] = [];
    for (let i = 3; i < args.length; i++) names.push(args[i]);
    if (args.length < 3 || names.some((n) => ["--npu", "--gpu", "--gpu-f16", "--gpu-q4", "--cpu"].indexOf(n) < 0)) {
        print("chat <folder of the model> \"a question\" [--npu] [--gpu] [--gpu-f16] [--gpu-q4] [--cpu]");
        return;
    }
    if (names.length == 0) names.push("--npu");
    const folder = args[1], question = args[2];
    const tokenizer = new Tokenizer(folder + "/tokenizer.json");
    const weights = new Weights(folder + "/model.safetensors");

    const prompt = asked(tokenizer, question);
    if (prompt.length + many > places) {
        print("the question is too long:", prompt.length, "tokens, and", places - many, "fit");
        return;
    }

    const answer: int[] = [];
    for (let d = 0; d < names.length; d++) {
        const on = device(names[d], weights);
        on.warm(prompt);

        let start = Date.now();
        let token = on.read(prompt);
        const read = Date.now() - start;

        start = Date.now();
        let same = 0;
        if (d == 0) {
            while (token != ends && prompt.length + answer.length < places) {
                answer.push(token);
                token = on.run(token, prompt.length + answer.length - 1);
            }
        } else {
            for (let i = 0; i < answer.length; i++) {
                if (token == answer[i]) same++;
                token = on.run(answer[i], prompt.length + i);
            }
        }
        const wrote = Date.now() - start;

        if (d == 0) print(tokenizer.decode(answer));
        print(on.name + ": read", prompt.length, "tokens in", read, "ms, wrote", answer.length, "in", wrote, "ms" +
            perToken(wrote, answer.length) + (d == 0 ? "" : "; it would have written " + same + " of them"));
    }
}

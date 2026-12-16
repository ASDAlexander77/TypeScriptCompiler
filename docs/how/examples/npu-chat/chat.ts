// Asks SmolLM2-135M-Instruct a question on the NPU (README.md):
//   chat <folder of the model> "a question" [--cpu]
// --cpu answers it on the CPU too, with one thread, and compares.

import { Tokenizer } from "./tokenizer";
import { Weights } from "./weights";
import { Model, vocab } from "./model";
import { NpuModel, many, places } from "./npu";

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

function likeliestCpu(logits: f32[]): int {
    let best = 0;
    for (let i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = i;
    return best;
}

function perToken(ms: number, count: int): string {
    return count == 0 ? "" : ", " + (ms / count).toFixed(1) + " ms a token";
}

function main() {
    const args = process.argv();
    if (args.length < 3) {
        print("chat <folder of the model> \"a question\" [--cpu]");
        return;
    }
    const folder = args[1], question = args[2];
    const tokenizer = new Tokenizer(folder + "/tokenizer.json");
    const weights = new Weights(folder + "/model.safetensors");
    const model = new NpuModel(weights);

    const prompt = asked(tokenizer, question);
    if (prompt.length + many > places) {
        print("the question is too long:", prompt.length, "tokens, and", places - many, "fit");
        return;
    }
    model.read(prompt, 0, 1, 0); // the first run of all waits for the NPU's compiler
    model.run(prompt[0], 0);

    let start = Date.now();
    for (let p = 0; p < prompt.length; p += many)
        model.read(prompt, p, prompt.length - p < many ? prompt.length - p : many, p);
    const read = Date.now() - start;

    start = Date.now();
    const answer: int[] = [];
    let token = likeliest(model.logits);
    while (token != ends && prompt.length + answer.length < places) {
        model.run(token, prompt.length + answer.length);
        answer.push(token);
        token = likeliest(model.logits);
    }
    const wrote = Date.now() - start;

    print(tokenizer.decode(answer));
    print("NPU: read", prompt.length, "tokens in", read, "ms, wrote", answer.length, "in", wrote, "ms" +
        perToken(wrote, answer.length));
    if (args.length < 4 || args[3] != "--cpu") return;

    const cpu = new Model(weights);
    start = Date.now();
    for (let p = 0; p < prompt.length; p++) cpu.run(prompt[p], p);
    const readCpu = Date.now() - start;
    start = Date.now();
    let same = 0;
    for (let i = 0; i < answer.length; i++) {
        if (likeliestCpu(cpu.logits) == answer[i]) same++;
        cpu.run(answer[i], prompt.length + i);
    }
    const wroteCpu = Date.now() - start;
    print("CPU, one thread: read in", readCpu, "ms, wrote in", wroteCpu, "ms" + perToken(wroteCpu, answer.length));
    print("the CPU would have written", same, "of the", answer.length, "tokens");
}

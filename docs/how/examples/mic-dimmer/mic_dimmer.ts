// Mic dimmer: listens to the default microphone and gradually dims the monitor to 0
// when the sound is too loud, then gradually restores it when it is quiet again.
//
//   tslang --emit=exe mic_dimmer.ts   (link: winmm.lib dxva2.lib user32.lib)
//   mic_dimmer [loudThreshold%] [quietThreshold%] [seconds]   e.g. mic_dimmer 25 10 60
//
// Press ESC to quit (the original brightness is restored). Brightness is set through
// DDC/CI (dxva2); a laptop panel with no DDC/CI falls back to WMI through PowerShell.

// ---- tuning ----
const SAMPLE_RATE = 16000;
const BUF_SAMPLES = 800;          // 50 ms per buffer
const BUF_COUNT = 4;
const TICK_MS = 50;
const DIM_STEP = 4;               // percent per tick while loud
const RESTORE_STEP = 1;           // percent per tick while quiet (slower than dimming)
const QUIET_HOLD_MS = 1500;       // how long it must stay quiet before restoring starts

// ---- Win32 ----
@stdcall declare function Sleep(ms: u32): void;
@stdcall declare function GetAsyncKeyState(vk: s32): s16;
@stdcall declare function MonitorFromPoint(x: s32, y: s32, flags: u32): Opaque;

@stdcall declare function waveInOpen(phwi: Ref<Opaque>, dev: u32, fmt: Ref<u16>, cb: u64, inst: u64, flags: u32): u32;
@stdcall declare function waveInPrepareHeader(h: Opaque, hdr: Ref<u64>, size: u32): u32;
@stdcall declare function waveInAddBuffer(h: Opaque, hdr: Ref<u64>, size: u32): u32;
@stdcall declare function waveInStart(h: Opaque): u32;
@stdcall declare function waveInStop(h: Opaque): u32;
@stdcall declare function waveInReset(h: Opaque): u32;
@stdcall declare function waveInClose(h: Opaque): u32;

@stdcall declare function GetNumberOfPhysicalMonitorsFromHMONITOR(m: Opaque, n: Ref<u32>): s32;
@stdcall declare function GetPhysicalMonitorsFromHMONITOR(m: Opaque, n: u32, out: Ref<u64>): s32;
@stdcall declare function GetMonitorBrightness(h: Opaque, mn: Ref<u32>, cur: Ref<u32>, mx: Ref<u32>): s32;
@stdcall declare function SetMonitorBrightness(h: Opaque, v: u32): s32;

@stdcall declare function GetSystemMetrics(i: s32): s32;
@stdcall declare function CreateWindowExA(exStyle: u32, cls: string, title: string, style: u32, x: s32, y: s32, w: s32, h: s32, parent: Opaque, menu: Opaque, inst: Opaque, param: Opaque): Opaque;
@stdcall declare function SetLayeredWindowAttributes(hwnd: Opaque, key: u32, alpha: u8, flags: u32): s32;
@stdcall declare function PeekMessageA(msg: Ref<u64>, hwnd: Opaque, mn: u32, mx: u32, remove: u32): s32;
@stdcall declare function DispatchMessageA(msg: Ref<u64>): u64;
@stdcall declare function DestroyWindow(hwnd: Opaque): s32;

// ---- microphone ----
// WAVEFORMATEX (18 bytes) is built as 9 u16 words; WAVEHDR (48 bytes on x64) as 6 u64 words:
// [lpData, dwBufferLength | dwBytesRecorded<<32, dwUser, dwFlags | dwLoops<<32, lpNext, reserved].
const WHDR_DONE: u64 = 1;

class Mic {
    handle: Opaque = <Opaque><index>0;
    bufs: s16[][] = [];
    hdrs: u64[][] = [];
    ok = false;

    open(): boolean {
        const fmt: u16[] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        fmt[0] = 1;                                   // WAVE_FORMAT_PCM
        fmt[1] = 1;                                   // mono
        fmt[2] = SAMPLE_RATE & 0xffff;                // nSamplesPerSec (low, high)
        fmt[3] = SAMPLE_RATE >> 16;
        const avg = SAMPLE_RATE * 2;
        fmt[4] = avg & 0xffff;                        // nAvgBytesPerSec
        fmt[5] = avg >> 16;
        fmt[6] = 2;                                   // nBlockAlign
        fmt[7] = 16;                                  // bits per sample
        fmt[8] = 0;                                   // cbSize
        const h: Opaque[] = [<Opaque><index>0];
        const r = waveInOpen(Ref(h[0]), 0xffffffff, Ref(fmt[0]), 0, 0, 0);
        if (r != 0) { print("waveInOpen failed:", r); return false; }
        this.handle = h[0];
        for (let i = 0; i < BUF_COUNT; i++) {
            const b: s16[] = [];
            for (let k = 0; k < BUF_SAMPLES; k++) b.push(0);
            const hd: u64[] = [0, 0, 0, 0, 0, 0];
            hd[0] = <u64><Opaque>Ref(b[0]);
            hd[1] = <u64>(BUF_SAMPLES * 2);
            this.bufs.push(b);
            this.hdrs.push(hd);
            waveInPrepareHeader(this.handle, Ref(hd[0]), 48);
            waveInAddBuffer(this.handle, Ref(hd[0]), 48);
        }
        this.ok = waveInStart(this.handle) == 0;
        return this.ok;
    }

    // loudest finished buffer since the last call, as 0..100 (RMS vs full scale, sqrt-scaled so
    // normal speech lands mid-range); -1 when nothing finished yet
    poll(): number {
        let level: number = -1;
        for (let i = 0; i < BUF_COUNT; i++) {
            const hd = this.hdrs[i];
            if ((hd[3] & WHDR_DONE) == 0) continue;
            const b = this.bufs[i];
            let sum: number = 0;
            for (let k = 0; k < BUF_SAMPLES; k++) {
                const s: number = <number>b[k] / 32768;
                sum += s * s;
            }
            const v = Math.sqrt(Math.sqrt(sum / BUF_SAMPLES)) * 100;
            if (v > level) level = v;
            hd[3] = hd[3] & ~WHDR_DONE;
            waveInAddBuffer(this.handle, Ref(hd[0]), 48);
        }
        return level;
    }

    close() {
        if (!this.ok) return;
        waveInReset(this.handle);
        waveInClose(this.handle);
    }
}

// ---- monitor brightness (0..100) ----
class Brightness {
    mon: Opaque = <Opaque><index>0;
    wnd: Opaque = <Opaque><index>0;
    useDdc = false;
    last = -1;

    open(): boolean {
        const m = MonitorFromPoint(0, 0, 1);
        const n: u32[] = [0];
        if (GetNumberOfPhysicalMonitorsFromHMONITOR(m, Ref(n[0])) != 0 && n[0] > 0) {
            const pm: u64[] = [];
            for (let k = 0; k < n[0] * 33 + 1; k++) pm.push(0);   // PHYSICAL_MONITOR: handle + 128 WCHAR = 264 bytes (packed)
            if (GetPhysicalMonitorsFromHMONITOR(m, n[0], Ref(pm[0])) != 0) {
                this.mon = <Opaque>pm[0];
                const v: u32[] = [0, 0, 0];
                if (GetMonitorBrightness(this.mon, Ref(v[0]), Ref(v[1]), Ref(v[2])) != 0) {
                    this.useDdc = true;
                    this.last = v[1];
                    return true;
                }
            }
        }
        // no DDC/CI: a black, click-through, topmost layered window over the whole desktop
        const x = GetSystemMetrics(76), y = GetSystemMetrics(77);
        const w = GetSystemMetrics(78), h = GetSystemMetrics(79);
        // WS_EX_TOPMOST|TOOLWINDOW|LAYERED|TRANSPARENT|NOACTIVATE, WS_POPUP|WS_VISIBLE|SS_BLACKRECT
        this.wnd = CreateWindowExA(0x080380 | 0x8, "STATIC", "", 0x90000004, x, y, w, h,
            <Opaque><index>0, <Opaque><index>0, <Opaque><index>0, <Opaque><index>0);
        if (<index>this.wnd == 0) { print("cannot create the overlay window"); return false; }
        SetLayeredWindowAttributes(this.wnd, 0, 0, 2);   // LWA_ALPHA, fully transparent = 100%
        this.last = 100;
        return true;
    }

    get(): number { return this.last; }

    set(percent: number) {
        const p = Math.max(0, Math.min(100, Math.round(percent)));
        if (p == this.last) return;
        this.last = p;
        if (this.useDdc) {
            SetMonitorBrightness(this.mon, p);
        } else {
            SetLayeredWindowAttributes(this.wnd, 0, <u8>Math.round(255 * (100 - p) / 100), 2);
        }
    }

    // keep the overlay window responsive
    pump() {
        if (this.useDdc) return;
        const msg: u64[] = [0, 0, 0, 0, 0, 0];
        while (PeekMessageA(Ref(msg[0]), <Opaque><index>0, 0, 0, 1) != 0) DispatchMessageA(Ref(msg[0]));
    }

    close() {
        if (!this.useDdc && <index>this.wnd != 0) DestroyWindow(this.wnd);
    }
}

function main(argc: s32, argv: Ref<string>) {
    let loud = 30;
    let quiet = 15;
    if (argc > 1) loud = parseInt(Deref(argv[1]));
    if (argc > 2) quiet = parseInt(Deref(argv[2]));
    let seconds = 0;   // 0 = run until ESC
    if (argc > 3) seconds = parseInt(Deref(argv[3]));
    let left = seconds * 1000;

    const mic = new Mic();
    const br = new Brightness();
    if (!mic.open()) return 1;
    if (!br.open()) return 1;
    const original = br.get();
    console.log("mic dimmer: dim above", loud, "%, restore below", quiet, "%, original brightness", original, "%. ESC quits.");

    let current = original;
    let quietMs = 0;
    while ((GetAsyncKeyState(0x1b) & 0x8000) == 0 && (seconds == 0 || left > 0)) {
        Sleep(TICK_MS);
        left -= TICK_MS;
        br.pump();
        const lv = mic.poll();
        if (lv < 0) continue;
        if (lv >= loud) {
            quietMs = 0;
            if (current > 0) {
                current = Math.max(0, current - DIM_STEP);
                br.set(current);
                print("loud", Math.round(lv), "-> brightness", current);
            }
        } else if (lv <= quiet) {
            quietMs += TICK_MS;
            if (quietMs >= QUIET_HOLD_MS && current < original) {
                current = Math.min(original, current + RESTORE_STEP);
                br.set(current);
                print("quiet", Math.round(lv), "-> brightness", current);
            }
        } else {
            quietMs = 0;   // in between: hold
        }
    }

    br.set(original);
    br.close();
    mic.close();
    return 0;
}

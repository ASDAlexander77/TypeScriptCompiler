// `@dllimport("name.dll") declare function`: the library is loaded and the function found in it when the
// program starts. Nothing loaded it in a program made with --emit=exe, which then found only the functions
// of the libraries loaded already and called the others through a null pointer (#2484).

// loaded in every process
@dllimport("kernel32.dll")
declare function GetCurrentProcessId(): u32;

// not loaded until asked for
@dllimport("winmm.dll")
declare function timeGetTime(): u32;

@dllimport("winmm.dll")
declare function timeBeginPeriod(period: u32): u32;

@dllimport("winmm.dll")
declare function timeEndPeriod(period: u32): u32;

function main() {
    assert(GetCurrentProcessId() != 0, "a function of a library loaded already");

    const before = timeGetTime();
    const after = timeGetTime();
    assert(after - before < 60000, "a function of a library the program loads");

    // 0 is TIMERR_NOERROR
    assert(timeBeginPeriod(1) == 0, "with an argument");
    assert(timeEndPeriod(1) == 0, "a second function of the same library");

    // taken as a value
    const now = timeGetTime;
    assert(now() - before < 60000, "through a function value");

    print("done.");
}

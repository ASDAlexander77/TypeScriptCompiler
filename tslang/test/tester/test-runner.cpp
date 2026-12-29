#include "helper.h"
#include <set>
#include <stdexcept>
#ifndef WIN32
#include <unistd.h> // for usleep
#endif

#if WIN32
// as `tslang --emit=exe` links: functions of identical code are two values, not folded into one
#define NO_FOLDING "/opt:noicf "
#define GC_LIB "gc.lib "
#else
#define GC_LIB "-lgc "
#endif
#ifdef WIN32
#define TYPESCRIPT_LIB "TypeScriptAsyncRuntime.lib "
//#define LIBS "msvcrt" _D_ ".lib ucrt" _D_ ".lib "
// static CRT (/MT[d]) to match LLVM/TypeScript runtime libs and gc.lib; mixing static+dynamic CRT crashes at startup
// printf and the rest of stdio, which the UCRT has only as inline wrappers, come from TYPESCRIPT_LIB
// (TypeScriptAsyncRuntime/StdioDefinitions.cpp)
#define LIBS "libcmt" _D_ ".lib libvcruntime" _D_ ".lib libucrt" _D_ ".lib "
#else
// for Ubuntu 20.04 add -ldl and optionally -rdynamic 
#define LIBS "-frtti -fexceptions -lstdc++ -lrt -ldl -lpthread -lm"
#define TYPESCRIPT_LIB "-lTypeScriptAsyncRuntime "
#endif

#ifdef WIN32
#ifndef CMAKE_C_STANDARD_LIBRARIES
// #define CMAKE_C_STANDARD_LIBRARIES kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib
#error CMAKE_C_STANDARD_LIBRARIES must be provided
#endif

#ifndef TEST_LIBPATH
//#define TEST_LIBPATH "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\14.29.30037\lib\x64"
#error TEST_LIBPATH must be provided
#endif

#ifndef TEST_SDKPATH
//#define TEST_SDKPATH "C:\Program Files (x86)\Windows Kits\10\Lib\10.0.18362.0\um\x64"
#error TEST_SDKPATH must be provided
#endif

#ifndef TEST_UCRTPATH
//#define TEST_UCRTPATH "C:\Program Files (x86)\Windows Kits\10\Lib\10.0.18362.0\ucrt\x64"
#error TEST_UCRTPATH must be provided
#endif
#endif

#ifndef TEST_LLVM_EXEPATH
#error TEST_LLVM_EXEPATH must be provided
#endif

#ifndef TEST_LLVM_LIBPATH
#error TEST_LLVM_LIBPATH must be provided
#endif

#ifndef TEST_TSLANG_EXEPATH
#error TEST_TSLANG_EXEPATH must be provided
#endif

#ifndef TEST_TSLANG_LIBPATH
#error TEST_TSLANG_LIBPATH must be provided
#endif

#ifndef TEST_GCPATH
#error TEST_GCPATH must be provided
#endif

#ifndef WIN32
#ifndef TEST_COMPILER
#error TEST_COMPILER must be provided
#endif
#endif

#if WIN32
#define RUN_CMD ".\\"
#define BAT_NAME ".bat"
#else
#define RUN_CMD "/bin/sh -f ./"
#define BAT_NAME ".sh"
#endif

#if WIN32
#define SHARED_LIB_OPT "/DLL"
#else
#define SHARED_LIB_OPT "-shared"
#endif        

auto jitRun = false;
auto sharedLib = false;
auto sharedLibCompileTime = false;
auto gctorsAsMethod = false;
// How the test programs are built: optimized, or with debug info and no optimization. By default as
// test-runner itself is built; TSLANG_TEST_PROGRAMS=release or =debug picks one whatever the build,
// so a Release compiler's suite can also run with debug programs (CI runs both, side by side).
// The two keep apart cached scripts (jit/compile vs jitd/compiled), which embed these flags.
#ifndef COMPILE_DEBUG
auto opt = true;
#else
auto opt = false;
#endif
// the options readParams adds (-mm=, -x86's triple, ...); main puts the build's options before them
auto tslang_opt = std::string();

void selectProgramBuild()
{
    if (auto programs = getenv("TSLANG_TEST_PROGRAMS"))
    {
        if (std::string(programs) == "release")
        {
            opt = true;
        }
        else if (std::string(programs) == "debug")
        {
            opt = false;
        }
        else if (*programs)
        {
            throw std::runtime_error(std::string("TSLANG_TEST_PROGRAMS must be release or debug, not ") + programs);
        }
    }
}

// after readParams: -noopt may have turned opt off
std::string programBuildOptions()
{
    return opt ? "--opt --opt_level=3 --no-default-lib" : "--di --opt_level=0 --no-default-lib";
}

auto fastMath = false;
auto memoryModel = std::string("");
// `-no-stack-promotion`: build with every allocation on the heap, for comparing against the default
auto noStackPromotion = false;
auto atomicRC = false;
auto tslang_opt_ext = std::string("");

// `-x86`: build and run a 32-bit (i686) program. The target triple goes into tslang_opt rather
// than tslang_opt_ext, because the multi-file scripts leave tslang_opt_ext off the first file
// and every file has to be compiled for the same target. The link uses the x86 libraries
// and /machine:x86.
auto x86 = false;

#ifdef WIN32
#define TEST_PATH_FOR_ARCH(name) (x86 ? name##_X86 : name)

// the collector that the shared-library programs use; its gc.dll is copied beside the program
const char *gcSharedLibPath()
{
    return TEST_PATH_FOR_ARCH(TEST_GC_SHARED_LIBPATH);
}

// where gc.dll is: bin for the 64-bit build, beside the import library for the 32-bit one
const char *gcSharedBinPath()
{
    return x86 ? TEST_GC_SHARED_LIBPATH_X86 : TEST_GC_SHARED_BINPATH;
}

std::string machineOpt()
{
    return x86 ? " /machine:x86" : "";
}

// An x86 exe's manifest: Windows asks for elevation before starting a 32-bit program that has
// no requestedExecutionLevel and whose name contains "setup", "install", "update" or "patch"
// (installer detection) - export-import-class-abstract-virtual-dispatch never started. x64 is exempt.
std::string exeManifestOpt()
{
    return x86 ? " /manifest:embed \"/manifestuac:level='asInvoker' uiAccess='false'\"" : "";
}

// the libpath settings that every Windows compile script starts with
void writeLibPathSettings(std::ostream &batFile)
{
    batFile << "set LIBPATH=\"" << TEST_PATH_FOR_ARCH(TEST_LIBPATH) << "\"" << std::endl;
    batFile << "set SDKPATH=\"" << TEST_PATH_FOR_ARCH(TEST_SDKPATH) << "\"" << std::endl;
    batFile << "set UCRTPATH=\"" << TEST_PATH_FOR_ARCH(TEST_UCRTPATH) << "\"" << std::endl;
    batFile << "set LLVMEXEPATH=" << TEST_LLVM_EXEPATH << std::endl;
    batFile << "set LLVM_LIB_PATH=" << TEST_LLVM_LIBPATH << std::endl;
    batFile << "set TSLANGEXEPATH=" << TEST_TSLANG_EXEPATH << std::endl;
    batFile << "set TSLANG_LIB_PATH=" << TEST_PATH_FOR_ARCH(TEST_TSLANG_LIBPATH) << std::endl;
}
#endif

// Tests that pass extra compiler flags get their own cached script (jitfm/jitrc, and the
// compile equivalents) because the plain jit/compile scripts are shared across all parallel
// single-file tests and embed tslang_opt_ext at creation time - reusing the same file name
// would let whichever runner created it first decide the flags for everyone.
std::string optVariantSuffix()
{
    return std::string(fastMath ? "fm" : "") + memoryModel + (x86 ? "x86" : "") + (noStackPromotion ? "nosp" : "") + (atomicRC ? "arc" : "");
}

// What tslang links into an executable (exe.cpp): mimalloc, under every memory model but gc. A
// library of a -shared test allocates from it too: on Windows through the entry points the program
// exports (lib/ProcessHeapExports.inc), on Linux because the program's malloc is the process's.
std::string mimallocLib()
{
    if (memoryModel.empty() || memoryModel == "gc")
    {
        return std::string();
    }

#ifdef WIN32
    // ahead of the async runtime, whose process-heap definitions it replaces
    return std::string("TypeScriptMimalloc.lib ");
#else
    // whole: the archive defines malloc and the rest, which the linker would otherwise take from libc
    return std::string("-Wl,--whole-archive -lTypeScriptMimalloc -Wl,--no-whole-archive ");
#endif
}

#ifdef WIN32

// ...and what tslang links into a library: the marker saying it allocates from the program's heap,
// which a program on mimalloc checks before loading it - kept even in a library that never
// allocates. x86 decorates C names with an underscore.
std::string sharedHeapMarkerOpt()
{
    return x86 ? " /include:___tslang_heap_shared" : " /include:__tslang_heap_shared";
}
#endif

std::string jitBatName()
{
    return std::string(opt ? "jit" : "jitd") + optVariantSuffix() + BAT_NAME;
}

std::string compileBatName()
{
    return std::string(opt ? "compile" : "compiled") + optVariantSuffix() + BAT_NAME;
}

void createJitBatchFile()
{
#ifdef WIN32
    if (exists(jitBatName()))
    {
        return;
    }

    std::ofstream batFile(jitBatName());
    batFile << "echo off" << std::endl;
    batFile << "set FILENAME=%1" << std::endl;
    batFile << "set FILEPATH=%2" << std::endl;
    batFile << "set TSLANGEXEPATH=" << TEST_TSLANG_EXEPATH << std::endl;
    batFile << "echo on" << std::endl;
    batFile << "%TSLANGEXEPATH%\\tslang.exe --emit=jit " << tslang_opt << " " << tslang_opt_ext << " --shared-libs=%TSLANGEXEPATH%/TypeScriptRuntime.dll %FILEPATH% 1> %FILENAME%.txt 2> %FILENAME%.err"
            << std::endl;
    batFile.close();
#else
    if (exists(jitBatName()))
    {
        return;
    }

    std::ofstream batFile(jitBatName());
    batFile << "FILENAME=$1" << std::endl;
    batFile << "FILEPATH=$2" << std::endl;
    batFile << "TSLANGEXEPATH=" << TEST_TSLANG_EXEPATH << std::endl;
    batFile << "$TSLANGEXEPATH/tslang --emit=jit " << tslang_opt << " " << tslang_opt_ext << " --shared-libs=../../lib/libTypeScriptRuntime.so $FILEPATH 1> $FILENAME.txt 2> $FILENAME.err"
            << std::endl;
    batFile.close();    
#endif    
}

void createCompileBatchFile()
{
#ifdef WIN32
    if (exists(compileBatName()))
    {
        return;
    }

    std::ofstream batFile(compileBatName());
    batFile << "echo off" << std::endl;
    batFile << "set FILENAME=%1" << std::endl;
    batFile << "set FILEPATH=%2" << std::endl;
    batFile << "set LINKER_OPTS=%3" << std::endl;
    writeLibPathSettings(batFile);
    batFile << "set GC_LIB_PATH=" << TEST_PATH_FOR_ARCH(TEST_GCPATH) << std::endl;
    batFile << "%TSLANGEXEPATH%\\tslang.exe --emit=obj --entry-point " << tslang_opt << " " << tslang_opt_ext << " %FILEPATH% -o=%FILENAME%.obj" << std::endl;
    batFile << "%LLVMEXEPATH%\\lld.exe -flavor link " NO_FOLDING "%FILENAME%.obj %LINKER_OPTS% "
            << LIBS << mimallocLib() << TYPESCRIPT_LIB << GC_LIB << CMAKE_C_STANDARD_LIBRARIES
            << " /libpath:%GC_LIB_PATH% /libpath:%TSLANG_LIB_PATH%"
            << " /libpath:%LIBPATH% /libpath:%SDKPATH% /libpath:%UCRTPATH%"
            << machineOpt() << exeManifestOpt()
            << std::endl;
    batFile << "del %FILENAME%.obj" << std::endl;
    batFile << "call " RUN_CMD "%FILENAME%.exe 1> %FILENAME%.txt 2> %FILENAME%.err" << std::endl;
    batFile << "echo %ERRORLEVEL% > %FILENAME%.code" << std::endl;
    batFile << "del %FILENAME%.exe" << std::endl;
    batFile << "if exist %FILENAME%.lib (del %FILENAME%.lib)" << std::endl;
    batFile << "if exist %FILENAME%.dll (del %FILENAME%.dll)" << std::endl;        
    batFile << "echo on" << std::endl;
    batFile.close();
#else
    if (exists(compileBatName()))
    {
        return;
    }

    std::ofstream batFile(compileBatName());
    batFile << "FILENAME=$1" << std::endl;
    batFile << "FILEPATH=$2" << std::endl;
    batFile << "LINKER_OPTS=$3" << std::endl;
    batFile << "TSLANGEXEPATH=" << TEST_TSLANG_EXEPATH << std::endl;
    batFile << "TSLANG_LIB_PATH=" << TEST_TSLANG_LIBPATH << std::endl;
    batFile << "LLVM_EXEPATH=" << TEST_LLVM_EXEPATH << std::endl;
    batFile << "LLVM_LIBPATH=" << TEST_LLVM_LIBPATH << std::endl;
    batFile << "GC_LIB_PATH=" << TEST_GCPATH << std::endl;
    batFile << "$TSLANGEXEPATH/tslang --emit=obj --entry-point " << tslang_opt << " " << tslang_opt_ext << " $FILEPATH -relocation-model=pic -o=$FILENAME.o" << std::endl;
    batFile << TEST_COMPILER << " -o $FILENAME $LINKER_OPTS -L$GC_LIB_PATH -L$TSLANG_LIB_PATH $FILENAME.o " 
            << mimallocLib() << TYPESCRIPT_LIB << GC_LIB << LIBS << std::endl;
    batFile << "./$FILENAME 1> $FILENAME.txt 2> $FILENAME.err" << std::endl;
    batFile << "echo $? > $FILENAME.code" << std::endl;
    batFile << "rm -f $FILENAME.o" << std::endl;
    batFile << "rm -f $FILENAME" << std::endl;
    batFile.close();    
#endif    
}

void createBatchFile()
{
    if (jitRun)
    {
        createJitBatchFile();
    }
    else
    {
        createCompileBatchFile();
    }
}

void buildJitExecCommand(std::stringstream &ss, std::string fileNameNoExt, std::string file)
{
    ss << RUN_CMD << jitBatName() << " " << fileNameNoExt << " " << file;
}

void buildCompileExecCommand(std::stringstream &ss, std::string fileNameNoExt, std::string file)
{
    ss << RUN_CMD << compileBatName() << " " << fileNameNoExt << " " << file;
    if (sharedLib)
    {
        ss << SHARED_LIB_OPT;
    }    
}

std::string buildExecCommand(std::string tempOutputFileNameNoExt, std::string file)
{
    std::stringstream ss;
    if (jitRun)
    {
        buildJitExecCommand(ss, tempOutputFileNameNoExt, file);
    }
    else
    {
        buildCompileExecCommand(ss, tempOutputFileNameNoExt, file);
    }

    return ss.str();
}

// Removed here rather than by `del` / `rm -f`: each of those was one more shell started for every
// test (about 20 ms on Windows). A file that is not there is no error, as with `rm -f`.
void deleteFiles(std::string tempOutputFileNameNoExt)
{
#if WIN32
    const char *exts[] = {".bat", ".txt", ".err", ".code", ".exe", ".obj"};
#else
    const char *exts[] = {".sh", ".txt", ".err", ".code", "", ".o"};
#endif
    for (auto ext : exts)
    {
        std::error_code ec;
        fs::remove(tempOutputFileNameNoExt + ext, ec);
    }
}

std::string checkOutputAndCleanup(std::string tempOutputFileNameNoExt)
{
    auto txtFile = tempOutputFileNameNoExt + ".txt";
    auto errFile = tempOutputFileNameNoExt + ".err";
    auto codeFile = tempOutputFileNameNoExt + ".code";

    auto output = readOutput(txtFile);
    auto errors = readOutput(errFile);
    // written by the compile scripts only; a JIT run has no separate program to ask
    auto exitCode = readOutput(codeFile);

    if (!getenv("TSLANG_TEST_KEEP_TEMP")) deleteFiles(tempOutputFileNameNoExt);

    // A program that prints everything it was asked to and then tells the shell it failed is a
    // failing program, and until this was checked nothing in the suite would say so: an
    // ahead-of-time `-mm=rc` build exited 1 from a `main` returning nothing for as long as `rc`
    // has existed, and every one of these tests passed.
    if (!exitCode.empty())
    {
        // `echo %ERRORLEVEL% > file` writes a trailing space before the newline, so this has to
        // trim whitespace at both ends rather than just cut at the line break
        auto first = exitCode.find_first_not_of(" \t\r\n");
        auto last = exitCode.find_last_not_of(" \t\r\n");
        auto trimmed = first == std::string::npos ? std::string() : exitCode.substr(first, last - first + 1);
        if (!trimmed.empty() && trimmed != "0")
        {
            return "exit code " + trimmed + (output.find("done.") != std::string::npos
                                                 ? " from a run that printed 'done.'"
                                                 : "");
        }
    }

    if (output.find("done.") != std::string::npos)
    {
        return std::string();
    }

    if (!errors.empty())
    {
        return errors;
    }

    return "no 'done.' msg.";
}

std::string getTempOutputFileNameNoExt(std::string file)
{
    std::chrono::milliseconds ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch());

    std::string fileNameNoExt = fs::path(file).stem().string();
    // include the process id: rand() is never seeded, so every test-runner process yields the same first value and
    // uniqueness would otherwise rely solely on the millisecond timestamp - same-stem tests (e.g. compile + jit
    // variants) launched within the same millisecond under parallel ctest would collide on temp file names.
#ifdef WIN32
    auto pid = static_cast<long long>(GetCurrentProcessId());
#else
    auto pid = static_cast<long long>(getpid());
#endif
    auto fileNameNoExtWithMs = fileNameNoExt + "-" + std::to_string(ms.count()) + "-" + std::to_string(pid) + "-" + std::to_string(rand());

    std::cout << "Test file: " << fileNameNoExtWithMs << " path: " << file << std::endl;

    return fileNameNoExtWithMs;
}

// Every throw here and below is a std::runtime_error rather than a string literal, and that is
// not a style choice: the only handlers in this file catch `const std::exception &`, so a
// `throw "..."` was never caught anywhere. It reached std::terminate, which on Windows is a
// __fastfail - the runner died with 0xC0000409 and printed nothing at all. That happened for an
// ordinary failing test (checkedExecCommand means to swallow this and let the missing "done."
// be the report) and for every misuse of the command line, where the message says exactly what
// is wrong and was never seen.
void checkExecOutput(std::string compileResult)
{
    auto index = compileResult.find("error:");
    if (index != std::string::npos)
    {
        throw std::runtime_error("compile error");
    }

    index = compileResult.find("failed");
    if (index != std::string::npos)
    {
        throw std::runtime_error("run error");
    }
}

void checkedExecCommand(std::string batchFileCmd)
{
    try
    {
        checkExecOutput(exec(batchFileCmd));
    }
    catch (const std::exception &)
    {
    }
}

#ifdef WIN32
// A single-file test on Windows starts tslang, lld and the program itself, as its script did, but
// without the script: running the .bat cost a cmd.exe for every test (about 20 ms), which with the
// cleanup's `del` was a fifth of a typical test. What the script did is done the same way here: the
// same command lines, run in the same order whatever the previous one returned; the same
// environment variables set; the compiler's and linker's stdout dropped (the script's went into the
// pipe, which nothing reads) and their stderr left to the runner's, where ctest sees it; the
// program's output to the .txt/.err files and its exit code to .code. A JIT run is retried as exec()
// retries the script: up to three times, a second apart, while tslang returns non-zero.
// The -shared and multi-file tests still use their scripts.
bool runDirectly()
{
    return !sharedLib;
}

// Runs a command line as cmd would have started it, without cmd: stdout to a file (the null device
// when empty), stderr to a file or, when empty, the runner's own. Returns the exit code, -1 when the
// program could not be started.
int runCommand(const std::string &commandLine, const std::string &stdoutFile, const std::string &stderrFile)
{
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    auto openOut = [&](const std::string &name) {
        return CreateFileA(name.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &sa, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    };

    auto out = openOut(stdoutFile.empty() ? std::string("NUL") : stdoutFile);
    HANDLE err = INVALID_HANDLE_VALUE;
    auto ownErr = !stderrFile.empty();
    if (ownErr)
    {
        err = openOut(stderrFile);
    }
    else if (!DuplicateHandle(GetCurrentProcess(), GetStdHandle(STD_ERROR_HANDLE), GetCurrentProcess(), &err, 0, TRUE,
                              DUPLICATE_SAME_ACCESS))
    {
        err = INVALID_HANDLE_VALUE;
    }

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = out;
    si.hStdError = err;

    std::vector<char> cmd(commandLine.begin(), commandLine.end());
    cmd.push_back('\0');

    PROCESS_INFORMATION pi{};
    int code = -1;
    if (CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi))
    {
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD exitCode = 0;
        GetExitCodeProcess(pi.hProcess, &exitCode);
        // signed, as %ERRORLEVEL% printed it: a crash is -1073741819, not 3221225477
        code = static_cast<int>(exitCode);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }

    if (out != INVALID_HANDLE_VALUE) CloseHandle(out);
    if (err != INVALID_HANDLE_VALUE) CloseHandle(err);
    return code;
}

void setScriptEnvironment()
{
    // the variables the compile script set, which its commands inherited
    _putenv_s("LIBPATH", (std::string("\"") + TEST_PATH_FOR_ARCH(TEST_LIBPATH) + "\"").c_str());
    _putenv_s("SDKPATH", (std::string("\"") + TEST_PATH_FOR_ARCH(TEST_SDKPATH) + "\"").c_str());
    _putenv_s("UCRTPATH", (std::string("\"") + TEST_PATH_FOR_ARCH(TEST_UCRTPATH) + "\"").c_str());
    _putenv_s("LLVMEXEPATH", TEST_LLVM_EXEPATH);
    _putenv_s("LLVM_LIB_PATH", TEST_LLVM_LIBPATH);
    _putenv_s("TSLANGEXEPATH", TEST_TSLANG_EXEPATH);
    _putenv_s("TSLANG_LIB_PATH", TEST_PATH_FOR_ARCH(TEST_TSLANG_LIBPATH));
    _putenv_s("GC_LIB_PATH", TEST_PATH_FOR_ARCH(TEST_GCPATH));
}

void runJitDirectly(const std::string &name, const std::string &file)
{
    _putenv_s("TSLANGEXEPATH", TEST_TSLANG_EXEPATH);
    std::stringstream cmd;
    cmd << TEST_TSLANG_EXEPATH << "\\tslang.exe --emit=jit " << tslang_opt << " " << tslang_opt_ext << " --shared-libs=" << TEST_TSLANG_EXEPATH
        << "/TypeScriptRuntime.dll " << file;

    for (auto attempt = 1;; attempt++)
    {
        auto code = runCommand(cmd.str(), name + ".txt", name + ".err");
        if (code == 0)
        {
            return;
        }

        if (attempt == 3)
        {
            std::cerr << "Error: return code is not 0, code: " << code << " cmd: " << cmd.str() << " path: " << fs::current_path() << " output: "
                      << std::endl;
            return;
        }

        std::cerr << "retrying..." << std::endl;
        sleep_ms(1000);
    }
}

void runCompiledDirectly(const std::string &name, const std::string &file)
{
    setScriptEnvironment();

    std::stringstream compile;
    compile << TEST_TSLANG_EXEPATH << "\\tslang.exe --emit=obj --entry-point " << tslang_opt << " " << tslang_opt_ext << " " << file << " -o=" << name
            << ".obj";
    runCommand(compile.str(), std::string(), std::string());

    std::stringstream link;
    link << TEST_LLVM_EXEPATH << "\\lld.exe -flavor link " NO_FOLDING "" << name << ".obj " << LIBS << mimallocLib() << TYPESCRIPT_LIB << GC_LIB
         << CMAKE_C_STANDARD_LIBRARIES << " /libpath:" << TEST_PATH_FOR_ARCH(TEST_GCPATH) << " /libpath:" << TEST_PATH_FOR_ARCH(TEST_TSLANG_LIBPATH)
         << " /libpath:\"" << TEST_PATH_FOR_ARCH(TEST_LIBPATH) << "\" /libpath:\"" << TEST_PATH_FOR_ARCH(TEST_SDKPATH) << "\" /libpath:\""
         << TEST_PATH_FOR_ARCH(TEST_UCRTPATH) << "\"" << machineOpt() << exeManifestOpt();
    runCommand(link.str(), std::string(), std::string());

    std::error_code ec;
    fs::remove(name + ".obj", ec);

    int code;
    if (exists(name + ".exe"))
    {
        code = runCommand(".\\" + name + ".exe", name + ".txt", name + ".err");
    }
    else
    {
        // what `call .\x.exe` left when the link made nothing
        std::ofstream(name + ".err") << "'.\\" << name << ".exe' is not recognized as an internal or external command," << std::endl
                                     << "operable program or batch file." << std::endl;
        std::ofstream(name + ".txt");
        code = 1;
    }

    std::ofstream(name + ".code") << code << " " << std::endl;

    for (auto ext : {".exe", ".lib", ".dll"})
    {
        fs::remove(name + ext, ec);
    }
}
#endif

void testFile(std::string file)
{
    auto tempOutputFileNameNoExt = getTempOutputFileNameNoExt(file);

#ifdef WIN32
    if (runDirectly())
    {
        if (jitRun)
        {
            runJitDirectly(tempOutputFileNameNoExt, file);
        }
        else
        {
            runCompiledDirectly(tempOutputFileNameNoExt, file);
        }
    }
    else
#endif
    {
        createBatchFile();
        checkedExecCommand(buildExecCommand(tempOutputFileNameNoExt, file));
    }

    auto res = checkOutputAndCleanup(tempOutputFileNameNoExt);
    if (!res.empty())
    {
        throw std::runtime_error(res.c_str());
    }
}

// what a file's object is called in the test's folder: its stem, unless another file of the test has it (a/index.ts and
// b/index.ts, whose objects were one file, written twice)
static std::string objectStem(const std::string &file, std::set<std::string> &taken)
{
    auto stem = fs::path(file).stem().string();
    auto name = stem;
    for (auto count = 2; !taken.insert(name).second; count++)
    {
        name = stem + "_" + std::to_string(count);
    }

    return name;
}

void createMultiCompileBatchFile(std::string tempOutputFileNameNoExt, std::vector<std::string> &files)
{
    if (gctorsAsMethod)
    {
        tslang_opt_ext += " --gctors-as-method";
    }

#ifdef WIN32
    std::ofstream batFile(tempOutputFileNameNoExt + BAT_NAME);
    batFile << "echo off" << std::endl;
    batFile << "set FILENAME=" << tempOutputFileNameNoExt << std::endl;
    writeLibPathSettings(batFile);
    batFile << "set GC_LIB_PATH=" << TEST_PATH_FOR_ARCH(TEST_GCPATH) << std::endl;

    // Same isolation the shared multi-file path uses, and for the same reason: the object files
    // are named after the SOURCE stems, so two tests built from the same pair of sources - the
    // gc, rc and none variants of one import/export pair, say - write and then delete each
    // other's .obj under `ctest -j`. That only stayed hidden while every such pair was
    // registered exactly once. The .txt/.err/.code output goes to the parent, where the runner
    // reads it from.
    batFile << "set WORKDIR=" << tempOutputFileNameNoExt << "_wd" << std::endl;
    batFile << "if exist %WORKDIR% rmdir /s /q %WORKDIR%" << std::endl;
    batFile << "mkdir %WORKDIR%" << std::endl;
    batFile << "cd %WORKDIR%" << std::endl;

    std::stringstream objs;
    auto isFirst = true;
    std::set<std::string> objectStems;
    for (auto &file : files)
    {
        auto fileNameWithoutExt = objectStem(file, objectStems);
        objs << fileNameWithoutExt << ".obj ";
        batFile << "%TSLANGEXEPATH%\\tslang.exe --emit=obj " << (isFirst ? "--entry-point " : "") << tslang_opt << " " << (isFirst ? "" : tslang_opt_ext) << " " << file << " -o=" << fileNameWithoutExt << ".obj" << std::endl;
        isFirst = false;
    }

    batFile << "%LLVMEXEPATH%\\lld.exe -flavor link " NO_FOLDING "/out:%FILENAME%.exe " << objs.str() << " "
            << LIBS << mimallocLib() << TYPESCRIPT_LIB << GC_LIB << CMAKE_C_STANDARD_LIBRARIES
            << " /libpath:%GC_LIB_PATH% /libpath:%TSLANG_LIB_PATH%"
            << " /libpath:%LIBPATH% /libpath:%SDKPATH% /libpath:%UCRTPATH%"
            << machineOpt() << exeManifestOpt()
            << std::endl;

    batFile << "del " << objs.str() << std::endl;
    batFile << "call " RUN_CMD "%FILENAME%.exe 1> ..\\%FILENAME%.txt 2> ..\\%FILENAME%.err" << std::endl;
    batFile << "echo %ERRORLEVEL% > ..\\%FILENAME%.code" << std::endl;
    batFile << "del %FILENAME%.exe" << std::endl;
    batFile << "if exist %FILENAME%.lib (del %FILENAME%.lib)" << std::endl;
    batFile << "if exist %FILENAME%.dll (del %FILENAME%.dll)" << std::endl;
    batFile << "echo off" << std::endl;
    batFile << "cd .." << std::endl;
    batFile << "rmdir /s /q %WORKDIR%" << std::endl;
    batFile << "echo on" << std::endl;
    batFile.close();
#else
    std::ofstream batFile(tempOutputFileNameNoExt + BAT_NAME);
    batFile << "FILENAME=" << tempOutputFileNameNoExt << std::endl;
    batFile << "TSLANGEXEPATH=" << TEST_TSLANG_EXEPATH << std::endl;
    batFile << "TSLANG_LIB_PATH=" << TEST_TSLANG_LIBPATH << std::endl;
    batFile << "LLVM_EXEPATH=" << TEST_LLVM_EXEPATH << std::endl;
    batFile << "LLVM_LIBPATH=" << TEST_LLVM_LIBPATH << std::endl;
    batFile << "GC_LIB_PATH=" << TEST_GCPATH << std::endl;

    std::stringstream objs;
    auto isFirst = true;
    std::set<std::string> objectStems;
    for (auto &file : files)
    {
        // prefix with the unique temp name so parallel tests reusing the same source files don't stomp each other's object files
        auto fileNameWithoutExt = tempOutputFileNameNoExt + "_" + objectStem(file, objectStems);
        objs << fileNameWithoutExt << ".o ";
        batFile << "$TSLANGEXEPATH/tslang --emit=obj " << (isFirst ? "--entry-point " : "") << tslang_opt << " " << (isFirst ? "" : tslang_opt_ext) << " " << file << " -relocation-model=pic -o=" << fileNameWithoutExt << ".o" << std::endl;
        isFirst = false;
    }

    batFile << TEST_COMPILER << " -o $FILENAME " << objs.str() 
            << "-L$GC_LIB_PATH -L$TSLANG_LIB_PATH "
            << mimallocLib() << TYPESCRIPT_LIB << GC_LIB << LIBS << std::endl;
    batFile << "./$FILENAME 1> $FILENAME.txt 2> $FILENAME.err" << std::endl;
    batFile << "echo $? > $FILENAME.code" << std::endl;
    
    batFile << "rm -f " << objs.str() << std::endl;
    batFile << "rm -f $FILENAME" << std::endl;
    batFile << "rm -f lib$FILENAME.so" << std::endl;    
    batFile.close();    
#endif    
}

void createSharedMultiBatchFile(std::string tempOutputFileNameNoExt, std::vector<std::string> &files)
{
    if (gctorsAsMethod)
    {
        // the separator matters: `-mm=` may already have put something here, and without it
        // the two run together into one unrecognised option
        tslang_opt_ext += " --gctors-as-method";
    }

    auto linker_opt = SHARED_LIB_OPT;

#ifdef WIN32
    std::ofstream batFile(tempOutputFileNameNoExt + BAT_NAME);
    batFile << "echo off" << std::endl;
    batFile << "set FILENAME=" << tempOutputFileNameNoExt << std::endl;
    writeLibPathSettings(batFile);
    // The SHARED collector, and only here. Two binaries that each link gc.lib statically get a
    // collector each: the library's frees objects the executable is still holding, because the
    // executable's roots are not its to scan. Item 5ao - it produced silently wrong strings
    // rather than a crash, and only where the value differed from whatever was allocated over
    // it, which is why every other shared test passed. Statically linked programs keep the
    // static collector; one binary already means one collector.
    batFile << "set GC_LIB_PATH=" << gcSharedLibPath() << std::endl;

    // run everything inside a unique per-test working directory: the shared lib must keep its
    // real name (<stem>.dll) for `import './<stem>'` to resolve, but that name is not unique
    // across tests reusing the same source file (e.g. decl_class.ts feeds the compile/compile-time/jit
    // variants) - isolating the cwd avoids parallel collisions under `ctest -j`. The .txt/.err output
    // is written to the parent dir where the runner reads it from.
    batFile << "set WORKDIR=" << tempOutputFileNameNoExt << "_wd" << std::endl;
    batFile << "if exist %WORKDIR% rmdir /s /q %WORKDIR%" << std::endl;
    batFile << "mkdir %WORKDIR%" << std::endl;
    batFile << "copy \"" << gcSharedBinPath() << "\\gc.dll\" %WORKDIR% >nul" << std::endl;
    batFile << "cd %WORKDIR%" << std::endl;

    auto first = true;
    std::stringstream shared_objs;
    std::stringstream shared_libs;
    std::stringstream shared_dlls;
    std::stringstream shared_decls;
    std::stringstream exec_objs;
    std::string shared_filenameNoExt;
    std::stringstream execBat;
    std::stringstream sharedBat;
    std::set<std::string> objectStems;
    for (auto &file : files)
    {
        auto fileNameWithoutExt = objectStem(file, objectStems);
        if (first)
        {
            exec_objs << fileNameWithoutExt << ".obj ";
        }
        else
        {
            shared_objs << fileNameWithoutExt << ".obj ";
            shared_decls << fileNameWithoutExt << ".d.ts ";
            if (shared_filenameNoExt.empty())
            {
                shared_filenameNoExt = fileNameWithoutExt;
            }
        }

        (first ? execBat : sharedBat) << "%TSLANGEXEPATH%\\tslang.exe --emit=obj " << (first ? "--entry-point " : "") << tslang_opt << " " << (first ? "" : tslang_opt_ext) << " " << file << " -o=" << fileNameWithoutExt << ".obj" << std::endl;

        first = false;
    }

    batFile << sharedBat.str();
    batFile << "%LLVMEXEPATH%\\lld.exe -flavor link " NO_FOLDING "/out:" << shared_filenameNoExt << ".dll " << linker_opt << " " << shared_objs.str() << " "
            <<  LIBS << TYPESCRIPT_LIB << GC_LIB << CMAKE_C_STANDARD_LIBRARIES
            << " /libpath:%GC_LIB_PATH% /libpath:%TSLANG_LIB_PATH%"
            << " /libpath:%LIBPATH% /libpath:%SDKPATH% /libpath:%UCRTPATH%"
            << machineOpt() << sharedHeapMarkerOpt()
            << std::endl;

    shared_libs << shared_filenameNoExt << ".lib ";
    shared_dlls << shared_filenameNoExt << ".dll ";

    batFile << "del " << shared_objs.str() << std::endl;
    // the declarations `import` reads beside the library: those --emit=obj wrote beside its objects
    batFile << "(for %%f in (" << shared_decls.str() << ") do @if exist %%f type %%f) > library_decls.tmp" << std::endl;
    batFile << "for %%f in (" << shared_decls.str() << ") do @if exist %%f del %%f" << std::endl;
    batFile << "for %%f in (library_decls.tmp) do @if %%~zf==0 (del %%f) else (move /y %%f " << shared_filenameNoExt << ".d.ts >nul)" << std::endl;
    batFile << "echo on" << std::endl;

    if (jitRun)
    {
        batFile << "%TSLANGEXEPATH%\\tslang.exe --emit=jit " << tslang_opt << " --shared-libs=%TSLANGEXEPATH%/TypeScriptRuntime.dll " << *files.begin() << " 1> ..\\%FILENAME%.txt 2> ..\\%FILENAME%.err"
                << std::endl;

        batFile << "del " << shared_libs.str() << std::endl;
        batFile << "del " << shared_dlls.str() << std::endl;
    }
    else
    {
        batFile << execBat.str();
        batFile << "%LLVMEXEPATH%\\lld.exe -flavor link " NO_FOLDING "/out:%FILENAME%.exe " << exec_objs.str() << " ";
        if (sharedLibCompileTime)
        {
            batFile << shared_filenameNoExt << ".lib ";
        }

        batFile << LIBS << mimallocLib() << TYPESCRIPT_LIB << GC_LIB << CMAKE_C_STANDARD_LIBRARIES
                << " /libpath:%GC_LIB_PATH% /libpath:%TSLANG_LIB_PATH%"
                << " /libpath:%LIBPATH% /libpath:%SDKPATH% /libpath:%UCRTPATH%"
                << machineOpt() << exeManifestOpt()
                << std::endl;

        batFile << "del " << exec_objs.str() << std::endl;

        batFile << "call " RUN_CMD "%FILENAME%.exe 1> ..\\%FILENAME%.txt 2> ..\\%FILENAME%.err" << std::endl;

        batFile << "echo off" << std::endl;
        batFile << "del " << shared_libs.str() << std::endl;
        batFile << "del " << shared_dlls.str() << std::endl;

        batFile << "del %FILENAME%.exe" << std::endl;
        batFile << "if exist %FILENAME%.lib (del %FILENAME%.lib)" << std::endl;
        batFile << "if exist %FILENAME%.dll (del %FILENAME%.dll)" << std::endl;
        batFile << "echo on" << std::endl;
    }

    // leave and remove the per-test working directory (with the shared lib, exe, objs, etc.)
    batFile << "echo off" << std::endl;
    batFile << "cd .." << std::endl;
    batFile << "rmdir /s /q %WORKDIR%" << std::endl;
    batFile << "echo on" << std::endl;

    batFile.close();
#else
    std::ofstream batFile(tempOutputFileNameNoExt + BAT_NAME);
    batFile << "FILENAME=" << tempOutputFileNameNoExt << std::endl;
    batFile << "TSLANGEXEPATH=" << TEST_TSLANG_EXEPATH << std::endl;
    batFile << "TSLANG_LIB_PATH=" << TEST_TSLANG_LIBPATH << std::endl;
    batFile << "LLVM_EXEPATH=" << TEST_LLVM_EXEPATH << std::endl;
    batFile << "LLVM_LIBPATH=" << TEST_LLVM_LIBPATH << std::endl;
    batFile << "GC_LIB_PATH=" << TEST_GCPATH << std::endl;

    auto first = true;
    std::stringstream shared_objs;
    std::stringstream shared_decls;
    std::stringstream exec_objs;
    std::string shared_filenameNoExt;
    std::stringstream execBat;
    std::stringstream sharedBat;    
    std::set<std::string> objectStems;
    for (auto &file : files)
    {
        // prefix with the unique temp name so parallel tests reusing the same source files don't stomp each other's object/shared-lib files
        auto fileNameWithoutExt = tempOutputFileNameNoExt + "_" + objectStem(file, objectStems);
        if (first)
        {
            exec_objs << fileNameWithoutExt << ".o ";
        }
        else
        {
            shared_objs << fileNameWithoutExt << ".o ";
            shared_decls << fileNameWithoutExt << ".d.ts ";
            if (shared_filenameNoExt.empty())
            {
                // the shared lib must keep its real (unprefixed) stem so that `import './<stem>'`
                // resolves to lib<stem>.so instead of falling back to recompiling the source
                shared_filenameNoExt = fs::path(file).stem().string();
            }
        }

        (first ? execBat : sharedBat) << "$TSLANGEXEPATH/tslang --emit=obj " << (first ? "--entry-point " : "") << tslang_opt << " " << (first ? "" : tslang_opt_ext) << " " << file << " -relocation-model=pic -o=" << fileNameWithoutExt << ".o" << std::endl;

        first = false;
    }

    // run everything inside a unique per-test working directory: the shared lib must keep its
    // real name (lib<stem>.so) for `import './<stem>'` to resolve, but that name is not unique
    // across tests reusing the same source file - isolating the cwd avoids parallel collisions.
    // Output (.txt/.err) is written to the parent dir where the runner reads it from.
    batFile << "WORKDIR=" << tempOutputFileNameNoExt << "_wd" << std::endl;
    batFile << "rm -rf $WORKDIR && mkdir -p $WORKDIR && cd $WORKDIR" << std::endl;

    batFile << sharedBat.str();
    batFile << TEST_COMPILER << " " << linker_opt << " -o lib" << shared_filenameNoExt << ".so " << shared_objs.str()
            << "-L$GC_LIB_PATH -L$TSLANG_LIB_PATH "
            << TYPESCRIPT_LIB << GC_LIB << LIBS << std::endl;
    batFile << "rm -f " << shared_objs.str() << std::endl;
    // the declarations `import` reads beside the library: those --emit=obj wrote beside its objects
    batFile << "for f in " << shared_decls.str() << "; do [ ! -f \"$f\" ] || cat \"$f\"; done > library_decls.tmp" << std::endl;
    batFile << "rm -f " << shared_decls.str() << std::endl;
    batFile << "if [ -s library_decls.tmp ]; then mv library_decls.tmp lib" << shared_filenameNoExt << ".d.ts; else rm -f library_decls.tmp; fi" << std::endl;

    if (jitRun)
    {
        // one extra "../" because we run from the per-test working directory
        // the library is not passed with --shared-libs: `import './<stem>'` loads it at run time
        batFile << "$TSLANGEXEPATH/tslang --emit=jit " << tslang_opt << " --shared-libs=../../../lib/libTypeScriptRuntime.so " << *files.begin() << " 1> ../$FILENAME.txt 2> ../$FILENAME.err"
                << std::endl;
    }
    else
    {
        batFile << execBat.str();
        batFile << TEST_COMPILER << " -o $FILENAME " << exec_objs.str() << " ";
        batFile << "-L$GC_LIB_PATH -L$TSLANG_LIB_PATH ";
        if (sharedLib)
        {
            // dynamics and compile-time shared modes both link the produced shared lib;
            // we need "-Wl,-rpath=" to embed path for compiled shared lib path
            batFile << "-L`pwd` -Wl,-rpath=`pwd` -l" << shared_filenameNoExt << " ";
        }

        batFile << mimallocLib() << TYPESCRIPT_LIB << GC_LIB << LIBS << std::endl;

        batFile << "rm -f " << exec_objs.str() << std::endl;

        batFile << "./$FILENAME 1> ../$FILENAME.txt 2> ../$FILENAME.err" << std::endl;
    }

    // leave and remove the per-test working directory (with the shared lib, exe, etc.)
    batFile << "cd .. && rm -rf $WORKDIR" << std::endl;

    batFile.close();    
#endif    
}

std::string buildMultiCompileExecCommand(std::string fileNameNoExt)
{
    std::stringstream ss;
    ss << RUN_CMD << fileNameNoExt << BAT_NAME;
    return ss.str();
}

void testMutliFiles(std::vector<std::string> &files)
{    
    auto tempOutputFileNameNoExt = getTempOutputFileNameNoExt(*files.begin());
    if (sharedLib)
    {
        createSharedMultiBatchFile(tempOutputFileNameNoExt, files);
    }
    else
    {
        if (jitRun)
        {
            throw std::runtime_error("-jit with several files needs -shared");
        }

        createMultiCompileBatchFile(tempOutputFileNameNoExt, files);
    }

    checkedExecCommand(buildMultiCompileExecCommand(tempOutputFileNameNoExt));

    auto res = checkOutputAndCleanup(tempOutputFileNameNoExt);
    if (!res.empty())
    {
        throw std::runtime_error(res.c_str());
    }    
}

void readParams(int argc, char **argv, std::vector<std::string> &files)
{
    auto index = 1;
    for (; index < argc; index++)
    {
        if (std::string(argv[index]) == "-jit")
        {
            jitRun = true;
        }
        else if (std::string(argv[index]) == "-shared")
        {
            sharedLib = true;
        }
        else if (std::string(argv[index]) == "-compile-time")
        {
            sharedLibCompileTime = true;
        }
        else if (std::string(argv[index]) == "-gctors-as-method")
        {
            gctorsAsMethod = true;
        }
        else if (std::string(argv[index]) == "-x86")
        {
            x86 = true;
        }
        else if (std::string(argv[index]) == "-noopt")
        {
            opt = false;
        }
        else if (std::string(argv[index]) == "-fast-math")
        {
            fastMath = true;
            tslang_opt_ext += " --fast-math";
        }
        else if (std::string(argv[index]) == "-no-stack-promotion")
        {
            noStackPromotion = true;
            // into tslang_opt, like -mm=: every file of a multi-file test is built without it
            tslang_opt += " --no-stack-promotion";
        }
        else if (std::string(argv[index]) == "-atomic-rc")
        {
            atomicRC = true;
            // into tslang_opt, like -mm=: every file of a multi-file test counts atomically
            tslang_opt += " --atomic-rc";
        }
        // `-mm=gc` is accepted as well as the three that change behaviour, and it is not a no-op:
        // it names the default explicitly, which is what anyone comparing the models types.
        // It gets its own cached script like the others - the suffix is what keeps two runners
        // with different flags from sharing one - so passing it costs a script and nothing else.
        else if (std::string(argv[index]) == "-mm=gc" || std::string(argv[index]) == "-mm=rc" ||
                 std::string(argv[index]) == "-mm=none" || std::string(argv[index]) == "-mm=own")
        {
            memoryModel = std::string(argv[index]).substr(4);
            // into tslang_opt, like -x86's triple: every file of a multi-file test is built under
            // the model, the program as well as its library. In tslang_opt_ext it reached only
            // the library, and every `-shared -mm=...` test built its program under gc.
            tslang_opt += " ";
            tslang_opt += argv[index];
        }
        else if (exists(argv[index]))
        {
            files.push_back(argv[index]);
        }
        else
        {
            std::string msg = "unknown param or file does not exist: ";
            msg.append(argv[index]);
            throw std::runtime_error(msg);
        }
    }

    if (sharedLibCompileTime && !sharedLib)
    {
        throw std::runtime_error("-compile-time can be used with -shared");
    }

    if (sharedLibCompileTime && jitRun)
    {
        throw std::runtime_error("-compile-time can't be used with -jit");
    }

    if (x86)
    {
        // tslang refuses a JIT for a target that is not the host's; say so here, before a
        // script is written, rather than report it as a failing program
        if (jitRun)
        {
            throw std::runtime_error("test-runner: -jit cannot run x86 code in the x64 compiler process");
        }

#ifdef WIN32
        tslang_opt += " -mtriple=i686-pc-windows-msvc";
#else
        throw std::runtime_error("test-runner: -x86 is supported on Windows only");
#endif
    }
}

int main(int argc, char **argv)
{
    try
    {
        std::vector<std::string> files;
        selectProgramBuild();
        readParams(argc, argv, files);
        tslang_opt = programBuildOptions() + tslang_opt;
        if (files.size() == 1)
        {
            // testFile writes the script when it uses one
            testFile(*files.begin());
        }
        else if (files.size() > 1)
        {
            testMutliFiles(files);
        }
        else
        {
            throw std::runtime_error("no file provided");
        }
    }
    catch (const std::exception &e)
    {
        std::cout << e.what() << std::endl;
        return 1;
    }

    return 0;
}
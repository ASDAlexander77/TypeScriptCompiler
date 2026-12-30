#ifndef TSLANG_IMPORTSCAN_H_
#define TSLANG_IMPORTSCAN_H_

#include "TypeScript/DataStructs.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ThreadPool.h"

#include <map>
#include <string>
#include <vector>

// The modules a program reaches, read from the import statements of the files (typescript::directSourceImports), so
// that they can start to be compiled before the program's own module says which they are.
struct ImportScan
{
    // canonical path -> its direct imports: every file reached, and the program
    // It may be incomplete (a file whose reading threw looks as if it imported nothing): a missing import is no proof.
    std::map<std::string, std::vector<std::string>> graph;
    // without the program, the biggest first
    std::vector<std::string> files;
    // a file met again on the way down, the program's among them: then `files` is empty
    bool cycle = false;
};

// What reading a file says goes to compileOptions.messageStream() once the file is read, whole, one file at a time: the
// scan's own threads write there from under one lock, so nothing else may write there meanwhile.
// The files are read on the pool, in a task group of their own: it waits for its own reads only. It needs a free thread
// of the pool: with other work running on every thread, or queued before its reads, it waits for that work too. Call it
// from outside the pool: from a thread of it, waiting runs whatever is queued.
ImportScan scanImports(const std::string &mainPath, const CompileOptions &compileOptions, llvm::ThreadPoolInterface &pool);

// the file as the file system has it; one that is not there, made absolute, with `.` and `..` removed
std::string canonicalPath(llvm::StringRef path);

#endif // TSLANG_IMPORTSCAN_H_

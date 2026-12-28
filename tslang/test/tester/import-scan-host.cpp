// The import scan (tslang/importscan.h): what it says of a program's modules, and that with a thread of the pool free it
// returns while another task of the pool is still blocked - as when the program's module is generated on the pool the
// scan reads on. The files and their imports are read by stand-ins for the parser: a line of a file names a file it
// imports.

#include "importscan.h"

#include "TypeScript/MLIRGen.h"

#include "mlir/IR/MLIRContext.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <vector>

std::unique_ptr<mlir::MLIRContext> createMLIRContext()
{
    return std::make_unique<mlir::MLIRContext>();
}

std::vector<std::string> typescript::directSourceImports(const mlir::MLIRContext &, const llvm::StringRef &fileName,
                                                         CompileOptions &)
{
    std::vector<std::string> imports;
    if (auto file = llvm::MemoryBuffer::getFile(fileName, /*IsText=*/true))
    {
        llvm::SmallVector<llvm::StringRef> lines;
        (*file)->getBuffer().split(lines, '\n', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
        for (auto line : lines)
        {
            llvm::SmallString<256> path(llvm::sys::path::parent_path(fileName));
            llvm::sys::path::append(path, line.trim());
            imports.push_back(canonicalPath(path));
        }
    }

    return imports;
}

static llvm::SmallString<256> folder;
static int failures = 0;

static std::string at(llvm::StringRef name)
{
    llvm::SmallString<256> path(folder);
    llvm::sys::path::append(path, name);
    return canonicalPath(path);
}

// `size` bytes at least: the imports, then empty lines
static void write(llvm::StringRef name, std::vector<std::string> imports, size_t size = 0)
{
    llvm::SmallString<256> path(folder);
    llvm::sys::path::append(path, name);
    std::error_code error;
    llvm::raw_fd_ostream os(path, error);
    auto text = llvm::join(imports, "\n") + "\n";
    os << text;
    if (text.size() < size)
    {
        os << std::string(size - text.size(), '\n');
    }
}

static void check(bool ok, llvm::StringRef what)
{
    if (!ok)
    {
        llvm::errs() << "import-scan: " << what << "\n";
        failures++;
    }
}

int main()
{
    if (llvm::sys::fs::createUniqueDirectory("tslang-import-scan", folder))
    {
        llvm::errs() << "import-scan: no temporary folder\n";
        return 1;
    }

    // as the scan names files: the temporary folder may be reached through a junction, or by a short name
    folder = canonicalPath(folder);

    write("main.ts", {"a.ts", "b.ts"});
    write("a.ts", {"c.ts"}, 200);
    write("b.ts", {"c.ts", "gone.ts"}, 200);
    write("c.ts", {}, 300);
    write("loop.ts", {"d.ts"});
    write("d.ts", {"e.ts"});
    write("e.ts", {"d.ts"});
    write("back.ts", {"f.ts"});
    write("f.ts", {"back.ts"});

    CompileOptions options;
    for (unsigned threads : {1, 2, 8})
    {
        llvm::StdThreadPool pool(llvm::hardware_concurrency(threads));

        // another task, running until the scan is back; a pool of one thread has no thread left for the scan then
        std::promise<void> started, release;
        auto released = release.get_future();
        std::shared_future<void> blocker;
        if (threads > 1)
        {
            blocker = pool.async([&] {
                started.set_value();
                // (not for ever: a scan that waits for this task fails the check below instead of hanging)
                released.wait_for(std::chrono::seconds(20));
            });
            started.get_future().wait();
        }

        auto scan = scanImports(at("main.ts"), options, pool);
        check(!blocker.valid() || blocker.wait_for(std::chrono::seconds(0)) != std::future_status::ready,
              "waited for the blocked task, threads " + std::to_string(threads));
        release.set_value();
        pool.wait();

        // the biggest first, those of one size in the order of their paths; one that is not there has no size
        check(!scan.cycle && scan.files == std::vector<std::string>{at("c.ts"), at("a.ts"), at("b.ts"), at("gone.ts")},
              "files");
        check(scan.graph.size() == 5 && scan.graph[at("main.ts")] == std::vector<std::string>{at("a.ts"), at("b.ts")} &&
                  scan.graph[at("b.ts")] == std::vector<std::string>{at("c.ts"), at("gone.ts")},
              "graph");

        // a cycle below the program, and one through it
        for (auto *program : {"loop.ts", "back.ts"})
        {
            auto cyclic = scanImports(at(program), options, pool);
            check(cyclic.cycle && cyclic.files.empty() && !cyclic.graph.empty(), "cycle");
        }
    }

    llvm::sys::fs::remove_directories(folder);
    return failures ? 1 : 0;
}

#include "importscan.h"
#include "heldmessages.h"

#include "TypeScript/MLIRGen.h"

#include "mlir/IR/MLIRContext.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>

std::unique_ptr<mlir::MLIRContext> createMLIRContext();

std::string canonicalPath(llvm::StringRef path)
{
    llvm::SmallString<256> canonical;
    if (!llvm::sys::fs::real_path(path, canonical))
    {
        return canonical.str().str();
    }

    canonical = path;
    llvm::sys::fs::make_absolute(canonical);
    llvm::sys::path::remove_dots(canonical, /*remove_dot_dot=*/true);
    return canonical.str().str();
}

ImportScan scanImports(const std::string &mainPath, const CompileOptions &compileOptions, llvm::ThreadPoolInterface &pool)
{
    ImportScan scan;
    auto &graph = scan.graph;
    auto program = canonicalPath(mainPath);

    std::mutex scanMutex;
    std::function<void(const std::string &)> visit;
    // the last declared: it waits for its tasks, which use all of the above
    llvm::ThreadPoolTaskGroup group(pool);
    visit = [&](const std::string &path) {
        {
            std::lock_guard<std::mutex> lock(scanMutex);
            if (!graph.try_emplace(path).second)
            {
                return;
            }
        }

        group.async([&, path] {
            auto context = createMLIRContext();
            context->disableMultithreading();
            auto options = compileOptions;
            options.isJit = false;
            // printed whole: other files are read at the same time (#2785)
            HeldMessages messages;
            options.messages = &messages;
            auto imports = typescript::directSourceImports(*context, path, options);
            {
                std::lock_guard<std::mutex> lock(scanMutex);
                messages.printTo(compileOptions.messageStream());
                graph[path] = imports;
            }

            for (auto &import : imports)
            {
                visit(import);
            }
        });
    };

    visit(program);
    group.wait();

    // a file met again on the way down is a cycle
    std::map<std::string, int> state;
    std::function<bool(const std::string &)> acyclic = [&](const std::string &path) {
        auto &visiting = state[path];
        if (visiting)
        {
            return visiting == 2;
        }

        visiting = 1;
        for (auto &import : graph[path])
        {
            if (!acyclic(import))
            {
                return false;
            }
        }

        state[path] = 2;
        return true;
    };

    if (!acyclic(program))
    {
        scan.cycle = true;
        return scan;
    }

    // the biggest first: the longest to compile, started last they were the last to end
    std::vector<std::pair<uint64_t, std::string>> sized;
    for (auto &[path, imports] : graph)
    {
        if (path != program)
        {
            uint64_t size = 0;
            llvm::sys::fs::file_size(path, size);
            sized.push_back({size, path});
        }
    }

    std::stable_sort(sized.begin(), sized.end(), [](auto &a, auto &b) { return a.first > b.first; });
    for (auto &[size, path] : sized)
    {
        scan.files.push_back(path);
    }

    return scan;
}

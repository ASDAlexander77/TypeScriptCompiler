#ifndef TSLANG_THREADCOUNT_H_
#define TSLANG_THREADCOUNT_H_

#include "llvm/Support/Threading.h"

#include <algorithm>

// The threads of a pool for --jobs or --jit-jobs: `asked`, or for 0 as many as the hardware has. No more than 1024:
// LLVM's pool compares the number of its threads as an int, and from 2^31 never ends.
inline unsigned threadCount(unsigned asked)
{
    return std::min(asked ? asked : llvm::hardware_concurrency().compute_thread_count(), 1024u);
}

#endif // TSLANG_THREADCOUNT_H_

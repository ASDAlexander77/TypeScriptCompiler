//===- AsyncRuntimeCommon.inc - Async runtime reference implementation ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements basic Async runtime API for supporting Async dialect
// to LLVM dialect lowering.
//
// Shared by TypeScriptRuntime/AsyncRuntime.cpp (built SHARED, for the JIT) and
// TypeScriptAsyncRuntime/AsyncRuntime.cpp (built STATIC, linked into AOT
// executables). Each of those files #includes this one inside its own
// MLIR_ASYNCRUNTIME_DEFINE_FUNCTIONS guard and appends its own consumer-specific
// tail (JIT export table vs. the MSVC `aligned_alloc` shim).
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// only the hooks: GC_enable_threads and the collector calls are in AsyncGCThreadsCommon.inc
#include "TypeScript/AsyncGCThreads.h"

using namespace mlir::runtime;

//===----------------------------------------------------------------------===//
// Async runtime API.
//===----------------------------------------------------------------------===//

namespace mlir
{
namespace runtime
{
namespace
{

    // Forward declare class defined below.
    class RefCounted;

    // -------------------------------------------------------------------------- //
    // The pool the runtime resumes coroutines on. It stands in for llvm::DefaultThreadPool, which
    // was the only thing that made every AOT executable link LLVMSupport (and LLVMDemangle on
    // Linux). It behaves the same way: one worker per hardware thread, started only when a task
    // is queued and no worker is idle, and `wait` returns once the queue is empty and no task is
    // running, including tasks queued by other tasks.
    //
    // One difference: a worker that waits in an `await` does not count against the limit. An async
    // function that awaits before its first suspension blocks its worker, and with as many of those
    // as there are hardware threads no worker was left to run what they waited for (#2724).
    // -------------------------------------------------------------------------- //

    class ThreadPool
    {
    public:
        ThreadPool() : maxConcurrency((std::max)(1u, std::thread::hardware_concurrency())), activeTasks(0), blockedTasks(0), stopping(false)
        {
        }

        ~ThreadPool()
        {
            {
                std::unique_lock<std::mutex> lock(mu);
                stopping = true;
            }

            taskAvailable.notify_all();
            for (auto &worker : workers)
            {
                worker.join();
            }
        }

        ThreadPool(const ThreadPool &) = delete;
        ThreadPool &operator=(const ThreadPool &) = delete;

        void async(std::function<void()> task)
        {
            {
                std::unique_lock<std::mutex> lock(mu);
                tasks.push_back(std::move(task));
                startWorkerIfNeeded();
            }

            taskAvailable.notify_one();
        }

        void wait()
        {
            std::unique_lock<std::mutex> lock(mu);
            allDone.wait(lock, [this] { return tasks.empty() && activeTasks == 0; });
        }

        unsigned getMaxConcurrency() const
        {
            return maxConcurrency;
        }

        // Runs `waiting`, which blocks this thread. On a worker, another may take its place meanwhile.
        template <typename F> void whileBlocked(F waiting)
        {
            if (!isWorker())
            {
                waiting();
                return;
            }

            {
                std::unique_lock<std::mutex> lock(mu);
                ++blockedTasks;
                startWorkerIfNeeded();
            }

            waiting();

            std::unique_lock<std::mutex> lock(mu);
            --blockedTasks;
        }

    private:
        static bool &isWorker()
        {
            static thread_local bool worker = false;
            return worker;
        }

        // Called with `mu` held. A worker is started only if every existing one already has a task to
        // run, and no more than maxConcurrency of them are not blocked.
        void startWorkerIfNeeded()
        {
            if (workers.size() < (std::min<size_t>)(activeTasks + tasks.size(), maxConcurrency + blockedTasks))
            {
                workers.emplace_back([this] { processTasks(); });
            }
        }

        void processTasks()
        {
            isWorker() = true;
            std::unique_lock<std::mutex> lock(mu);
            while (true)
            {
                taskAvailable.wait(lock, [this] { return stopping || !tasks.empty(); });
                if (tasks.empty())
                {
                    // stopping, with nothing left to run
                    return;
                }

                auto task = std::move(tasks.front());
                tasks.pop_front();
                ++activeTasks;

                lock.unlock();
                task();
                lock.lock();

                --activeTasks;
                if (tasks.empty() && activeTasks == 0)
                {
                    allDone.notify_all();
                }
            }
        }

        const unsigned maxConcurrency;
        std::mutex mu;
        std::condition_variable taskAvailable;
        std::condition_variable allDone;
        std::deque<std::function<void()>> tasks;
        std::vector<std::thread> workers;
        size_t activeTasks;
        // of the active ones, those that wait in an `await`
        size_t blockedTasks;
        bool stopping;
    };

    // -------------------------------------------------------------------------- //
    // AsyncRuntime orchestrates all async operations and Async runtime API is built
    // on top of the default runtime instance.
    // -------------------------------------------------------------------------- //

    class AsyncRuntime
    {
    public:
        AsyncRuntime() : numRefCountedObjects(0)
        {
        }

        ~AsyncRuntime()
        {
            threadPool.wait(); // wait for the completion of all async tasks
            assert(getNumRefCountedObjects() == 0 && "all ref counted objects must be destroyed");
        }

        int64_t getNumRefCountedObjects()
        {
            return numRefCountedObjects.load(std::memory_order_relaxed);
        }

        ThreadPool &getThreadPool()
        {
            return threadPool;
        }

    private:
        friend class RefCounted;

        // Count the total number of reference counted objects in this instance
        // of an AsyncRuntime. For debugging purposes only.
        void addNumRefCountedObjects()
        {
            numRefCountedObjects.fetch_add(1, std::memory_order_relaxed);
        }
        void dropNumRefCountedObjects()
        {
            numRefCountedObjects.fetch_sub(1, std::memory_order_relaxed);
        }

        std::atomic<int64_t> numRefCountedObjects;
        ThreadPool threadPool;
    };

    // -------------------------------------------------------------------------- //
    // A state of the async runtime value (token, value or group).
    // -------------------------------------------------------------------------- //

    class State
    {
    public:
        enum StateEnum : int8_t
        {
            // The underlying value is not yet available for consumption.
            kUnavailable = 0,
            // The underlying value is available for consumption. This state can not
            // transition to any other state.
            kAvailable = 1,
            // This underlying value is available and contains an error. This state can
            // not transition to any other state.
            kError = 2,
        };

        /* implicit */ State(StateEnum s) : state(s)
        {
        }
        /* implicit */ operator StateEnum()
        {
            return state;
        }

        bool isUnavailable() const
        {
            return state == kUnavailable;
        }
        bool isAvailable() const
        {
            return state == kAvailable;
        }
        bool isError() const
        {
            return state == kError;
        }
        bool isAvailableOrError() const
        {
            return isAvailable() || isError();
        }

        const char *debug() const
        {
            switch (state)
            {
            case kUnavailable:
                return "unavailable";
            case kAvailable:
                return "available";
            case kError:
                return "error";
            }
        }

    private:
        StateEnum state;
    };

    // -------------------------------------------------------------------------- //
    // A base class for all reference counted objects created by the async runtime.
    // -------------------------------------------------------------------------- //

    class RefCounted
    {
    public:
        RefCounted(AsyncRuntime *runtime, int64_t refCount = 1) : runtime(runtime), refCount(refCount)
        {
            runtime->addNumRefCountedObjects();
        }

        virtual ~RefCounted()
        {
            assert(refCount.load() == 0 && "reference count must be zero");
            runtime->dropNumRefCountedObjects();
        }

        RefCounted(const RefCounted &) = delete;
        RefCounted &operator=(const RefCounted &) = delete;

        void addRef(int64_t count = 1)
        {
            refCount.fetch_add(count);
        }

        void dropRef(int64_t count = 1)
        {
            int64_t previous = refCount.fetch_sub(count);
            assert(previous >= count && "reference count should not go below zero");
            if (previous == count)
                destroy();
        }

    protected:
        virtual void destroy()
        {
            delete this;
        }

    private:
        AsyncRuntime *runtime;
        std::atomic<int64_t> refCount;
    };

} // namespace

// Whether the process is exiting on Windows. ExitProcess terminates every other thread - the pool's
// workers too - and only then runs the DLLs' detach code, a DLL's static destructors among them.
// A static library's destructors run earlier, from `exit`, while the workers still run; and off
// Windows they always do.
static bool processIsExiting()
{
#ifdef _WIN32
    using ShutdownInProgressFn = BOOLEAN(NTAPI *)();
    static auto shutdownInProgress = reinterpret_cast<ShutdownInProgressFn>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlDllShutdownInProgress"));
    return shutdownInProgress != nullptr && shutdownInProgress();
#else
    return false;
#endif
}

// The default per-process instance of an async runtime, destroyed with the module.
//
// Except while the process exits on Windows (processIsExiting): its workers are gone then,
// terminated wherever they were, a task half done, a lock held. A runtime in a DLL - a `--emit=dll`
// library, the JIT's TypeScriptRuntime.dll - would wait in ~AsyncRuntime for a task no thread will
// finish, and the process never ends. A host hung so now and then: the worker running the last
// task woke the thread awaiting it before it counted the task done, and the host returned from
// main in between. Leaving the runtime alone loses nothing - the process is going away.
struct DefaultAsyncRuntime
{
    std::unique_ptr<AsyncRuntime> runtime = std::make_unique<AsyncRuntime>();

    ~DefaultAsyncRuntime()
    {
        if (processIsExiting())
        {
            (void)runtime.release();
        }
    }
};

// Returns the default per-process instance of an async runtime.
static std::unique_ptr<AsyncRuntime> &getDefaultAsyncRuntimeInstance()
{
    static DefaultAsyncRuntime instance;
    return instance.runtime;
}

static void resetDefaultAsyncRuntime()
{
    return getDefaultAsyncRuntimeInstance().reset();
}

static AsyncRuntime *getDefaultAsyncRuntime()
{
    return getDefaultAsyncRuntimeInstance().get();
}

// Async token provides a mechanism to signal asynchronous operation completion.
struct AsyncToken : public RefCounted
{
    // AsyncToken created with a reference count of 2 because it will be returned
    // to the `async.execute` caller and also will be later on emplaced by the
    // asynchronously executed task. If the caller immediately will drop its
    // reference we must ensure that the token will be alive until the
    // asynchronous operation is completed.
    AsyncToken(AsyncRuntime *runtime) : RefCounted(runtime, /*refCount=*/2), state(State::kUnavailable)
    {
    }

    std::atomic<State::StateEnum> state;

    // Pending awaiters are guarded by a mutex.
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::function<void()>> awaiters;
};

// Async value provides a mechanism to access the result of asynchronous
// operations. It owns the storage that is used to store/load the value of the
// underlying type, and a flag to signal if the value is ready or not.
struct AsyncValue : public RefCounted
{
    // AsyncValue similar to an AsyncToken created with a reference count of 2.
    AsyncValue(AsyncRuntime *runtime, int64_t size)
        : RefCounted(runtime, /*refCount=*/2), state(State::kUnavailable), storage(size)
    {
    }

    std::atomic<State::StateEnum> state;

    // Use vector of bytes to store async value payload.
    std::vector<std::byte> storage;

    // Pending awaiters are guarded by a mutex.
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::function<void()>> awaiters;
};

// Async group provides a mechanism to group together multiple async tokens or
// values to await on all of them together (wait for the completion of all
// tokens or values added to the group).
struct AsyncGroup : public RefCounted
{
    AsyncGroup(AsyncRuntime *runtime, int64_t size) : RefCounted(runtime), pendingTokens(size), numErrors(0), rank(0)
    {
    }

    std::atomic<int> pendingTokens;
    std::atomic<int> numErrors;
    std::atomic<int> rank;

    // Pending awaiters are guarded by a mutex.
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::function<void()>> awaiters;
};

// Adds references to reference counted runtime object.
extern "C" void mlirAsyncRuntimeAddRef(RefCountedObjPtr ptr, int64_t count)
{
    RefCounted *refCounted = static_cast<RefCounted *>(ptr);
    refCounted->addRef(count);
}

// Drops references from reference counted runtime object.
extern "C" void mlirAsyncRuntimeDropRef(RefCountedObjPtr ptr, int64_t count)
{
    RefCounted *refCounted = static_cast<RefCounted *>(ptr);
    refCounted->dropRef(count);
}

// Creates a new `async.token` in not-ready state.
extern "C" AsyncToken *mlirAsyncRuntimeCreateToken()
{
    AsyncToken *token = new AsyncToken(getDefaultAsyncRuntime());
    return token;
}

// Creates a new `async.value` in not-ready state.
extern "C" AsyncValue *mlirAsyncRuntimeCreateValue(int64_t size)
{
    AsyncValue *value = new AsyncValue(getDefaultAsyncRuntime(), size);
    return value;
}

// Create a new `async.group` in empty state.
extern "C" AsyncGroup *mlirAsyncRuntimeCreateGroup(int64_t size)
{
    AsyncGroup *group = new AsyncGroup(getDefaultAsyncRuntime(), size);
    return group;
}

extern "C" int64_t mlirAsyncRuntimeAddTokenToGroup(AsyncToken *token, AsyncGroup *group)
{
    std::unique_lock<std::mutex> lockToken(token->mu);
    std::unique_lock<std::mutex> lockGroup(group->mu);

    // Get the rank of the token inside the group before we drop the reference.
    int rank = group->rank.fetch_add(1);

    // HACK: ASD: to support dynamic size
    group->pendingTokens.fetch_add(1);

    auto onTokenReady = [group, token]()
    {
        // Increment the number of errors in the group.
        if (State(token->state).isError())
            group->numErrors.fetch_add(1);

        // If pending tokens go below zero it means that more tokens than the group
        // size were added to this group.
        assert(group->pendingTokens > 0 && "wrong group size");

        // Run all group awaiters if it was the last token in the group.
        if (group->pendingTokens.fetch_sub(1) == 1)
        {
            group->cv.notify_all();
            for (auto &awaiter : group->awaiters)
                awaiter();
        }
    };

    if (State(token->state).isAvailableOrError())
    {
        // Update group pending tokens immediately and maybe run awaiters.
        onTokenReady();
    }
    else
    {
        // Update group pending tokens when token will become ready. Because this
        // will happen asynchronously we must ensure that `group` is alive until
        // then, and re-ackquire the lock.
        group->addRef();

        token->awaiters.emplace_back([group, onTokenReady]()
                                        {
    // Make sure that `dropRef` does not destroy the mutex owned by the lock.
    {
        std::unique_lock<std::mutex> lockGroup(group->mu);
        onTokenReady();
    }
    group->dropRef(); });
    }

    return rank;
}

// Switches `async.token` to available or error state (terminatl state) and runs
// all awaiters.
static void setTokenState(AsyncToken *token, State state)
{
    assert(state.isAvailableOrError() && "must be terminal state");
    assert(State(token->state).isUnavailable() && "token must be unavailable");

    // Make sure that `dropRef` does not destroy the mutex owned by the lock.
    {
        std::unique_lock<std::mutex> lock(token->mu);
        token->state = state;
        token->cv.notify_all();
        for (auto &awaiter : token->awaiters)
            awaiter();
    }

    // Async tokens created with a ref count `2` to keep token alive until the
    // async task completes. Drop this reference explicitly when token emplaced.
    token->dropRef();
}

static void setValueState(AsyncValue *value, State state)
{
    assert(state.isAvailableOrError() && "must be terminal state");
    assert(State(value->state).isUnavailable() && "value must be unavailable");

    // Make sure that `dropRef` does not destroy the mutex owned by the lock.
    {
        std::unique_lock<std::mutex> lock(value->mu);
        value->state = state;
        value->cv.notify_all();
        for (auto &awaiter : value->awaiters)
            awaiter();
    }

    // Async values created with a ref count `2` to keep value alive until the
    // async task completes. Drop this reference explicitly when value emplaced.
    value->dropRef();
}

extern "C" void mlirAsyncRuntimeEmplaceToken(AsyncToken *token)
{
    setTokenState(token, State::kAvailable);
}

extern "C" void mlirAsyncRuntimeEmplaceValue(AsyncValue *value)
{
    setValueState(value, State::kAvailable);
}

extern "C" void mlirAsyncRuntimeSetTokenError(AsyncToken *token)
{
    setTokenState(token, State::kError);
}

extern "C" void mlirAsyncRuntimeSetValueError(AsyncValue *value)
{
    setValueState(value, State::kError);
}

extern "C" bool mlirAsyncRuntimeIsTokenError(AsyncToken *token)
{
    return State(token->state).isError();
}

extern "C" bool mlirAsyncRuntimeIsValueError(AsyncValue *value)
{
    return State(value->state).isError();
}

extern "C" bool mlirAsyncRuntimeIsGroupError(AsyncGroup *group)
{
    return group->numErrors.load() > 0;
}

extern "C" void mlirAsyncRuntimeAwaitToken(AsyncToken *token)
{
    std::unique_lock<std::mutex> lock(token->mu);
    if (!State(token->state).isAvailableOrError())
    {
        lock.unlock();
        getDefaultAsyncRuntime()->getThreadPool().whileBlocked([token] {
            std::unique_lock<std::mutex> lock(token->mu);
            token->cv.wait(lock, [token] { return State(token->state).isAvailableOrError(); });
        });
    }
}

extern "C" void mlirAsyncRuntimeAwaitValue(AsyncValue *value)
{
    std::unique_lock<std::mutex> lock(value->mu);
    if (!State(value->state).isAvailableOrError())
    {
        lock.unlock();
        getDefaultAsyncRuntime()->getThreadPool().whileBlocked([value] {
            std::unique_lock<std::mutex> lock(value->mu);
            value->cv.wait(lock, [value] { return State(value->state).isAvailableOrError(); });
        });
    }
}

extern "C" void mlirAsyncRuntimeAwaitAllInGroup(AsyncGroup *group)
{
    std::unique_lock<std::mutex> lock(group->mu);
    if (group->pendingTokens != 0)
    {
        lock.unlock();
        getDefaultAsyncRuntime()->getThreadPool().whileBlocked([group] {
            std::unique_lock<std::mutex> lock(group->mu);
            group->cv.wait(lock, [group] { return group->pendingTokens == 0; });
        });
    }
}

// Returns a pointer to the storage owned by the async value.
extern "C" ValueStorage mlirAsyncRuntimeGetValueStorage(AsyncValue *value)
{
    assert(!State(value->state).isError() && "unexpected error state");
    return value->storage.data();
}

extern "C" void mlirAsyncRuntimeExecute(CoroHandle handle, CoroResume resume)
{
    auto *runtime = getDefaultAsyncRuntime();
    runtime->getThreadPool().async([handle, resume]()
                                    { typescript::asyncgc::ThreadRegistration gcThread; (*resume)(handle); });
}

extern "C" void mlirAsyncRuntimeAwaitTokenAndExecute(AsyncToken *token, CoroHandle handle, CoroResume resume)
{
    auto execute = [handle, resume]()
    { (*resume)(handle); };
    std::unique_lock<std::mutex> lock(token->mu);
    if (State(token->state).isAvailableOrError())
    {
        lock.unlock();
        execute();
    }
    else
    {
        token->awaiters.emplace_back([execute]()
                                        { execute(); });
    }
}

extern "C" void mlirAsyncRuntimeAwaitValueAndExecute(AsyncValue *value, CoroHandle handle, CoroResume resume)
{
    auto execute = [handle, resume]()
    { (*resume)(handle); };
    std::unique_lock<std::mutex> lock(value->mu);
    if (State(value->state).isAvailableOrError())
    {
        lock.unlock();
        execute();
    }
    else
    {
        value->awaiters.emplace_back([execute]()
                                        { execute(); });
    }
}

extern "C" void mlirAsyncRuntimeAwaitAllInGroupAndExecute(AsyncGroup *group, CoroHandle handle, CoroResume resume)
{
    auto execute = [handle, resume]()
    { (*resume)(handle); };
    std::unique_lock<std::mutex> lock(group->mu);
    if (group->pendingTokens == 0)
    {
        lock.unlock();
        execute();
    }
    else
    {
        group->awaiters.emplace_back([execute]()
                                        { execute(); });
    }
}

extern "C" int64_t mlirAsyncRuntimGetNumWorkerThreads()
{
    return getDefaultAsyncRuntime()->getThreadPool().getMaxConcurrency();
}

//===----------------------------------------------------------------------===//
// Small async runtime support library for testing.
//===----------------------------------------------------------------------===//

extern "C" void mlirAsyncRuntimePrintCurrentThreadId()
{
    static thread_local std::thread::id thisId = std::this_thread::get_id();
    std::cout << "Current thread id: " << thisId << std::endl;
}

} // namespace runtime
} // namespace mlir

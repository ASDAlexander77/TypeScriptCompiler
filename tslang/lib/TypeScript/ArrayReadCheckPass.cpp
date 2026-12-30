#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "scanner_enums.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "pass"

namespace mlir_ts = mlir::typescript;

// --check-reads: an array element read past the array's end, or at a negative index, throws a RangeError.
//
// MLIRGen marks the place of each element it reads (ARRAY_CHECK_READ_ATTR_NAME) and makes the module's
// `.array_read_check(index, length)` (without a default library, which has the RangeError, only for a program with
// kernels: the check is an assert). It can't call it there: `a[i] = v` begins as a read of `a[i]`, whose place the
// store then takes, and a store past the end grows the array. Here what was read only for its place has a load nobody
// uses, so it is left alone; `a[i] += v` uses it, and is checked.
//
// Before the affine lowering: that makes a call in a `try` an invoke of its handler, and what it makes is what -mm=own's
// inference and the releases on an exception (UnwindReleasePass) read. A check they see is an ordinary call.

namespace
{

class ArrayReadCheckPass : public mlir::PassWrapper<ArrayReadCheckPass, mlir::OperationPass<mlir::ModuleOp>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ArrayReadCheckPass)

    llvm::StringRef getArgument() const override
    {
        return "ts-array-read-check";
    }

    void runOnOperation() override
    {
        auto module = getOperation();

        functionsStoring.clear();
        llvm::SmallVector<mlir_ts::ElementRefOp> reads;
        module.walk([&](mlir_ts::ElementRefOp elementRefOp) {
            if (elementRefOp->hasAttr(ARRAY_CHECK_READ_ATTR_NAME) && isRead(elementRefOp))
            {
                reads.push_back(elementRefOp);
            }
        });

        if (reads.empty())
        {
            return;
        }

        auto check = module.lookupSymbol<mlir_ts::FuncOp>(ARRAY_READ_CHECK_FUNC_NAME);
        for (auto elementRefOp : reads)
        {
            mlir::OpBuilder builder(elementRefOp);
            auto location = elementRefOp.getLoc();
            auto length = builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), elementRefOp.getArray());
            // no default library, no RangeError: a failing assert, each at its own line
            if (!check)
            {
                if (elementRefOp->getAttrOfType<mlir::BoolAttr>(ARRAY_CHECK_READ_ATTR_NAME).getValue())
                {
                    elementRefOp.emitError("--check-reads: the module has no ") << ARRAY_READ_CHECK_FUNC_NAME;
                    signalPassFailure();
                    return;
                }

                assertInside(builder, location, elementRefOp.getIndex(), length);
                continue;
            }

            // (the index signed, for a negative one to stay negative)
            llvm::SmallVector<mlir::Value, 2> operands{asInteger(builder, location, elementRefOp.getIndex(), 32), length};
            if (storesElements(elementRefOp->getParentOfType<mlir::FunctionOpInterface>()))
            {
                operands[1] = asInteger(builder, location, length, 32);
            }

            for (auto [operand, type] : llvm::zip_equal(operands, check.getFunctionType().getInputs()))
            {
                if (operand.getType() != type)
                {
                    operand = builder.create<mlir_ts::CastOp>(location, type, operand);
                }
            }

            builder.create<mlir_ts::CallOp>(location, check, operands);
        }
    }

  private:
    // Whether the function stores an array's element. The check is the cheaper with the width of the loop's other
    // tests: `i < a.length` is of 64 bits, a length's own size, and LLVM drops a check of 64 behind it (but for the copy
    // of the loop where a 32-bit index wraps); a store's test of whether it grows the array is of 32, an index's. The
    // check stays in a loop that stores. Measured over loops of both kinds, some are up to 6 times slower with the other
    // width; both compares together are slower than either.
    bool storesElements(mlir::Operation *function)
    {
        auto [it, inserted] = functionsStoring.try_emplace(function, false);
        if (inserted && function)
        {
            it->second = function->walk([](mlir_ts::StoreOp storeOp) {
                                     auto place = storeOp.getReference().getDefiningOp<mlir_ts::ElementRefOp>();
                                     return place && mlir::isa<mlir_ts::ArrayType>(place.getArray().getType())
                                         ? mlir::WalkResult::interrupt()
                                         : mlir::WalkResult::advance();
                                 }).wasInterrupted();
        }

        return it->second;
    }

    llvm::DenseMap<mlir::Operation *, bool> functionsStoring;

    static mlir::Value asInteger(mlir::OpBuilder &builder, mlir::Location location, mlir::Value value, unsigned width)
    {
        auto type = builder.getIntegerType(width, /*isSigned=*/true);
        return value.getType() == type ? value : builder.create<mlir_ts::CastOp>(location, type, value);
    }

    static void assertInside(mlir::OpBuilder &builder, mlir::Location location, mlir::Value index, mlir::Value length)
    {
        auto signedIndex = asInteger(builder, location, asInteger(builder, location, index, 32), 64);
        auto zero = builder.create<mlir_ts::ConstantOp>(location, signedIndex.getType(), builder.getIntegerAttr(signedIndex.getType(), 0));
        auto holds = [&](SyntaxKind opCode, mlir::Value limit) {
            auto inside = builder.create<mlir_ts::LogicalBinaryOp>(location, mlir_ts::BooleanType::get(builder.getContext()),
                                                                   builder.getI32IntegerAttr((int)opCode), signedIndex, limit);
            builder.create<mlir_ts::AssertOp>(location, inside, mlir::Value(),
                                              builder.getStringAttr("Invalid array index: an element read outside the array"));
        };

        holds(SyntaxKind::GreaterThanEqualsToken, zero);
        holds(SyntaxKind::LessThanToken, asInteger(builder, location, length, 64));
    }

    // whether the program uses what it reads there: `a[i] = v` reads `a[i]` for its place only
    static bool isRead(mlir_ts::ElementRefOp elementRefOp)
    {
        // (what `.raw` of a template's strings is made with: the texts as written are kept past the array's length)
        if (auto funcOp = elementRefOp->getParentOfType<mlir_ts::FuncOp>(); funcOp && funcOp.getName().starts_with(".template_raw"))
        {
            return false;
        }

        if (elementRefOp->hasAttr(ARRAY_ALWAYS_READ_ATTR_NAME))
        {
            return true;
        }

        return llvm::any_of(elementRefOp->getUsers(), [](mlir::Operation *user) {
            return !mlir::isa<mlir_ts::LoadOp>(user) || !user->use_empty();
        });
    }
};

} // namespace

#undef DEBUG_TYPE

std::unique_ptr<mlir::Pass> mlir_ts::createArrayReadCheckPass()
{
    return std::make_unique<ArrayReadCheckPass>();
}

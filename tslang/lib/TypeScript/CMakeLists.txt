message(STATUS ">>> lib >>> TypeScript")

set_Options()

include_directories(
    ${PROJECT_SOURCE_DIR}/ts-new-parser
    )

link_directories(
    ${PROJECT_SOURCE_DIR}/ts-new-parser
    )

add_mlir_dialect_library(MLIRTypeScript
    TypeScriptDialect.cpp
    TypeScriptOps.cpp
    TypeScriptDialectTranslation.cpp
    AsyncDialectTranslation.cpp
    DiagnosticHelper.cpp
    CppMangler.cpp
    MLIRGen.cpp
    MLIRGenAccessCall.cpp
    MLIRGenCast.cpp
    MLIRGenClasses.cpp
    MLIRGenExpressions.cpp
    MLIRGenFunctions.cpp
    MLIRGenGenerics.cpp
    MLIRGenInterfaces.cpp
    MLIRGenJsx.cpp
    MLIRGenMemberTable.cpp
    MLIRGenModule.cpp
    MLIRGenStatements.cpp
    MLIRGenTypes.cpp
    MLIRGenVariables.cpp
    LowerToAffineLoops.cpp
    LowerToLLVM.cpp
    RelocateConstantPass.cpp
    ArrayReceiverPass.cpp
  StringAppendBuilderPass.cpp
    OwnershipVerifierPass.cpp
    OwnershipInferencePass.cpp
    OwnershipInferenceBorrowers.cpp
    OwnershipInferenceClosures.cpp
    OwnershipInferenceDiagnostics.cpp
    OwnershipInferenceEdgeReleases.cpp
    OwnershipInferenceGlobalReads.cpp
    OwnershipInferenceKeptParams.cpp
    OwnershipInferenceMoves.cpp
    OwnershipInferencePlaceReads.cpp
    OwnershipInferenceReadsAfterMove.cpp
    OwnershipInferenceRecords.cpp
    OwnershipSignaturePass.cpp
    OwnershipSignatureCallbacks.cpp
    OwnershipSignatureClosedWorld.cpp
    ProgramClassFacts.cpp
    OwnershipSignatureFieldLocals.cpp
    OwnershipSignatureGenerators.cpp
    OwnershipSignatureGlobals.cpp
    OwnershipSignatureInterfaces.cpp
    OwnershipSignatureKeepers.cpp
    OwnershipSignatureFieldTakes.cpp
    OwnershipSignatureRecords.cpp
    OwnershipSignatureResolve.cpp
    LostTupleWritePass.cpp
    InterfaceTupleReadsPass.cpp
    OwnedReturnConsumptionPass.cpp
    StackPromotionPass.cpp
    UnwindReleasePass.cpp
    ArrayReadCheckPass.cpp
    BorrowFactsExportPass.cpp
    BorrowedParamsPass.cpp
    GCPass.cpp
    ProcessHeapPass.cpp
    InlinedLocationPass.cpp
    DebugStepLocationsPass.cpp
    AsyncTargetWidthPass.cpp
    ObjDumper.cpp
    LibraryDeclarations.cpp
    DeclarationPrinter.cpp
    
    ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/ts-new-parser

    DEPENDS
    MLIRTypeScriptOpsIncGen

    LINK_LIBS PUBLIC
    ts-new-parser-lib
    MLIRIR
    # mlir::parseType: the slot types of the own facts read from an object (--own-facts)
    MLIRAsmParser
    )

# Precompiled headers (TSLANG_PCH, see the top CMakeLists.txt): the headers most of these sources
# include - the dialect and its generated ops, and the MLIR and LLVM ones under them. The sources are
# compiled by the object library add_mlir_dialect_library makes (obj.MLIRTypeScript) when there is one.
if (TSLANG_PCH)
    set(mlir_typescript_pch_target MLIRTypeScript)
    if (TARGET obj.MLIRTypeScript)
        set(mlir_typescript_pch_target obj.MLIRTypeScript)
    endif()
    target_precompile_headers(${mlir_typescript_pch_target} PRIVATE
        <llvm/ADT/SmallVector.h>
        <llvm/ADT/ScopeExit.h>
        <llvm/ADT/TypeSwitch.h>
        <llvm/Support/Debug.h>
        <mlir/IR/Builders.h>
        <mlir/IR/BuiltinOps.h>
        <mlir/Pass/Pass.h>
        <mlir/Dialect/LLVMIR/LLVMDialect.h>
        <TypeScript/TypeScriptDialect.h>
        <TypeScript/TypeScriptOps.h>
        <TypeScript/Passes.h>
    )
endif()

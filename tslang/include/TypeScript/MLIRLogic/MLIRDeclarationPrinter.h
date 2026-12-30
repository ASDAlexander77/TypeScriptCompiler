#ifndef TYPESCRIPT_MLIRGENLOGIC_DECLARATIONPRINTER_H
#define TYPESCRIPT_MLIRGENLOGIC_DECLARATIONPRINTER_H

#include "TypeScript/MLIRLogic/MLIRGenStore.h"

#include "llvm/Support/raw_ostream.h"

using llvm::raw_ostream;

namespace typescript
{
    class MLIRDeclarationPrinter
    {
        raw_ostream &os;

    public:
        // see MLIRPrinter::getClassSpecialization
        using ClassSpecializationFn = std::function<bool(mlir_ts::ClassType, std::string &, SmallVectorImpl<mlir::Type> &)>;

        // see MLIRPrinter::getRecursiveAliasName
        using RecursiveAliasNameFn = std::function<std::string(mlir::Type)>;

        // see MLIRPrinter::getMembersAsWritten
        using MembersAsWrittenFn = std::function<SmallVector<mlir::Type>(mlir_ts::UnionType)>;

        MLIRDeclarationPrinter(raw_ostream &os, ClassSpecializationFn getClassSpecialization = {}, RecursiveAliasNameFn getRecursiveAliasName = {},
                               MembersAsWrittenFn getMembersAsWritten = {})
            : os(os), getClassSpecialization(std::move(getClassSpecialization)), getRecursiveAliasName(std::move(getRecursiveAliasName)),
              getMembersAsWritten(std::move(getMembersAsWritten)) {};

        // object types are references (object-literal references; not under -mm=own yet): `{...}` an object type, a
        // named value tuple `[x: T]`, no @boxed (MLIRPrinter::objectTypesAreReferences)
        bool objectTypesAreReferences = true;

        void printTypeDeclaration(StringRef, NamespaceInfo::TypePtr, mlir::Type);
        void printEnum(StringRef, NamespaceInfo::TypePtr, mlir::DictionaryAttr);
        void printVariableDeclaration(StringRef, NamespaceInfo::TypePtr, mlir::Type, bool, StringRef = StringRef());
        void print(StringRef, NamespaceInfo::TypePtr, mlir_ts::FunctionType, StringRef = StringRef(),
                   ArrayRef<int32_t> ownKeeps = {}, ArrayRef<int32_t> ownBorrows = {}, ArrayRef<int32_t> ownLends = {},
                   bool ownRecord = false, ArrayRef<int32_t> ownImmortalizes = {}, bool stdcall = false);
        void print(ClassInfo::TypePtr);
        void print(InterfaceInfo::TypePtr);
        void printGenericClass(NamespaceInfo::TypePtr, StringRef);

    protected:
        ClassSpecializationFn getClassSpecialization;
        RecursiveAliasNameFn getRecursiveAliasName;
        MembersAsWrittenFn getMembersAsWritten;
        // the alias being declared, by its full name: it names itself inside without its namespace, as its source does
        std::string declaredAlias;

        void newline();
        void printBeforeDeclaration();
        void printAsFieldName(mlir::Attribute);
        void printAsValue(mlir::Attribute);
        void printFloatValue(const APFloat &, raw_ostream &, bool * = nullptr);
        bool filterName(StringRef);
        bool filterField(mlir::Attribute);
        void printParams(ArrayRef<mlir::Type>, mlir::Type);
        void printOwnMarkers(ArrayRef<int32_t>, ArrayRef<int32_t>, ArrayRef<int32_t>, bool, bool, unsigned,
                             ArrayRef<int32_t> = {});
        void printFunction(StringRef, ArrayRef<mlir::Type>, mlir::Type);
        void printMethod(bool, StringRef, ArrayRef<mlir::Type>, mlir::Type, mlir::Type, bool = false);
        void printAccessor(bool, StringRef, StringRef, mlir_ts::AccessLevel, ArrayRef<mlir::Type>, mlir::Type, mlir::Type, StringRef);
        void printIndexer(mlir::Type, mlir::Type);
        void printNamespaceBegin(NamespaceInfo::TypePtr);
        void printNamespaceEnd(NamespaceInfo::TypePtr);
        void print(mlir::Type);
    };

} // namespace typescript 

#undef DEBUG_TYPE

#endif // TYPESCRIPT_MLIRGENLOGIC_DECLARATIONPRINTER_H

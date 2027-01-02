// Module, discovery, include/import driver methods of MLIRGenImpl (see MLIRGenImpl.h).

// Included first, before MLIRGenImpl.h: MLIRGenImpl.h transitively pulls in ts-new-parser's
// config.h and MLIRGenContextDefines.h, which #define single-letter macros (S(x), V(x), ...)
// for terse AST/MLIR construction. llvm/Support/CommandLine.h and FormattedStream.h,
// transitively included by the two headers below, use those same letters as ordinary
// identifiers (parameter and member names), so those macros corrupt them if already active.
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetMachine.h"

#include "TypeScript/ObjDumper.h"
#include "TypeScript/LibraryDeclarations.h"

#include "MLIRGenImpl.h"
#include "TypeScript/RecursiveTypeAliases.h"



#include "mlir/IR/Verifier.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Support/FileUtilities.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/xxhash.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/ToolOutputFile.h"

#include <set>
#include <mutex>

namespace typescript
{
namespace mlirgen
{

    // the errors said so far: a statement that failed with one of its own needs no "failed statement" after it
    static size_t errorCount(const mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> *messages)
    {
        if (!messages)
        {
            return 0;
        }

        return llvm::count_if(*messages, [](const std::unique_ptr<mlir::Diagnostic> &diag) {
            return diag->getSeverity() == mlir::DiagnosticSeverity::Error;
        });
    }

    // the parser is tsc's, and its messages keep tsc's numbers: TS1005 is shown as tslang(1005) (TSLANG_CODE)
    static std::string parserCode(number code)
    {
        return code > 0 ? "[tslang(" + std::to_string(static_cast<long long>(code)) + ")] " : std::string();
    }

    mlir::LogicalResult MLIRGenImpl::report(SourceFile module, const std::vector<SourceFile> &includeFiles)
    {
        // output diag info
        auto hasAnyError = false;
        auto fileName = convertWideToUTF8(module->fileName);
        for (auto diag : module->parseDiagnostics)
        {
            hasAnyError |= diag.category == DiagnosticCategory::Error;
            if (diag.category == DiagnosticCategory::Error)
            {
                emitError(loc2(module, fileName, diag.start, diag.length)) << parserCode(diag.code) << convertWideToUTF8(diag.messageText);
            }
            else
            {
                emitWarning(loc2(module, fileName, diag.start, diag.length)) << parserCode(diag.code) << convertWideToUTF8(diag.messageText);
            }
        }

        for (auto incFile : includeFiles)
        {
            auto fileName = convertWideToUTF8(incFile->fileName);
            for (auto diag : incFile->parseDiagnostics)
            {
                hasAnyError |= diag.category == DiagnosticCategory::Error;
                if (diag.category == DiagnosticCategory::Error)
                {
                    emitError(loc2(incFile, fileName, diag.start, diag.length)) << parserCode(diag.code) << convertWideToUTF8(diag.messageText);
                }
                else
                {
                    emitWarning(loc2(incFile, fileName, diag.start, diag.length)) << parserCode(diag.code) << convertWideToUTF8(diag.messageText);
                }
            }
        }

        return hasAnyError ? mlir::failure() : mlir::success();
    }

    std::pair<SourceFile, std::vector<SourceFile>> MLIRGenImpl::loadMainSourceFile()
    {
        const auto *sourceBuf = sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID());
        auto sourceFileLoc = mlir::FileLineColLoc::get(builder.getContext(),
                    sourceBuf->getBufferIdentifier(), /*line=*/0, /*column=*/0);
        return loadSourceBuf(sourceFileLoc, sourceBuf, true);
    }    

    std::pair<SourceFile, std::vector<SourceFile>> MLIRGenImpl::loadSourceFile(SMLoc loc)
    {
        const auto *sourceBuf = sourceMgr.getMemoryBuffer(sourceMgr.FindBufferContainingLoc(loc));
        auto sourceFileLoc = mlir::FileLineColLoc::get(builder.getContext(),
                    sourceBuf->getBufferIdentifier(), /*line=*/0, /*column=*/0);
        return loadSourceBuf(sourceFileLoc, sourceBuf, true);
    }

    std::vector<std::string> MLIRGenImpl::directSourceImports()
    {
        std::vector<std::string> imports;
        const auto *sourceBuf = sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID());
        auto sourceFileLoc = mlir::FileLineColLoc::get(builder.getContext(), sourceBuf->getBufferIdentifier(), 0, 0);
        // not as the main file: lib.d.ts is no import
        auto [source, includeFiles] = loadSourceBuf(sourceFileLoc, sourceBuf, false);
        if (!source)
        {
            return imports;
        }

        for (auto statement : source->statements)
        {
            Expression moduleSpecifier;
            if (statement == SyntaxKind::ImportDeclaration)
            {
                moduleSpecifier = statement.as<ImportDeclaration>()->moduleSpecifier;
            }
            else if (statement == SyntaxKind::ExportDeclaration)
            {
                moduleSpecifier = statement.as<ExportDeclaration>()->moduleSpecifier;
            }

            if (!moduleSpecifier || moduleSpecifier != SyntaxKind::StringLiteral)
            {
                continue;
            }

            auto specifier = convertWideToUTF8(moduleSpecifier.as<ts::StringLiteral>()->text);
            if (existsImportAt(importLibraryPath(specifier)))
            {
                continue;
            }

            auto filePath = includeFilePath(specifier);
            if (!sys::fs::is_regular_file(filePath) || StringRef(filePath).ends_with(".d.ts"))
            {
                continue;
            }

            auto canonical = canonicalFilePath(filePath);
            if (!llvm::is_contained(imports, canonical))
            {
                imports.push_back(std::move(canonical));
            }
        }

        return imports;
    }

    std::string MLIRGenImpl::canonicalFilePath(StringRef filePath)
    {
        // real_path also folds a Windows spelling that differs only in case
        SmallString<256> canonical;
        if (!sys::fs::real_path(filePath, canonical))
        {
            return canonical.str().str();
        }

        // no such file: the path made absolute, with `.` and `..` removed
        canonical = filePath;
        sys::fs::make_absolute(canonical);
        sys::path::remove_dots(canonical, /*remove_dot_dot=*/true);
        return canonical.str().str();
    }

    std::string MLIRGenImpl::moduleSymbolSuffix(StringRef filePath)
    {
        // (the stem too as the file system has it: Windows finds `M1.ts` as `m1.ts`, and the module's symbols are named
        // by this in every compile that reads it)
        auto canonicalPath = canonicalFilePath(filePath);
        std::string suffix(llvm::sys::path::stem(llvm::sys::path::filename(canonicalPath)));
        suffix.append("_");
        suffix.append(std::to_string(llvm::xxh3_64bits(canonicalPath)));
        return suffix;
    }

    std::string MLIRGenImpl::moduleNamespaceName(StringRef suffix)
    {
        // an identifier: the declarations of a library are written with it (`namespace m1_123 { ... }`)
        std::string name;
        if (suffix.empty() || !llvm::isAlpha(suffix.front()))
        {
            name = "m_";
        }

        for (auto c : suffix)
        {
            name.push_back(llvm::isAlnum(c) ? c : '_');
        }

        return name;
    }

    static std::string fileKey(SourceFile sourceFile);

    // Has the source declarations written by hand beside it, `lib.d.ts` of `lib.ts`? What uses it binds the names written
    // there, as a program does those of the default library, which is built so. One tslang wrote says the names itself.
    bool MLIRGenImpl::hasWrittenDeclarations(StringRef canonicalPath)
    {
        auto [known, isNew] = writtenDeclarations.try_emplace(canonicalPath, false);
        if (isNew)
        {
            SmallString<256> path(canonicalPath);
            sys::path::replace_extension(path, ".d.ts");
            if (auto buffer = llvm::MemoryBuffer::getFile(path))
            {
                known->second = !isLibraryDeclarationsText((*buffer)->getBuffer());
            }
        }

        return known->second;
    }

    bool MLIRGenImpl::isModuleFile(SourceFile module)
    {
        auto key = fileKey(module);
        // (a .d.ts declares what something else defines, by the names that has)
        if (StringRef(key).ends_with(".d.ts") || defaultLibFiles.contains(key) || hasWrittenDeclarations(key))
        {
            return false;
        }

        if (defaultExportByFile.count(key) || exportEqualsByFile.count(key))
        {
            return true;
        }

        return llvm::any_of(module->statements, [](Statement &statement) {
            switch ((SyntaxKind)statement)
            {
            case SyntaxKind::ImportDeclaration:
            case SyntaxKind::ExportDeclaration:
            case SyntaxKind::ExportAssignment:
                return true;
            case SyntaxKind::ImportEqualsDeclaration:
                return statement.as<ImportEqualsDeclaration>()->moduleReference == SyntaxKind::ExternalModuleReference;
            default:
                return hasModifier(statement, SyntaxKind::ExportKeyword);
            }
        });
    }

    // `interface Worker { name: string }` of a program: it is its own, while a class of the library has the name in the same
    // namespace, and was what the name gave (a crash, #3018). The file's types that name it name it otherwise; what is made
    // of the name as a value (`new Worker(...)`) is the library's, as in TypeScript.
    void MLIRGenImpl::renameInterfacesNamedAsLibraryClasses(SourceFile module)
    {
        if (isGeneratingDefaultLib() || StringRef(fileKey(module)).ends_with(".d.ts") || defaultLibFiles.contains(fileKey(module)))
        {
            return;
        }

        // (`interface Error { code?: number }` of a file that is no module adds to the one of the language)
        auto isModule = llvm::any_of(module->statements, [](auto statement) {
            return statement == SyntaxKind::ImportDeclaration || statement == SyntaxKind::ExportDeclaration
                || statement == SyntaxKind::ExportAssignment || hasModifier(statement, SyntaxKind::ExportKeyword);
        });
        static const llvm::StringSet<> ofLanguage{"Array", "ArrayBuffer", "Boolean", "DataView", "Date", "Error", "EvalError", "Function",
            "Generator", "Iterable", "Iterator", "Map", "Number", "Object", "Promise", "RangeError", "ReadonlyArray", "ReferenceError",
            "RegExp", "Set", "String", "Symbol", "SyntaxError", "TypeError", "URIError", "WeakMap", "WeakRef", "WeakSet", "AggregateError"};

        llvm::StringSet<> names;
        for (auto statement : module->statements)
        {
            if (statement == SyntaxKind::InterfaceDeclaration && !hasModifier(statement, SyntaxKind::DeclareKeyword))
            {
                auto name = MLIRHelper::getName(statement.as<InterfaceDeclaration>()->name);
                if (defaultLibClassNames.contains(name) && (isModule || !ofLanguage.contains(name)))
                {
                    names.insert(name);
                }
            }
        }

        if (names.empty())
        {
            return;
        }

        auto rename = [&](Node nameNode) {
            if (nameNode == SyntaxKind::Identifier && names.contains(MLIRHelper::getName(nameNode)))
            {
                auto identifier = nameNode.as<Identifier>();
                identifier->escapedText = identifier->escapedText + S("__own");
            }
        };
        VisitorAST types([&](Node node) {
            if (node == SyntaxKind::InterfaceDeclaration)
            {
                rename(node.as<InterfaceDeclaration>()->name);
            }
            else if (node == SyntaxKind::TypeReference)
            {
                rename(node.as<TypeReferenceNode>()->typeName);
            }
            else if (node == SyntaxKind::HeritageClause)
            {
                for (auto type : node.as<HeritageClause>()->types)
                {
                    rename(type->expression);
                }
            }
        });
        types.visit(module);
    }

    void MLIRGenImpl::enterModuleNamespace(SourceFile module)
    {
        // a module is at the top, whichever module imports it
        currentNamespace = rootNamespace;
        // (the classes another extends, mayHoldSubclass)
        VisitorAST extendedClasses([&](Node node) {
            if (node == SyntaxKind::HeritageClause && node.as<HeritageClause>()->token == SyntaxKind::ExtendsKeyword)
            {
                for (auto type : node.as<HeritageClause>()->types)
                {
                    auto name = type->expression;
                    while (name == SyntaxKind::PropertyAccessExpression)
                    {
                        name = name.as<PropertyAccessExpression>()->name.as<Expression>();
                    }

                    if (name == SyntaxKind::Identifier)
                    {
                        extendedClassNames.insert(MLIRHelper::getName(name.as<Identifier>()));
                    }
                }
            }
        });
        extendedClasses.visit(module);

        if (!isModuleFile(module))
        {
            renameInterfacesNamedAsLibraryClasses(module);

            // a variable of the program named as a function of the default library (`const log: string[] = []` beside its
            // `declare function log(x: number): number`, the C function) is the program's own, as a function is
            // (getNameOfFunction). Known before any code is: a function above it may name it
            if (!libraryFunctionNames.empty() && !isGeneratingDefaultLib())
            {
                std::function<void(Node)> addNames = [&](Node name) {
                    if (name == SyntaxKind::Identifier)
                    {
                        if (auto text = MLIRHelper::getName(name.as<Identifier>()); libraryFunctionNames.contains(text))
                        {
                            shadowingVariableNames.insert(text);
                        }
                    }
                    else if (name == SyntaxKind::ObjectBindingPattern || name == SyntaxKind::ArrayBindingPattern)
                    {
                        auto addElement = [&](Node element) {
                            if (element == SyntaxKind::BindingElement)
                            {
                                addNames(element.as<BindingElement>()->name);
                            }
                        };
                        if (name == SyntaxKind::ObjectBindingPattern)
                        {
                            for (auto element : name.as<ObjectBindingPattern>()->elements) addElement(element);
                        }
                        else
                        {
                            for (auto element : name.as<ArrayBindingPattern>()->elements) addElement(element);
                        }
                    }
                };
                for (auto statement : module->statements)
                {
                    if (statement == SyntaxKind::VariableStatement && !hasModifier(statement, SyntaxKind::DeclareKeyword))
                    {
                        for (auto declaration : statement.as<VariableStatement>()->declarationList->declarations)
                        {
                            addNames(declaration->name);
                        }
                    }
                }
            }

            return;
        }

        registerNamespace(moduleNamespaceName(moduleSymbolSuffix(fileKey(module))));
        currentNamespace->isModule = true;
    }

    SmallVector<NamespaceInfo::TypePtr> MLIRGenImpl::importedModules(StringRef specifier)
    {
        SmallVector<NamespaceInfo::TypePtr> modules;
        auto add = [&](StringRef name) {
            // (a script, or a module that exports nothing: none)
            if (auto found = rootNamespace->namespacesMap.find(name); found != rootNamespace->namespacesMap.end())
            {
                modules.push_back(found->second);
            }
        };

        auto libraryPath = importLibraryPath(specifier);
        if (existsImportAt(libraryPath))
        {
            for (auto &name : libraryModuleNames.lookup(canonicalFilePath(libraryPath)))
            {
                add(name);
            }

            return modules;
        }

        add(moduleNamespaceName(moduleSymbolSuffix(includeFilePath(specifier))));
        return modules;
    }

    void MLIRGenImpl::bindImport(StringRef name, ArrayRef<NamespaceInfo::TypePtr> modules, StringRef member)
    {
        auto &binding = currentNamespace->importBindings[name];
        binding.modules.assign(modules.begin(), modules.end());
        binding.member = member.str();
    }

    std::string MLIRGenImpl::defaultExportName(StringRef filePath)
    {
        std::string name("default_");
        for (auto c : moduleSymbolSuffix(filePath))
        {
            name.push_back(llvm::isAlnum(c) ? c : '_');
        }

        return name;
    }

    // `export default <expression>` (user ruling 11-20: supported): it is an
    // exported constant of a name the module's path gives, `export const default_<stem>_<hash> = <expression>`.
    // Made here, after parsing, every pass sees an exported constant: the module's own object defines it, an
    // importer compiling the module as declarations declares it, and its initializer runs as any module
    // constant's does. `export default function f` and `export default class C` keep their declarations; an
    // unnamed one is given the constant's name.
    // An implementation with fewer parameters than an overload signature of it (`f(a): T; f(a, b): T; f(a) {...}`),
    // which TypeScript allows - a call through that overload passes arguments the implementation ignores: "Expected 1
    // arguments, but got 2". Given the overload's further parameters, as optional and of type `any`, it takes them.
    static void widenOverloadImplementations(SourceFile sourceFile)
    {
        NodeFactory nf(NodeFactoryFlags::None);

        auto paramsOf = [](Node node) -> NodeArray<ParameterDeclaration> * {
            if (node == SyntaxKind::FunctionDeclaration)
            {
                return &node.as<FunctionDeclaration>()->parameters;
            }

            if (node == SyntaxKind::MethodDeclaration)
            {
                return &node.as<MethodDeclaration>()->parameters;
            }

            if (node == SyntaxKind::Constructor)
            {
                return &node.as<ConstructorDeclaration>()->parameters;
            }

            return nullptr;
        };

        auto nameOf = [](Node node) -> std::string {
            if (node == SyntaxKind::Constructor)
            {
                return "constructor";
            }

            auto name = node == SyntaxKind::FunctionDeclaration ? node.as<FunctionDeclaration>()->name
                                                                : node.as<MethodDeclaration>()->name.as<Node>();
            return name && name == SyntaxKind::Identifier ? MLIRHelper::getName(name.as<Identifier>()) : std::string();
        };

        auto hasBody = [](Node node) {
            return node == SyntaxKind::FunctionDeclaration ? !!node.as<FunctionDeclaration>()->body
                   : node == SyntaxKind::MethodDeclaration ? !!node.as<MethodDeclaration>()->body
                                                           : !!node.as<ConstructorDeclaration>()->body;
        };

        auto hasRest = [](NodeArray<ParameterDeclaration> &parameters) {
            return llvm::any_of(parameters, [](auto parameter) { return !!parameter->dotDotDotToken; });
        };

        auto widen = [&](auto &members) {
            SmallVector<Node> overloads;
            std::string groupName;
            for (Node member : members)
            {
                auto parameters = paramsOf(member);
                auto name = parameters ? nameOf(member) : std::string();
                if (!parameters || name.empty())
                {
                    overloads.clear();
                    continue;
                }

                if (name != groupName)
                {
                    overloads.clear();
                    groupName = name;
                }

                if (!hasBody(member))
                {
                    overloads.push_back(member);
                    continue;
                }

                // the implementation
                Node widest;
                for (auto overload : overloads)
                {
                    auto overloadParameters = paramsOf(overload);
                    if (hasRest(*overloadParameters))
                    {
                        widest = Node();
                        break;
                    }

                    if (!widest || overloadParameters->size() > paramsOf(widest)->size())
                    {
                        widest = overload;
                    }
                }

                overloads.clear();
                if (!widest || hasRest(*parameters) || paramsOf(widest)->size() <= parameters->size())
                {
                    continue;
                }

                auto &widestParameters = *paramsOf(widest);
                for (auto index = parameters->size(); index < widestParameters.size(); index++)
                {
                    auto source = widestParameters[index];
                    auto parameter = nf.createParameterDeclaration(
                        undefined, undefined,
                        nf.createIdentifier(S("__overload_arg") + stows(std::to_string(index))),
                        nf.createToken(SyntaxKind::QuestionToken), nf.createToken(SyntaxKind::AnyKeyword));
                    parameter->pos = source->pos;
                    parameter->_end = source->_end;
                    parameters->push_back(parameter);
                }
            }
        };

        // through statements and class members only: an expression holds no declaration list, and a walk of every
        // node overflowed the stack on a deep one (binderBinaryExpressionStress)
        std::function<void(Node)> walk;
        auto walkStatements = [&](NodeArray<Statement> &statements) {
            widen(statements);
            for (auto statement : statements)
            {
                walk(statement);
            }
        };

        auto walkBody = [&](Node body) {
            if (body && body == SyntaxKind::Block)
            {
                walkStatements(body.as<ts::Block>()->statements);
            }
        };

        walk = [&](Node node) {
            if (!node)
            {
                return;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Block:
                walkStatements(node.as<ts::Block>()->statements);
                break;
            case SyntaxKind::ModuleDeclaration:
                if (auto body = node.as<ModuleDeclaration>()->body)
                {
                    if (body == SyntaxKind::ModuleBlock)
                    {
                        walkStatements(body.as<ModuleBlock>()->statements);
                    }
                    else
                    {
                        walk(body);
                    }
                }
                break;
            case SyntaxKind::FunctionDeclaration:
                walkBody(node.as<FunctionDeclaration>()->body);
                break;
            case SyntaxKind::ClassDeclaration:
                widen(node.as<ClassDeclaration>()->members);
                for (auto member : node.as<ClassDeclaration>()->members)
                {
                    if (member == SyntaxKind::MethodDeclaration)
                    {
                        walkBody(member.as<MethodDeclaration>()->body);
                    }
                    else if (member == SyntaxKind::Constructor)
                    {
                        walkBody(member.as<ConstructorDeclaration>()->body);
                    }
                }
                break;
            case SyntaxKind::IfStatement:
                walk(node.as<IfStatement>()->thenStatement);
                walk(node.as<IfStatement>()->elseStatement);
                break;
            case SyntaxKind::ForStatement:
                walk(node.as<ForStatement>()->statement);
                break;
            case SyntaxKind::ForInStatement:
                walk(node.as<ForInStatement>()->statement);
                break;
            case SyntaxKind::ForOfStatement:
                walk(node.as<ForOfStatement>()->statement);
                break;
            case SyntaxKind::WhileStatement:
                walk(node.as<WhileStatement>()->statement);
                break;
            case SyntaxKind::DoStatement:
                walk(node.as<DoStatement>()->statement);
                break;
            case SyntaxKind::LabeledStatement:
                walk(node.as<LabeledStatement>()->statement);
                break;
            case SyntaxKind::TryStatement:
                walk(node.as<TryStatement>()->tryBlock);
                if (node.as<TryStatement>()->catchClause)
                {
                    walk(node.as<TryStatement>()->catchClause->block);
                }
                walk(node.as<TryStatement>()->finallyBlock);
                break;
            default:
                break;
            }
        };

        walkStatements(sourceFile->statements);
    }

    // `type Sink = { next(v: number): void }; k.next = v => ...`: a method's slot holds a function called with the object, and
    // no captures (#2209), so a member the file assigns to is what TypeScript's assignment makes of it, a function field:
    // `next: (v: number) => void`, in the file's type literals and object literals. Not where a method of that name says
    // `this`, which a function field has none of: assigning to it is an error (20888). (#2221)
    static void assignedMethodsAsFields(SourceFile sourceFile)
    {
        llvm::StringSet<> assigned;
        FilterVisitorAST<BinaryExpression> assignments(SyntaxKind::BinaryExpression, [&](auto binary) {
            if (binary->operatorToken == SyntaxKind::EqualsToken && binary->left == SyntaxKind::PropertyAccessExpression)
            {
                assigned.insert(MLIRHelper::getName(binary->left.template as<PropertyAccessExpression>()->name));
            }
        });
        for (auto statement : sourceFile->statements)
        {
            assignments.visit(statement);
        }

        if (assigned.empty())
        {
            return;
        }

        // a class's method stays one, and a member of its name with it: an object of the class is given as the type
        FilterVisitorAST<Node> classMethods(SyntaxKind::MethodDeclaration, [&](auto node) {
            auto method = node.template as<MethodDeclaration>();
            auto saysObject = method->parent == SyntaxKind::ClassDeclaration || method->parent == SyntaxKind::ClassExpression
                || !method->body || !!method->asteriskToken || !method->typeParameters.empty();
            if (!saysObject)
            {
                FilterVisitorSkipOwnThisAST<Node> thisReads(SyntaxKind::ThisKeyword, [&](auto) { saysObject = true; });
                thisReads.visit(method->body);
                FilterVisitorSkipOwnThisAST<Node> superReads(SyntaxKind::SuperKeyword, [&](auto) { saysObject = true; });
                superReads.visit(method->body);
                FilterVisitorSkipOwnThisAST<Identifier> argumentsReads(SyntaxKind::Identifier, [&](auto identifier) {
                    saysObject |= MLIRHelper::getName(identifier) == "arguments";
                });
                argumentsReads.visit(method->body);
            }

            if (saysObject)
            {
                assigned.erase(MLIRHelper::getName(method->name));
            }
        });
        for (auto statement : sourceFile->statements)
        {
            classMethods.visit(statement);
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [](auto made, Node source) {
            made->pos = source->pos;
            made->_end = source->_end;
            return made;
        };
        FilterVisitorAST<TypeLiteralNode> typeLiterals(SyntaxKind::TypeLiteral, [&](auto typeLiteral) {
            for (auto &member : typeLiteral->members)
            {
                if (member != SyntaxKind::MethodSignature)
                {
                    continue;
                }

                auto method = Node(member).template as<MethodSignature>();
                if (method->name != SyntaxKind::Identifier || !method->typeParameters.empty() || !method->type
                    || !assigned.contains(MLIRHelper::getName(method->name)))
                {
                    continue;
                }

                auto functionType = placed(nf.createFunctionTypeNode(undefined, method->parameters, method->type), method);
                auto property = placed(nf.createPropertySignature(undefined, method->name, method->questionToken,
                                                                  functionType.template as<TypeNode>()), method);
                functionType->parent = property;
                property->parent = method->parent;
                member = property.template as<TypeElement>();
            }
        });
        FilterVisitorAST<ObjectLiteralExpression> objectLiterals(SyntaxKind::ObjectLiteralExpression, [&](auto objectLiteral) {
            for (auto &member : objectLiteral->properties)
            {
                if (member != SyntaxKind::MethodDeclaration)
                {
                    continue;
                }

                auto method = Node(member).template as<MethodDeclaration>();
                if (method->name != SyntaxKind::Identifier || !assigned.contains(MLIRHelper::getName(method->name)))
                {
                    continue;
                }

                auto arrow = placed(nf.createArrowFunction(method->modifiers, undefined, method->parameters, method->type,
                                                           nf.createToken(SyntaxKind::EqualsGreaterThanToken), method->body), method);
                auto property = placed(nf.createPropertyAssignment(method->name, arrow), method);
                arrow->parent = property;
                property->parent = objectLiteral;
                member = property;
            }
        });
        for (auto statement : sourceFile->statements)
        {
            typeLiterals.visit(statement);
            objectLiterals.visit(statement);
        }
    }

    // A method with type parameters of its own is made for each call's types, so there is no slot of a vtable for it: one
    // declared abstract, or that a subclass has too, and one of a generic interface, asks the object which of the file's
    // classes it is of, and calls that class's (`map<U>(f: (v: T) => U): Opt<U>`, #3004, #3022):
    //     if (this instanceof Some) return (this as Some<T>).map<U>(f);
    // An interface's is a function of the file taking the object first, which the call is made of (mlirGen(CallExpression)).
    void MLIRGenImpl::dispatchGenericMethods(SourceFile sourceFile)
    {
        struct Declared
        {
            ClassDeclaration node;
            std::vector<std::string> typeParameters;
        };
        std::vector<Declared> classes;
        std::vector<InterfaceDeclaration> interfaces;
        using NodePtr = decltype(Node().operator->());
        llvm::StringMap<SmallVector<NodePtr>> named;
        FilterVisitorAST<ClassDeclaration> classesVisitor(SyntaxKind::ClassDeclaration, [&](auto node) {
            if (node->name)
            {
                Declared declared{node, {}};
                for (auto typeParameter : node->typeParameters)
                {
                    declared.typeParameters.push_back(MLIRHelper::getName(typeParameter->name));
                }

                named[MLIRHelper::getName(node->name)].push_back(Node(node).operator->());
                classes.push_back(declared);
            }
        });
        FilterVisitorAST<InterfaceDeclaration> interfacesVisitor(SyntaxKind::InterfaceDeclaration, [&](auto node) {
            named[MLIRHelper::getName(node->name)].push_back(Node(node).operator->());
            interfaces.push_back(node);
        });
        classesVisitor.visit(sourceFile);
        interfacesVisitor.visit(sourceFile);

        if (classes.empty())
        {
            return;
        }

        // the block each class, interface and block is in: two functions may each declare a class of one name (#3031)
        llvm::DenseMap<NodePtr, NodePtr> scopeOf;
        if (llvm::any_of(named, [](auto &entry) { return entry.getValue().size() > 1; }))
        {
            auto isScope = [](Node node) {
                return node == SyntaxKind::SourceFile || node == SyntaxKind::Block || node == SyntaxKind::ModuleBlock;
            };
            visitPreorder(sourceFile, [&](Node scope) {
                if (isScope(scope))
                {
                    // (the blocks inside it come later and take what is in them)
                    visitPreorder(scope, [&](Node inner) {
                        if (inner.operator->() != scope.operator->()
                            && (isScope(inner) || inner == SyntaxKind::ClassDeclaration || inner == SyntaxKind::InterfaceDeclaration))
                        {
                            scopeOf[inner.operator->()] = scope.operator->();
                        }

                        return true;
                    });
                }

                return true;
            });
        }

        // the class or interface the name is where `from` is declared; null for none, or one declared in several parts
        auto resolve = [&](StringRef name, Node from) -> NodePtr {
            auto found = named.find(name);
            if (found == named.end())
            {
                return {};
            }

            auto &declarations = found->getValue();
            if (declarations.size() == 1)
            {
                return declarations.front();
            }

            for (auto scope = scopeOf.lookup(from.operator->()); scope; scope = scopeOf.lookup(scope))
            {
                NodePtr inScope{};
                for (auto declaration : declarations)
                {
                    if (scopeOf.lookup(declaration) == scope)
                    {
                        if (inScope)
                        {
                            return {};
                        }

                        inScope = declaration;
                    }
                }

                if (inScope)
                {
                    return inScope;
                }
            }

            return {};
        };

        // `text`, a function, placed where the method is
        auto functionFrom = [&](const std::string &text, auto method) {
            Parser parser;
            auto module = parser.parseSourceFile(S("partial.ts"), stows(text), ScriptTarget::Latest);
            VisitorAST placed([&](Node node) {
                node->pos = method->pos;
                node->_end = method->_end;
            });
            placed.visit(module);
            if (readFacts)
            {
                readFacts->sources.push_back(module);
            }

            return module->statements[0].template as<FunctionDeclaration>();
        };

        auto methodOf = [](ClassDeclaration node, StringRef name) -> MethodDeclaration {
            for (auto member : node->members)
            {
                if (member == SyntaxKind::MethodDeclaration && !hasModifier(member, SyntaxKind::StaticKeyword)
                    && member.template as<MethodDeclaration>()->name == SyntaxKind::Identifier
                    && MLIRHelper::getName(member.template as<MethodDeclaration>()->name) == name)
                {
                    return member.template as<MethodDeclaration>();
                }
            }

            return undefined;
        };

        // the classes that have the method, the nearest first below a class or an interface, and how each is written there:
        // `Some<T>`; `exact` is not set of one whose base says more than its own parameters (`class Evens extends Seq<number>`)
        struct Target
        {
            std::string type, className;
            bool exact;
            MethodDeclaration method;
        };
        // (`root` is where the calls are written: a class is named from there)
        std::function<bool(Node, Node, StringRef, ArrayRef<std::string>, bool, StringRef, std::vector<Target> &, unsigned)> findTargets =
            [&](Node root, Node base, StringRef baseName, ArrayRef<std::string> baseArguments, bool exact, StringRef methodName,
                std::vector<Target> &targets, unsigned depth) {
                auto below = [&](Node node, auto &heritageClauses, ArrayRef<std::string> typeParameters, std::vector<std::string> &arguments, bool &isExact) {
                    for (auto heritageClause : heritageClauses)
                    {
                        for (auto type : heritageClause->types)
                        {
                            if (type->expression != SyntaxKind::Identifier || MLIRHelper::getName(type->expression.template as<Identifier>()) != baseName
                                || resolve(baseName, node) != base.operator->())
                            {
                                continue;
                            }

                            arguments.assign(typeParameters.size(), "");
                            isExact = exact;
                            for (auto [index, argument] : llvm::enumerate(type->typeArguments))
                            {
                                auto argumentName = argument == SyntaxKind::TypeReference
                                        && argument.template as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                                        && argument.template as<TypeReferenceNode>()->typeArguments.size() == 0
                                    ? MLIRHelper::getName(argument.template as<TypeReferenceNode>()->typeName.template as<Identifier>()) : std::string();
                                auto found = llvm::find(typeParameters, argumentName);
                                if (found == typeParameters.end() || index >= baseArguments.size())
                                {
                                    isExact = false;
                                    continue;
                                }

                                arguments[found - typeParameters.begin()] = baseArguments[index];
                            }

                            return true;
                        }
                    }

                    return false;
                };
                if (depth > 20)
                {
                    return false;
                }

                for (auto &declared : classes)
                {
                    std::vector<std::string> arguments;
                    auto isExact = true;
                    if (!below(declared.node, declared.node->heritageClauses, declared.typeParameters, arguments, isExact))
                    {
                        continue;
                    }

                    auto name = MLIRHelper::getName(declared.node->name);
                    auto method = methodOf(declared.node, methodName);
                    // (the type of the object is not known from the base's: `class Pair<A, B> extends Box<A>`)
                    if (resolve(name, root) != Node(declared.node).operator->() || (method && llvm::is_contained(arguments, std::string())))
                    {
                        return false;
                    }

                    if (!method)
                    {
                        if (!findTargets(root, declared.node, name, arguments, isExact, methodName, targets, depth + 1))
                        {
                            return false;
                        }

                        continue;
                    }

                    targets.push_back({arguments.empty() ? name : name + "<" + llvm::join(arguments, ", ") + ">", name, isExact, method});
                }

                for (auto declared : interfaces)
                {
                    std::vector<std::string> typeParameters, arguments;
                    for (auto typeParameter : declared->typeParameters)
                    {
                        typeParameters.push_back(MLIRHelper::getName(typeParameter->name));
                    }

                    auto isExact = true;
                    if (below(declared, declared->heritageClauses, typeParameters, arguments, isExact)
                        && !findTargets(root, declared, MLIRHelper::getName(declared->name), arguments, isExact, methodName, targets, depth + 1))
                    {
                        return false;
                    }
                }

                return true;
            };

        // the calls of the classes' methods, or nothing where a parameter has no name to give
        auto callsOf = [](const std::string &object, std::vector<Target> &targets, StringRef methodName, auto &typeParameters,
                          auto &parameters) -> std::optional<std::string> {
            std::string names;
            for (auto typeParameter : typeParameters)
            {
                names += (names.empty() ? "<" : ", ") + MLIRHelper::getName(typeParameter->name);
            }

            std::vector<std::string> given;
            for (auto parameter : parameters)
            {
                if (parameter->name != SyntaxKind::Identifier)
                {
                    return std::nullopt;
                }

                given.push_back((parameter->dotDotDotToken ? "..." : "") + MLIRHelper::getName(parameter->name.template as<Identifier>()));
            }

            std::string text;
            llvm::StringSet<> done;
            for (auto &target : targets)
            {
                if (!done.insert(target.className).second)
                {
                    continue;
                }

                auto arguments = given;
                // (an override may leave parameters out, `map<U>(): O<U>` of a `map<U>(f: (v: T) => U)`, #3038)
                auto &taken = target.method->parameters;
                if (taken.size() < arguments.size() && (taken.empty() || !taken.back()->dotDotDotToken))
                {
                    arguments.resize(taken.size());
                }

                if (!target.exact)
                {
                    for (auto &argument : arguments)
                    {
                        if (!StringRef(argument).starts_with("..."))
                        {
                            argument = "<any>" + argument;
                        }
                    }
                }

                text += "if (" + object + " instanceof " + target.className + ") return (" + (target.exact ? "" : "<any>") + object + " as "
                    + target.type + ")." + methodName.str() + names + ">(" + llvm::join(arguments, ", ") + ");\n";
            }

            return text;
        };

        // (the library's classes are not there without it)
        auto throwMissing = [&](const std::string &methodName) {
            auto message = "\"" + methodName + " is not a function\"";
            return compileOptions.noDefaultLib ? "throw " + message + ";" : "throw new TypeError(" + message + ");";
        };
        NodeFactory nf(NodeFactoryFlags::None);
        for (auto &declared : classes)
        {
            auto className = MLIRHelper::getName(declared.node->name);
            if (resolve(className, declared.node) != Node(declared.node).operator->())
            {
                continue;
            }

            std::vector<ClassElement> ownBodies;
            for (auto member : declared.node->members)
            {
                if (member != SyntaxKind::MethodDeclaration || hasModifier(member, SyntaxKind::StaticKeyword))
                {
                    continue;
                }

                auto method = member.as<MethodDeclaration>();
                auto isAbstract = hasModifier(method, SyntaxKind::AbstractKeyword);
                if (method->typeParameters.size() == 0 || method->name != SyntaxKind::Identifier || method->asteriskToken
                    || (!isAbstract && !method->body))
                {
                    continue;
                }

                auto methodName = MLIRHelper::getName(method->name);
                std::vector<Target> targets;
                if (!findTargets(declared.node, declared.node, className, declared.typeParameters, true, methodName, targets, 0) || (!isAbstract && targets.empty()))
                {
                    continue;
                }

                auto calls = callsOf("this", targets, methodName, method->typeParameters, method->parameters);
                if (!calls)
                {
                    continue;
                }

                auto body = functionFrom("function f() {\n" + *calls
                                             + (isAbstract ? throwMissing(methodName) : std::string()) + "}", method)
                                ->body.template as<ts::Block>();
                if (!isAbstract)
                {
                    // (`super.map(f)` of a subclass is the method as written, not the one that asks)
                    auto ownName = stows(methodName + "__own");
                    auto isCalledBySuper = false;
                    FilterVisitorAST<PropertyAccessExpression> superVisitor(SyntaxKind::PropertyAccessExpression, [&](auto access) {
                        if (access->expression == SyntaxKind::SuperKeyword && MLIRHelper::getName(access->name) == methodName)
                        {
                            isCalledBySuper = true;
                            access->name = nf.createIdentifier(ownName);
                        }
                    });
                    for (auto &target : targets)
                    {
                        superVisitor.visit(target.method);
                    }

                    if (isCalledBySuper)
                    {
                        auto own = nf.createMethodDeclaration(method->modifiers, undefined, nf.createIdentifier(ownName), method->questionToken,
                                                              method->typeParameters, method->parameters, method->type, method->body.as<ts::Block>());
                        own->pos = method->pos;
                        own->_end = method->_end;
                        own->parent = declared.node;
                        ownBodies.push_back(own);
                    }

                    for (auto statement : method->body.as<ts::Block>()->statements)
                    {
                        body->statements.push_back(statement);
                    }
                }

                method->body = body;
                NodeArray<ModifierLike> modifiers;
                for (auto modifier : method->modifiers)
                {
                    if (modifier != SyntaxKind::AbstractKeyword)
                    {
                        modifiers.push_back(modifier);
                    }
                }

                method->modifiers = modifiers;
                for (auto &target : targets)
                {
                    dispatchedMethods.insert(Node(target.method).operator->());
                    if (readFacts)
                    {
                        readFacts->dispatchedMethods.push_back(Node(target.method).operator->());
                    }
                }
            }

            for (auto &own : ownBodies)
            {
                declared.node->members.push_back(own);
            }
        }

        llvm::StringMap<TypeAliasDeclaration> aliases;
        FilterVisitorAST<TypeAliasDeclaration> aliasesVisitor(SyntaxKind::TypeAliasDeclaration,
                                                              [&](auto node) { aliases[MLIRHelper::getName(node->name)] = node; });
        aliasesVisitor.visit(sourceFile);
        for (auto declared : interfaces)
        {
            auto interfaceName = MLIRHelper::getName(declared->name);
            if (resolve(interfaceName, declared) != Node(declared).operator->())
            {
                continue;
            }

            // (one declared in a function is not known to a function of the file: its own is declared after it, where the
            // classes are known, #3029)
            auto isIn = [](auto &statements, Node node) {
                return llvm::any_of(statements, [&](auto statement) { return Node(statement) == node; });
            };
            auto isOfFile = isIn(sourceFile->statements, declared);
            ts::Block block;
            if (!isOfFile)
            {
                FilterVisitorAST<ts::Block> blocksVisitor(SyntaxKind::Block, [&](auto node) {
                    if (isIn(node->statements, declared))
                    {
                        block = node;
                    }
                });
                blocksVisitor.visit(sourceFile);
                if (!block)
                {
                    continue;
                }
            }

            std::vector<std::string> typeParameters;
            for (auto typeParameter : declared->typeParameters)
            {
                typeParameters.push_back(MLIRHelper::getName(typeParameter->name));
            }

            for (auto member : declared->members)
            {
                if (member != SyntaxKind::MethodSignature || member.as<MethodSignature>()->typeParameters.size() == 0
                    || member.as<MethodSignature>()->name != SyntaxKind::Identifier)
                {
                    continue;
                }

                // (one whose type parameters are whole types only, `get<T>(key: string, initial: T): T`, has a slot, its types
                // erased to `any`, which an object literal fills too)
                auto method = member.as<MethodSignature>();
                // (through an alias too: `type Same<L> = L`, and a member of a type, `Targets<A>[F]`, whose T no call says)
                auto isPartOfType = false;
                auto mentions = [](Node type, const llvm::StringSet<> &names) {
                    auto found = false;
                    FilterVisitorAST<Identifier> visitor(SyntaxKind::Identifier,
                                                         [&](auto identifier) { found = found || names.contains(MLIRHelper::getName(identifier)); });
                    visitor.visit(type);
                    return found;
                };
                std::function<bool(TypeNode, const llvm::StringSet<> &, unsigned)> isPart = [&](TypeNode type, const llvm::StringSet<> &names, unsigned depth) {
                    if (!type || type == SyntaxKind::IndexedAccessType
                        || (type == SyntaxKind::TypeReference && type.template as<TypeReferenceNode>()->typeArguments.size() == 0))
                    {
                        return false;
                    }

                    if (type == SyntaxKind::TypeReference && type.template as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier && depth < 10)
                    {
                        auto reference = type.template as<TypeReferenceNode>();
                        auto alias = aliases.find(MLIRHelper::getName(reference->typeName.template as<Identifier>()));
                        if (alias != aliases.end())
                        {
                            llvm::StringSet<> inAlias;
                            for (auto [parameter, argument] : llvm::zip(alias->getValue()->typeParameters, reference->typeArguments))
                            {
                                if (isPart(argument, names, depth + 1))
                                {
                                    return true;
                                }

                                if (mentions(argument, names))
                                {
                                    inAlias.insert(MLIRHelper::getName(parameter->name));
                                }
                            }

                            return !inAlias.empty() && isPart(alias->getValue()->type, inAlias, depth + 1);
                        }
                    }

                    return mentions(type, names);
                };
                llvm::StringSet<> ofMethod;
                for (auto typeParameter : method->typeParameters)
                {
                    ofMethod.insert(MLIRHelper::getName(typeParameter->name));
                }

                auto checkPlace = [&](TypeNode type) { isPartOfType = isPartOfType || isPart(type, ofMethod, 0); };
                checkPlace(method->type);
                for (auto parameter : method->parameters)
                {
                    checkPlace(parameter->type);
                }

                if (!isPartOfType)
                {
                    continue;
                }

                auto methodName = MLIRHelper::getName(method->name);
                std::vector<Target> targets;
                if (!findTargets(declared, declared, interfaceName, typeParameters, true, methodName, targets, 0) || targets.empty())
                {
                    continue;
                }

                auto isKnown = [&](auto &target) {
                    return isOfFile || llvm::any_of(classes, [&](auto &found) {
                        return MLIRHelper::getName(found.node->name) == target.className
                            && (isIn(block->statements, found.node) || isIn(sourceFile->statements, found.node));
                    });
                };
                if (!llvm::all_of(targets, isKnown))
                {
                    continue;
                }

                auto calls = callsOf("self__", targets, methodName, method->typeParameters, method->parameters);
                if (!calls)
                {
                    continue;
                }

                auto functionName = interfaceName + "__" + methodName;
                auto function = functionFrom("function " + functionName + "(self__: " + interfaceName
                                                 + (typeParameters.empty() ? "" : "<" + llvm::join(typeParameters, ", ") + ">") + ") {\n"
                                                 + *calls + throwMissing(methodName) + "}", method);
                for (auto parameter : method->parameters)
                {
                    function->parameters.push_back(parameter);
                }

                for (auto typeParameter : declared->typeParameters)
                {
                    function->typeParameters.push_back(typeParameter);
                }

                for (auto typeParameter : method->typeParameters)
                {
                    function->typeParameters.push_back(typeParameter);
                }

                function->type = method->type;
                if (isOfFile)
                {
                    function->parent = sourceFile;
                    sourceFile->statements.push_back(function);
                }
                else
                {
                    function->parent = block;
                    NodeArray<Statement> statements;
                    for (auto statement : block->statements)
                    {
                        statements.push_back(statement);
                        if (Node(statement) == Node(declared))
                        {
                            statements.push_back(function);
                        }
                    }

                    block->statements = statements;
                }

                genericInterfaceMethods[interfaceName + "." + methodName] = functionName;
                dispatchedMethods.insert(Node(method).operator->());
                if (readFacts)
                {
                    readFacts->dispatchedMethods.push_back(Node(method).operator->());
                    readFacts->genericInterfaceMethods.push_back({interfaceName + "." + methodName, functionName});
                }
            }
        }
    }

    // Properties a function is given after it (`function foo() {} foo.bar = 12; foo["baz"] = "ok";`, a const holding an
    // arrow or a function expression too): TypeScript's expando declarations, a namespace merged with the function.
    // The first assignment of each property, at the file's top level, is that namespace's exported `let` with the
    // value assigned (`namespace foo { export let bar = 12; }`); a later one assigns it, and `foo.bar` reads it
    // (mlirGenPropertyAccessExpressionLogic). They were "access expression is not applicable to () => void" (TSLANG 191).
    static void lowerExpandoAssignments(SourceFile sourceFile)
    {
        MLIRGenImpl::lowerSelfReadingObjectAssign(sourceFile->statements);
        assignedMethodsAsFields(sourceFile);

        // the functions of the file's top level, and whether each is exported
        llvm::StringMap<bool> functions;
        // the string constants of the top level (`const strMem = "strMemName"`), for `foo[strMem] = ...`
        llvm::StringMap<std::string> stringConstants;
        for (auto &statement : sourceFile->statements)
        {
            if (statement == SyntaxKind::FunctionDeclaration)
            {
                auto functionDeclaration = statement.as<FunctionDeclaration>();
                if (functionDeclaration->name && functionDeclaration->body)
                {
                    functions[MLIRHelper::getName(functionDeclaration->name)] = hasModifier(statement, SyntaxKind::ExportKeyword);
                }
            }
            else if (statement == SyntaxKind::VariableStatement)
            {
                auto declarationList = statement.as<VariableStatement>()->declarationList;
                if ((declarationList->flags & NodeFlags::Const) != NodeFlags::Const)
                {
                    continue;
                }

                for (auto variable : declarationList->declarations)
                {
                    if (variable->name != SyntaxKind::Identifier || !variable->initializer)
                    {
                        continue;
                    }

                    auto name = MLIRHelper::getName(variable->name.as<Identifier>());
                    // (one with a type written is a value of it, which has the properties: `const f: Fn = ...`, #2295)
                    if (!variable->type
                        && (variable->initializer == SyntaxKind::ArrowFunction || variable->initializer == SyntaxKind::FunctionExpression))
                    {
                        functions[name] = hasModifier(statement, SyntaxKind::ExportKeyword);
                    }
                    else if (variable->initializer == SyntaxKind::StringLiteral)
                    {
                        stringConstants[name] = convertWideToUTF8(variable->initializer.as<ts::StringLiteral>()->text);
                    }
                }
            }
        }

        if (functions.empty())
        {
            return;
        }

        auto isIdentifierName = [](StringRef name) {
            if (name.empty() || !(llvm::isAlpha(name[0]) || name[0] == '_' || name[0] == '$'))
            {
                return false;
            }

            return llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_' || c == '$'; });
        };

        NodeFactory nf(NodeFactoryFlags::None);
        llvm::StringSet<> declared;
        for (auto &statement : sourceFile->statements)
        {
            if (statement != SyntaxKind::ExpressionStatement)
            {
                continue;
            }

            auto expression = statement.as<ExpressionStatement>()->expression;
            if (expression != SyntaxKind::BinaryExpression
                || expression.as<BinaryExpression>()->operatorToken != SyntaxKind::EqualsToken)
            {
                continue;
            }

            auto assignment = expression.as<BinaryExpression>();
            Expression target;
            std::string property;
            if (assignment->left == SyntaxKind::PropertyAccessExpression)
            {
                auto access = assignment->left.as<PropertyAccessExpression>();
                target = access->expression;
                if (access->name == SyntaxKind::Identifier)
                {
                    property = MLIRHelper::getName(access->name.as<Identifier>());
                }
            }
            else if (assignment->left == SyntaxKind::ElementAccessExpression)
            {
                auto access = assignment->left.as<ElementAccessExpression>();
                target = access->expression;
                auto key = access->argumentExpression;
                if (key == SyntaxKind::StringLiteral)
                {
                    property = convertWideToUTF8(key.as<ts::StringLiteral>()->text);
                }
                else if (key == SyntaxKind::NoSubstitutionTemplateLiteral)
                {
                    property = convertWideToUTF8(key.as<NoSubstitutionTemplateLiteral>()->text);
                }
                else if (key == SyntaxKind::Identifier)
                {
                    auto constant = stringConstants.find(MLIRHelper::getName(key.as<Identifier>()));
                    if (constant != stringConstants.end())
                    {
                        property = constant->second;
                    }
                }
            }

            if (!target || target != SyntaxKind::Identifier || !isIdentifierName(property))
            {
                continue;
            }

            auto functionName = MLIRHelper::getName(target.as<Identifier>());
            auto function = functions.find(functionName);
            if (function == functions.end())
            {
                continue;
            }

            auto propertyName = nf.createIdentifier(convertUTF8toWide(property));
            if (!declared.insert(functionName + "." + property).second)
            {
                // a later assignment: the namespace's `let`, read as the function's property
                if (assignment->left == SyntaxKind::ElementAccessExpression)
                {
                    auto access = nf.createPropertyAccessExpression(target, propertyName);
                    access->pos = assignment->left->pos;
                    access->_end = assignment->left->_end;
                    assignment->left = access;
                }

                continue;
            }

            NodeArray<VariableDeclaration> declarations;
            auto declaration = nf.createVariableDeclaration(propertyName, undefined, undefined, assignment->right);
            declaration->pos = statement->pos;
            declaration->_end = statement->_end;
            declarations.push_back(declaration);

            ModifiersArray letModifiers;
            letModifiers.push_back(nf.createToken(SyntaxKind::ExportKeyword));
            auto declarationList = nf.createVariableDeclarationList(declarations, NodeFlags::Let);
            declarationList->pos = statement->pos;
            declarationList->_end = statement->_end;
            auto variableStatement = nf.createVariableStatement(letModifiers, declarationList);
            variableStatement->pos = statement->pos;
            variableStatement->_end = statement->_end;

            NodeArray<Statement> blockStatements;
            blockStatements.push_back(variableStatement);
            auto block = nf.createModuleBlock(blockStatements);
            block->pos = statement->pos;
            block->_end = statement->_end;

            NodeArray<ModifierLike> namespaceModifiers;
            if (function->second)
            {
                namespaceModifiers.push_back(nf.createToken(SyntaxKind::ExportKeyword));
            }

            auto namespaceName = nf.createIdentifier(convertUTF8toWide(functionName));
            auto namespaceDeclaration = nf.createModuleDeclaration(namespaceModifiers, namespaceName, block, NodeFlags::Namespace);
            namespaceDeclaration->pos = statement->pos;
            namespaceDeclaration->_end = statement->_end;
            namespaceDeclaration->parent = sourceFile;
            statement = namespaceDeclaration;
        }
    }

    // What the lowerings below look for in a file, each kind in the order of the file: one walk of it for them all (#2406)
    struct FileDeclarations
    {
        std::vector<ClassLikeDeclaration> classes, classExpressions;
        std::vector<FunctionDeclaration> functions;
        std::vector<MethodDeclaration> methods;
        std::vector<VariableDeclaration> variables;

        explicit FileDeclarations(SourceFile sourceFile)
        {
            VisitorAST all([&](Node node) {
                switch ((SyntaxKind)node)
                {
                case SyntaxKind::ClassDeclaration:
                    classes.push_back(node.as<ClassLikeDeclaration>());
                    break;
                case SyntaxKind::ClassExpression:
                    classExpressions.push_back(node.as<ClassLikeDeclaration>());
                    break;
                case SyntaxKind::FunctionDeclaration:
                    functions.push_back(node.as<FunctionDeclaration>());
                    break;
                case SyntaxKind::MethodDeclaration:
                    methods.push_back(node.as<MethodDeclaration>());
                    break;
                case SyntaxKind::VariableDeclaration:
                    variables.push_back(node.as<VariableDeclaration>());
                    break;
                default:
                    break;
                }
            });
            all.visit(sourceFile);
        }
    };

    // `{ a: class Foo { x = 1 } }` and `class Foo { y = 2 }` elsewhere: a class expression's name is seen in its own body
    // only, and two of one name - or one and a class declared - were one class ("redefinition of symbol", #2259). Each after
    // the first is given a name of its own, `Foo$ce<its place>`, in its body too; what is printed is `Foo`
    static void renameClassExpressionsOfOneName(const FileDeclarations &file)
    {
        llvm::StringSet<> names;
        for (auto classDeclaration : file.classes)
        {
            if (classDeclaration->name)
            {
                names.insert(MLIRHelper::getName(classDeclaration->name));
            }
        }

        for (auto classExpression : file.classExpressions)
        {
            if (!classExpression->name)
            {
                continue;
            }

            auto name = MLIRHelper::getName(classExpression->name);
            if (names.insert(name).second)
            {
                continue;
            }

            auto ownName = classExpression->name.as<Identifier>()->escapedText + S(CLASS_EXPRESSION_COPY_MARK)
                           + convertUTF8toWide(std::to_string((int)classExpression->pos));
            // (a member of that name - `o.Foo`, `{ Foo: 1 }`, a field - is not the class)
            llvm::DenseSet<const void *> memberNames;
            auto isMember = [&](Node node) {
                if (node)
                {
                    memberNames.insert(static_cast<const void *>(node.operator->()));
                }
            };
            VisitorAST members([&](Node node) {
                switch ((SyntaxKind)node)
                {
                case SyntaxKind::PropertyAccessExpression:
                    isMember(node.as<PropertyAccessExpression>()->name);
                    break;
                case SyntaxKind::PropertyAssignment:
                    isMember(node.as<PropertyAssignment>()->name);
                    break;
                case SyntaxKind::PropertyDeclaration:
                    isMember(node.as<PropertyDeclaration>()->name);
                    break;
                case SyntaxKind::PropertySignature:
                    isMember(node.as<PropertySignature>()->name);
                    break;
                case SyntaxKind::MethodDeclaration:
                case SyntaxKind::GetAccessor:
                case SyntaxKind::SetAccessor:
                    isMember(node.as<FunctionLikeDeclarationBase>()->name);
                    break;
                case SyntaxKind::QualifiedName:
                    isMember(node.as<QualifiedName>()->right);
                    break;
                default:
                    break;
                }
            });
            members.visit(classExpression);
            VisitorAST rename([&](Node node) {
                if (node == SyntaxKind::Identifier && MLIRHelper::getName(node) == name
                    && !memberNames.contains(static_cast<const void *>(node.operator->())))
                {
                    node.as<Identifier>()->escapedText = ownName;
                }
            });
            rename.visit(classExpression);
        }
    }

    // `class Maybe<T> { static some<T>(v: T): Maybe<T> { ... } }`: the method's T hides the class's. An instantiation knows
    // type parameters by name, and took one for the other ("can't find generic function", #1754): the method's is renamed
    static void renameTypeParametersHidingClass(const FileDeclarations &file)
    {
        auto renameIn = [](ClassLikeDeclaration classDeclaration) {
            llvm::StringSet<> classNames;
            for (auto typeParameter : classDeclaration->typeParameters)
            {
                classNames.insert(MLIRHelper::getName(typeParameter->name));
            }

            if (classNames.empty())
            {
                return;
            }

            for (auto member : classDeclaration->members)
            {
                if (member != SyntaxKind::MethodDeclaration)
                {
                    continue;
                }

                llvm::StringSet<> hiding;
                for (auto typeParameter : member.as<MethodDeclaration>()->typeParameters)
                {
                    auto name = MLIRHelper::getName(typeParameter->name);
                    if (classNames.contains(name))
                    {
                        hiding.insert(name);
                    }
                }

                if (hiding.empty())
                {
                    continue;
                }

                auto rename = [&](Node nameNode) {
                    if (nameNode == SyntaxKind::Identifier && hiding.contains(MLIRHelper::getName(nameNode)))
                    {
                        auto identifier = nameNode.as<Identifier>();
                        identifier->escapedText = identifier->escapedText + S(".own");
                    }
                };
                VisitorAST types([&](Node node) {
                    if (node == SyntaxKind::TypeParameter)
                    {
                        rename(node.as<TypeParameterDeclaration>()->name);
                    }
                    else if (node == SyntaxKind::TypeReference)
                    {
                        rename(node.as<TypeReferenceNode>()->typeName);
                    }
                });
                types.visit(member);
            }
        };
        llvm::for_each(file.classes, renameIn);
        llvm::for_each(file.classExpressions, renameIn);
    }

    // A function that returns nothing and calls itself in a function of its body (`function walk(t) { t.kids.forEach(k =>
    // walk(k)); }`): the arrow's type is that of the call, which is found only with the body's. It is `void`, as its own
    // statements say (#1576).
    static void declareVoidOfRecursiveFunctions(const FileDeclarations &file)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto declareVoid = [&](auto declaration, SyntaxKind nameHolder) {
            if (!declaration->name || !declaration->body || declaration->asteriskToken ||
                hasModifier(declaration, SyntaxKind::AsyncKeyword))
            {
                return;
            }

            ts::Node nameNode = declaration->name;
            if (nameNode != SyntaxKind::Identifier)
            {
                return;
            }

            auto returnsValue = false;
            FilterVisitorSkipFuncsAST<ReturnStatement> returns(SyntaxKind::ReturnStatement, [&](auto returnStatement) {
                returnsValue |= !!returnStatement->expression;
            });
            returns.visit(declaration->body);
            if (returnsValue && !declaration->type)
            {
                return;
            }

            auto name = MLIRHelper::getName(nameNode);
            auto namesItself = false;
            auto lookForName = [&](Node inner) {
                VisitorAST names([&](Node node) {
                    namesItself |= node == nameHolder && MLIRHelper::getName(node == SyntaxKind::Identifier
                        ? node : node.as<PropertyAccessExpression>()->name.template as<Node>()) == name;
                });
                names.visit(inner);
            };
            VisitorAST innerFunctions([&](Node node) {
                if (node == SyntaxKind::ArrowFunction || node == SyntaxKind::FunctionExpression)
                {
                    lookForName(node);
                }
            });
            innerFunctions.visit(declaration->body);
            if (namesItself)
            {
                declaration->internalFlags |= InternalFlags::NamesItselfInFunction;
            }

            if (namesItself && !declaration->type)
            {
                declaration->type = nf.createToken(SyntaxKind::VoidKeyword);
                declaration->type->pos = nameNode->pos;
                declaration->type->_end = nameNode->_end;
            }
        };

        for (auto declaration : file.functions)
        {
            declareVoid(declaration, SyntaxKind::Identifier);
        }

        for (auto declaration : file.methods)
        {
            declareVoid(declaration, SyntaxKind::PropertyAccessExpression);
        }

        // ...and an arrow a `const` holds that gives itself to a call, `const visit = (n) => { ...; kids.forEach(visit); }`: its name
        // has no type yet there, "can't resolve name: visit" (#2128)
        for (auto variable : file.variables)
        {
            ts::Node nameNode = variable->name;
            if (variable->type || !variable->initializer || !nameNode || nameNode != SyntaxKind::Identifier
                || variable->initializer != SyntaxKind::ArrowFunction)
            {
                continue;
            }

            auto arrow = variable->initializer.as<ArrowFunction>();
            if (arrow->type || arrow->body != SyntaxKind::Block || hasModifier(arrow, SyntaxKind::AsyncKeyword))
            {
                continue;
            }

            auto returnsValue = false;
            FilterVisitorSkipFuncsAST<ReturnStatement> returns(SyntaxKind::ReturnStatement, [&](auto returnStatement) {
                returnsValue |= !!returnStatement->expression;
            });
            returns.visit(arrow->body);
            auto name = MLIRHelper::getName(nameNode);
            auto namesItself = false;
            VisitorAST names([&](Node node) { namesItself |= node == SyntaxKind::Identifier && MLIRHelper::getName(node) == name; });
            names.visit(arrow->body);
            if (namesItself && !returnsValue)
            {
                arrow->type = nf.createToken(SyntaxKind::VoidKeyword);
                arrow->type->pos = nameNode->pos;
                arrow->type->_end = nameNode->_end;
            }
        }
    }

    // `const a: S = { next: () => b }; const b: S = { next: () => a };` of a file's top level: each is read in a function of the
    // other's literal, and neither can be made first, "can't resolve name: b" (#2313). The later one is declared ahead of the
    // first, `let b: S;`, and given its value where it was declared.
    static void declareConstsReadingEachOther(SourceFile sourceFile)
    {
        struct TypedConst
        {
            size_t index;
            VariableDeclaration declaration;
            std::string name;
            // the names read in the functions of its value
            llvm::StringSet<> names;
        };

        std::vector<TypedConst> constants;
        for (auto [index, statement] : llvm::enumerate(sourceFile->statements))
        {
            if (statement != SyntaxKind::VariableStatement || !statement.as<VariableStatement>()->modifiers.empty()
                || statement.as<VariableStatement>()->declarationList->declarations.size() != 1)
            {
                continue;
            }

            auto declaration = statement.as<VariableStatement>()->declarationList->declarations.front();
            if (declaration->name != SyntaxKind::Identifier || !declaration->type || !declaration->initializer
                || declaration->initializer != SyntaxKind::ObjectLiteralExpression)
            {
                continue;
            }

            TypedConst constant{index, declaration, MLIRHelper::getName(declaration->name.as<Identifier>()), {}};
            llvm::DenseSet<const void *> propertyNames;
            SmallVector<Node> identifiers;
            VisitorAST functions([&](Node function) {
                if (function != SyntaxKind::ArrowFunction && function != SyntaxKind::FunctionExpression
                    && function != SyntaxKind::MethodDeclaration)
                {
                    return;
                }

                VisitorAST reads([&](Node node) {
                    if (node == SyntaxKind::PropertyAccessExpression)
                    {
                        propertyNames.insert(node.as<PropertyAccessExpression>()->name.operator->());
                    }
                    else if (node == SyntaxKind::PropertyAssignment)
                    {
                        propertyNames.insert(node.as<PropertyAssignment>()->name.operator->());
                    }
                    else if (node == SyntaxKind::Identifier)
                    {
                        identifiers.push_back(node);
                    }
                });
                reads.visit(function);
            });
            functions.visit(declaration->initializer);
            for (auto identifier : identifiers)
            {
                if (!propertyNames.contains(identifier.operator->()))
                {
                    constant.names.insert(MLIRHelper::getName(identifier.as<Identifier>()));
                }
            }

            constants.push_back(std::move(constant));
        }

        // the statement each later one is declared before
        std::map<size_t, SmallVector<size_t>> declaredBefore;
        llvm::DenseSet<size_t> assigned;
        for (size_t later = 1; later < constants.size(); later++)
        {
            for (size_t first = 0; first < later; first++)
            {
                if (constants[first].names.contains(constants[later].name) && constants[later].names.contains(constants[first].name))
                {
                    declaredBefore[constants[first].index].push_back(later);
                    assigned.insert(later);
                    break;
                }
            }
        }

        if (assigned.empty())
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placedAs = [](auto node, Node at) {
            node->pos = at->pos;
            node->_end = at->_end;
            return node;
        };
        NodeArray<Statement> statements;
        statements.pos = sourceFile->statements.pos;
        statements._end = sourceFile->statements._end;
        for (auto [index, statement] : llvm::enumerate(sourceFile->statements))
        {
            if (auto found = declaredBefore.find(index); found != declaredBefore.end())
            {
                for (auto later : found->second)
                {
                    auto declaration = constants[later].declaration;
                    NodeArray<VariableDeclaration> declarations;
                    declarations.push_back(placedAs(nf.createVariableDeclaration(declaration->name, undefined, declaration->type), declaration));
                    auto list = placedAs(nf.createVariableDeclarationList(declarations, NodeFlags::Let), declaration);
                    auto declared = placedAs(nf.createVariableStatement(undefined, list), declaration);
                    declared->parent = sourceFile;
                    statements.push_back(declared);
                }
            }

            auto later = std::find_if(constants.begin(), constants.end(), [&](auto &constant) { return constant.index == index; });
            if (later != constants.end() && assigned.contains(later - constants.begin()))
            {
                auto declaration = later->declaration;
                auto name = placedAs(nf.createIdentifier(convertUTF8toWide(later->name)), declaration->name);
                auto assignment = placedAs(nf.createBinaryExpression(name, nf.createToken(SyntaxKind::EqualsToken), declaration->initializer),
                                           declaration);
                auto given = placedAs(nf.createExpressionStatement(assignment), statement);
                given->parent = sourceFile;
                statements.push_back(given);
                continue;
            }

            statements.push_back(statement);
        }

        sourceFile->statements = statements;
    }

    // An overload signature with type parameters of its own (`function pipe<A, B, C>(a: A, f: (a: A) => B, g: (b: B) => C): C;`)
    // as a function: `function .overload.pipe.1<A, B, C>(...): C { throw 0; }`. Never called: what a call of it would give is
    // asked, which infers the type parameters as any generic's call does (overloadReturnTypeOfCall, #3039)
    static void declareGenericOverloads(SourceFile sourceFile)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Statement> statements;
        SmallVector<FunctionDeclaration> signatures;
        auto changed = false;
        for (auto statement : sourceFile->statements)
        {
            statements.push_back(statement);
            auto function = statement == SyntaxKind::FunctionDeclaration ? statement.as<FunctionDeclaration>() : FunctionDeclaration();
            if (!function || !function->name)
            {
                signatures.clear();
                continue;
            }

            auto name = MLIRHelper::getName(function->name);
            if (!signatures.empty() && MLIRHelper::getName(signatures.back()->name) != name)
            {
                signatures.clear();
            }

            if (!function->body)
            {
                signatures.push_back(function);
                continue;
            }

            for (auto [index, signature] : llvm::enumerate(signatures))
            {
                if (signature->typeParameters.size() == 0 || !signature->type)
                {
                    continue;
                }

                auto placed = [&](auto node) {
                    node->pos = signature->pos;
                    node->_end = signature->_end;
                    return node;
                };
                NodeArray<Statement> body;
                body.push_back(placed(nf.createThrowStatement(placed(nf.createNumericLiteral(S("0"), TokenFlags::None)))));
                auto asked = placed(nf.createFunctionDeclaration(undefined, undefined,
                    placed(nf.createIdentifier(stows(genericOverloadName(name, index)))), signature->typeParameters,
                    signature->parameters, signature->type, placed(nf.createBlock(body, false))));
                asked->parent = sourceFile;
                statements.push_back(asked);
                changed = true;
            }

            signatures.clear();
        }

        if (changed)
        {
            sourceFile->statements = statements;
        }
    }

    void MLIRGenImpl::lowerDefaultExports(SourceFile sourceFile, StringRef filePath)
    {
        if (!sourceFile)
        {
            return;
        }

        widenOverloadImplementations(sourceFile);
        declareGenericOverloads(sourceFile);
        FileDeclarations declarationsOfFile(sourceFile);
        declareVoidOfRecursiveFunctions(declarationsOfFile);
        renameTypeParametersHidingClass(declarationsOfFile);
        renameClassExpressionsOfOneName(declarationsOfFile);
        lowerExpandoAssignments(sourceFile);
        dispatchGenericMethods(sourceFile);
        declareConstsReadingEachOther(sourceFile);
        for (auto statement : sourceFile->statements)
        {
            if (statement == SyntaxKind::ModuleDeclaration)
            {
                recordAmbientModule(statement.as<ModuleDeclaration>());
            }
        }

        auto canonicalPath = canonicalFilePath(filePath);
        auto name = defaultExportName(filePath);
        NodeFactory nf(NodeFactoryFlags::None);

        // a JSON module (`import b = require("./b.json")`, `import b from "./b.json"`): its value is what it exports,
        // `export = <the JSON>`, lowered below as any `export =` of an expression (TSLANG 191)
        if (sys::path::extension(filePath) == ".json" && sourceFile->statements.size() == 1 &&
            sourceFile->statements[0] == SyntaxKind::ExpressionStatement)
        {
            auto &statement = sourceFile->statements[0];
            auto exportAssignment = nf.createExportAssignment(undefined, true, statement.as<ExpressionStatement>()->expression);
            exportAssignment->pos = statement->pos;
            exportAssignment->_end = statement->_end;
            exportAssignment->parent = sourceFile;
            statement = exportAssignment;
        }
        // A module has one default export, and the first is what `import x from` binds. Another (an error in
        // TypeScript, but compiled as before) gets a name of its own, `<name>_<n>`: two unnamed functions given
        // the one name were a redefinition. Counted per load, as a file may be loaded again and must give
        // the same names.
        auto unnamed = 0;
        auto nextName = [&]() { return unnamed++ == 0 ? name : name + "_" + std::to_string(unnamed - 1); };
        std::string defaultExport;
        auto found = [&](StringRef exported) {
            if (defaultExport.empty())
            {
                defaultExport = exported.str();
                defaultExportByFile[canonicalPath] = defaultExport;
                if (readFacts)
                {
                    readFacts->defaultExport = defaultExport;
                }
            }
        };

        // the names the file declares as types only (an interface, a type alias) and not as values too: `export
        // default Foo` of one exports a type, which no value stands for ("failed to legalize 'ts.InterfaceRef'")
        llvm::StringSet<> typeOnlyNames;
        llvm::StringSet<> valueNames;
        for (auto &statement : sourceFile->statements)
        {
            // each read through its own node type: their layouts differ, and a `name` read through another
            // (NamedDeclaration) was a crash under gcc
            if (statement == SyntaxKind::InterfaceDeclaration)
            {
                typeOnlyNames.insert(MLIRHelper::getName(statement.as<InterfaceDeclaration>()->name));
            }
            else if (statement == SyntaxKind::TypeAliasDeclaration)
            {
                typeOnlyNames.insert(MLIRHelper::getName(statement.as<TypeAliasDeclaration>()->name));
            }
            else if (statement == SyntaxKind::ClassDeclaration)
            {
                if (auto declarationName = statement.as<ClassDeclaration>()->name)
                {
                    valueNames.insert(MLIRHelper::getName(declarationName));
                }
            }
            else if (statement == SyntaxKind::FunctionDeclaration)
            {
                if (auto declarationName = statement.as<FunctionDeclaration>()->name)
                {
                    valueNames.insert(MLIRHelper::getName(declarationName));
                }
            }
            else if (statement == SyntaxKind::EnumDeclaration)
            {
                valueNames.insert(MLIRHelper::getName(statement.as<EnumDeclaration>()->name));
            }
            else if (statement == SyntaxKind::ModuleDeclaration)
            {
                valueNames.insert(MLIRHelper::getName(statement.as<ModuleDeclaration>()->name));
            }
            else if (statement == SyntaxKind::VariableStatement)
            {
                for (auto variable : statement.as<VariableStatement>()->declarationList->declarations)
                {
                    if (variable->name == SyntaxKind::Identifier)
                    {
                        valueNames.insert(MLIRHelper::getName(variable->name.as<Identifier>()));
                    }
                }
            }
        }

        // the top-level statements that declare a name (a function's overloads are several)
        auto declarationsOf = [&](StringRef wanted) {
            SmallVector<Statement *> found;
            for (auto &statement : sourceFile->statements)
            {
                Node declarationName;
                if (statement == SyntaxKind::InterfaceDeclaration)
                {
                    declarationName = statement.as<InterfaceDeclaration>()->name;
                }
                else if (statement == SyntaxKind::TypeAliasDeclaration)
                {
                    declarationName = statement.as<TypeAliasDeclaration>()->name;
                }
                else if (statement == SyntaxKind::ClassDeclaration)
                {
                    declarationName = statement.as<ClassDeclaration>()->name;
                }
                else if (statement == SyntaxKind::FunctionDeclaration)
                {
                    declarationName = statement.as<FunctionDeclaration>()->name;
                }
                else if (statement == SyntaxKind::EnumDeclaration)
                {
                    declarationName = statement.as<EnumDeclaration>()->name;
                }
                else if (statement == SyntaxKind::ModuleDeclaration)
                {
                    declarationName = statement.as<ModuleDeclaration>()->name;
                }
                else if (statement == SyntaxKind::VariableStatement)
                {
                    for (auto variable : statement.as<VariableStatement>()->declarationList->declarations)
                    {
                        if (variable->name == SyntaxKind::Identifier && MLIRHelper::getName(variable->name.as<Identifier>()) == wanted)
                        {
                            found.push_back(&statement);
                            break;
                        }
                    }

                    continue;
                }

                if (declarationName && declarationName == SyntaxKind::Identifier &&
                    MLIRHelper::getName(declarationName.as<Identifier>()) == wanted)
                {
                    found.push_back(&statement);
                }
            }

            return found;
        };
        auto markExported = [&](StringRef wanted) {
            auto found = declarationsOf(wanted);
            for (auto *statement : found)
            {
                if (!hasModifier(*statement, SyntaxKind::ExportKeyword))
                {
                    (*statement)->modifiers.push_back(nf.createToken(SyntaxKind::ExportKeyword));
                }
            }

            return !found.empty();
        };

        // `export { a, b as c }` of the file's own declarations: each is exported, as `export` written on it would
        // make it; `c` is another name for `b`, which the statement registers where it is generated (an import's
        // alias). `export { a as default }` makes a the default export. They were "'export { ... }' statements are
        // not supported" (TSLANG 191).
        // `export = X` (CommonJS): X is what `import x = require("./m")` binds x to - a declaration of the file,
        // exported, or the value of an expression, kept in an exported constant as `export default <expression>` is
        for (auto &statement : sourceFile->statements)
        {
            if (statement == SyntaxKind::ExportDeclaration && !statement.as<ExportDeclaration>()->moduleSpecifier)
            {
                auto exportClause = statement.as<ExportDeclaration>()->exportClause;
                if (exportClause && exportClause == SyntaxKind::NamedExports)
                {
                    for (auto element : exportClause.as<NamedExports>()->elements)
                    {
                        auto local = MLIRHelper::getName(element->propertyName ? element->propertyName : element->name);
                        auto exported = MLIRHelper::getName(element->name);
                        markExported(local);
                        if (exported == "default")
                        {
                            found(local);
                        }
                    }
                }

                continue;
            }

            if (statement == SyntaxKind::ExportAssignment && statement.as<ExportAssignment>()->isExportEquals)
            {
                auto exportAssignment = statement.as<ExportAssignment>();
                std::string exportedName;
                if (exportAssignment->expression == SyntaxKind::Identifier)
                {
                    exportedName = MLIRHelper::getName(exportAssignment->expression.as<Identifier>());
                    markExported(exportedName);
                    auto emptyStatement = nf.createEmptyStatement();
                    emptyStatement->pos = statement->pos;
                    emptyStatement->_end = statement->_end;
                    statement = emptyStatement;
                }
                else
                {
                    exportedName = nextName();
                    NodeArray<VariableDeclaration> declarations;
                    auto declaration = nf.createVariableDeclaration(nf.createIdentifier(convertUTF8toWide(exportedName)),
                                                                    undefined, undefined, exportAssignment->expression);
                    declaration->pos = exportAssignment->pos;
                    declaration->_end = exportAssignment->_end;
                    declarations.push_back(declaration);

                    ModifiersArray modifiers;
                    modifiers.push_back(nf.createToken(SyntaxKind::ExportKeyword));
                    auto declarationList = nf.createVariableDeclarationList(declarations, NodeFlags::Const);
                    declarationList->pos = exportAssignment->pos;
                    declarationList->_end = exportAssignment->_end;
                    auto variableStatement = nf.createVariableStatement(modifiers, declarationList);
                    variableStatement->pos = exportAssignment->pos;
                    variableStatement->_end = exportAssignment->_end;
                    variableStatement->parent = sourceFile;
                    statement = variableStatement;
                }

                exportEqualsByFile[canonicalPath] = exportedName;
                if (readFacts)
                {
                    readFacts->exportEquals = exportedName;
                }
                found(exportedName);
            }
        }

        for (auto &statement : sourceFile->statements)
        {
            if (statement == SyntaxKind::ExportAssignment && !statement.as<ExportAssignment>()->isExportEquals
                && statement.as<ExportAssignment>()->expression == SyntaxKind::Identifier)
            {
                auto exportedName = MLIRHelper::getName(statement.as<ExportAssignment>()->expression.as<Identifier>());
                if (typeOnlyNames.contains(exportedName) && !valueNames.contains(exportedName))
                {
                    auto emptyStatement = nf.createEmptyStatement();
                    emptyStatement->pos = statement->pos;
                    emptyStatement->_end = statement->_end;
                    statement = emptyStatement;
                    continue;
                }
            }

            if (statement == SyntaxKind::ExportAssignment && !statement.as<ExportAssignment>()->isExportEquals)
            {
                auto constantName = nextName();
                auto exportAssignment = statement.as<ExportAssignment>();
                NodeArray<VariableDeclaration> declarations;
                auto declaration = nf.createVariableDeclaration(nf.createIdentifier(convertUTF8toWide(constantName)), undefined,
                                                                undefined, exportAssignment->expression);
                declaration->pos = exportAssignment->pos;
                declaration->_end = exportAssignment->_end;
                declaration->internalFlags |= InternalFlags::DefaultExport;
                declarations.push_back(declaration);

                ModifiersArray modifiers;
                modifiers.push_back(nf.createToken(SyntaxKind::ExportKeyword));
                auto declarationList = nf.createVariableDeclarationList(declarations, NodeFlags::Const);
                declarationList->pos = exportAssignment->pos;
                declarationList->_end = exportAssignment->_end;
                auto variableStatement = nf.createVariableStatement(modifiers, declarationList);
                variableStatement->pos = exportAssignment->pos;
                variableStatement->_end = exportAssignment->_end;
                variableStatement->parent = sourceFile;
                statement = variableStatement;
                found(constantName);
                continue;
            }

            // (a function's overloads are one default export: the first named one is kept)
            if ((statement == SyntaxKind::FunctionDeclaration || statement == SyntaxKind::ClassDeclaration)
                && hasModifier(statement, SyntaxKind::ExportKeyword) && hasModifier(statement, SyntaxKind::DefaultKeyword))
            {
                auto declaration = statement.as<NamedDeclaration>();
                if (!declaration->name)
                {
                    declaration->name = nf.createIdentifier(convertUTF8toWide(nextName()));
                }

                found(MLIRHelper::getName(declaration->name));
            }
        }
    }

    static std::string fileKey(SourceFile sourceFile)
    {
        return convertWideToUTF8(sourceFile->resolvedPath);
    }

    // A source file's text as the parser's UTF-16 units. A file saved as UTF-16 (a byte order mark FF FE or
    // FE FF) is read as UTF-16; any other is UTF-8, and a byte that isn't valid UTF-8 there is U+FFFD. Read
    // with stows() as UTF-8 regardless, a UTF-16 file and an invalid byte (`/\xA0/u`) aborted the compiler.
    static std::wstring decodeSourceText(llvm::StringRef bytes)
    {
        std::wstring text;
        auto *data = reinterpret_cast<const unsigned char *>(bytes.data());
        auto size = bytes.size();
        if (size >= 2 && ((data[0] == 0xFF && data[1] == 0xFE) || (data[0] == 0xFE && data[1] == 0xFF)))
        {
            auto littleEndian = data[0] == 0xFF;
            text.reserve(size / 2);
            for (size_t i = 2; i + 1 < size; i += 2)
            {
                auto unit = littleEndian ? (data[i] | (data[i + 1] << 8)) : ((data[i] << 8) | data[i + 1]);
                text.push_back(static_cast<wchar_t>(unit));
            }

            return text;
        }

        text.reserve(size);
        llvm::SmallVector<llvm::UTF16, 2> units(2);
        auto *source = reinterpret_cast<const llvm::UTF8 *>(data);
        auto *sourceEnd = source + size;
        while (source < sourceEnd)
        {
            if (*source < 0x80)
            {
                text.push_back(static_cast<wchar_t>(*source++));
                continue;
            }

            // one character at a time, so that a bad one costs only itself
            auto length = static_cast<size_t>(llvm::getNumBytesForUTF8(*source));
            auto *target = units.data();
            if (length > static_cast<size_t>(sourceEnd - source)
                || llvm::ConvertUTF8toUTF16(&source, source + length, &target, units.data() + units.size(),
                                            llvm::strictConversion) != llvm::conversionOK)
            {
                text.push_back(static_cast<wchar_t>(0xFFFD));
                source++;
                continue;
            }

            for (auto *unit = units.data(); unit < target; ++unit)
            {
                text.push_back(static_cast<wchar_t>(*unit));
            }
        }

        return text;
    }

    static void markUnprocessed(SourceFile sourceFile);

    // The parses the compiles of this process share (parseSourceText), free ones by file name and text. Never freed:
    // it lasts as long as the process, and a tree's parent links keep it alive anyway.
    namespace
    {
    struct ParsePool
    {
        std::mutex mutex;
        llvm::StringMap<std::vector<MLIRGenImpl::PooledParse>> free;
    };

    ParsePool &parsePool()
    {
        static auto *pool = new ParsePool();
        return *pool;
    }
    } // namespace

    // Only for a process that compiles several files (sharesParses); TSLANG_NO_PARSE_POOL=1 parses every file in each
    // compile, as before (to compare).
    static bool usesParsePool(const CompileOptions &compileOptions)
    {
        static const bool disabled = [] {
            auto value = getenv("TSLANG_NO_PARSE_POOL");
            return value && *value && *value != '0';
        }();
        return compileOptions.sharesParses && !disabled;
    }

    SourceFile MLIRGenImpl::parseSourceText(const std::wstring &fileName, StringRef text, StringRef canonicalPath, bool count)
    {
        // A parse taken from the pool is that file's text parsed and read as this would parse and read it: the same
        // name and text (the key), the same canonical path (it comes of the name). MLIRGen writes into a tree as it
        // generates it: the marks of what it generated are cleared (markUnprocessed), and the rest is the same
        // every time, as it already was for a parse used again by the next module of one compile (loadImportFile).
        // One compile at a time uses a parse: one in use is not in the pool.
        std::string key;
        auto pooled = usesParsePool(compileOptions);
        if (pooled)
        {
            key = (convertWideToUTF8(fileName) + "\n" + std::to_string(text.size()) + "\n" +
                   std::to_string(llvm::xxh3_64bits(text)));
            std::optional<PooledParse> taken;
            {
                auto &pool = parsePool();
                std::lock_guard<std::mutex> lock(pool.mutex);
                auto found = pool.free.find(key);
                if (found != pool.free.end() && !found->second.empty())
                {
                    taken = std::move(found->second.back());
                    found->second.pop_back();
                }
            }

            if (taken)
            {
                markUnprocessed(taken->file);
                auto &facts = taken->facts;
                for (auto &[name, exportEquals] : facts.ambientModules)
                {
                    ambientModuleExportEquals[name] = exportEquals;
                }

                if (facts.defaultExport)
                {
                    defaultExportByFile[facts.canonicalPath] = *facts.defaultExport;
                }

                if (facts.exportEquals)
                {
                    exportEqualsByFile[facts.canonicalPath] = *facts.exportEquals;
                }

                dispatchedMethods.insert(facts.dispatchedMethods.begin(), facts.dispatchedMethods.end());
                for (auto &[method, function] : facts.genericInterfaceMethods)
                {
                    genericInterfaceMethods[method] = function;
                }

                if (count)
                {
                    stats.parsesReused++;
                }
                auto file = taken->file;
                pooledParses.emplace_back(std::move(key), std::move(*taken));
                return file;
            }
        }

        if (count)
        {
            stats.filesParsed++;
        }

        Parser parser;
        auto sourceFile = parser.parseSourceFile(fileName, decodeSourceText(text), ScriptTarget::Latest);
        sourceFile->resolvedPath = convertUTF8toWide(canonicalPath.str());
        // (an object type names itself as an interface only)
        if (text.contains("type "))
        {
            RecursiveTypeAliases().rewrite(sourceFile);
        }

        ReadFacts facts;
        facts.canonicalPath = canonicalPath.str();
        MLIRValueGuard<ReadFacts *> factsGuard(readFacts);
        readFacts = &facts;
        lowerDefaultExports(sourceFile, canonicalPath);
        if (pooled)
        {
            pooledParses.emplace_back(std::move(key), PooledParse{sourceFile, std::move(facts)});
        }

        return sourceFile;
    }

    MLIRGenImpl::~MLIRGenImpl()
    {
        if (pooledParses.empty())
        {
            return;
        }

        auto &pool = parsePool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        for (auto &[key, parse] : pooledParses)
        {
            pool.free[key].push_back(std::move(parse));
        }
    }

    std::pair<SourceFile, std::vector<SourceFile>> MLIRGenImpl::loadSourceBuf(mlir::Location location, const llvm::MemoryBuffer *sourceBuf, bool isMain)
    {
        StatsModeScope parseTime(stats, 2);
        std::vector<SourceFile> includeFiles;
        std::vector<string> filesToProcess;

        LocationHelper lh(builder.getContext());

        auto [file, lineAndColumn] = lh.getLineAndColumnAndFile(location);
        auto dirName = file.getDirectory();
        auto sourceFileName = file.getName();

        SmallString<256> fullPath;
        sys::path::append(fullPath, dirName.getValue());
        sys::path::append(fullPath, sourceFileName.getValue());

        auto fullPathW = stows(fullPath.str().str());

        auto sourceFilePath = canonicalFilePath(fullPath);
        auto sourceFile = parseSourceText(fullPathW, sourceBuf->getBuffer(), sourceFilePath, countTopParse);

        // add default lib
        if (isMain)
        {
            if (sourceFile->hasNoDefaultLib)
            {
                compileOptions.noDefaultLib = true;
            }

            if (!compileOptions.noDefaultLib)
            {
                //  S(DEFAULT_LIB_DIR "/lib.d.ts")
                filesToProcess.push_back(convertUTF8toWide(compileOptions.defaultDeclarationTSFile));
            }

            auto strictNull = sourceFile->pragmas.find(S("strict-null"));
            if (strictNull != sourceFile->pragmas.end())
            {                
                auto option = strictNull->second.front().find(S("option"));
                if (option != strictNull->second.front().end()) 
                {
                    compileOptions.strictNullChecks = option->second._arg.value == S("true");
                    mth.setStrictNullChecks(compileOptions.strictNullChecks);
                }
            }
        }

        // Every file referenced, directly or through another, is loaded once, and comes after the
        // files it references, so a declaration precedes its uses: for a diamond (b and c both
        // reference common) that is common, b, c. The file being loaded is already seen, so a
        // reference back to it, or a reference cycle, ends there.
        llvm::StringSet<> seenFiles;
        seenFiles.insert(sourceFilePath);

        // A file that is not there fails the load: the program would otherwise be compiled
        // without the declarations it asked for.
        auto anyMissing = false;

        // `referencing` holds the reference (null for the default lib), in the directory
        // `referencingDir`: a relative path is that file's, as in TypeScript, so it is looked for
        // there first. Then as before - the working directory, the main file's directory, the
        // default lib's - which a reference relative to the main file from a file elsewhere
        // still relies on. `fromDefaultLib`: the file is the default lib or one it references.
        std::function<void(const string &, SourceFile, const ts::data::FileReference *, StringRef, bool)> loadReferencedFile =
            [&](const string &includeFileName, SourceFile referencing, const ts::data::FileReference *reference, StringRef referencingDir,
                bool fromDefaultLib) {
            auto includeFileNameUtf8 = convertWideToUTF8(includeFileName);

            std::string actualFilePath;
            llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> includeBuf = std::make_error_code(std::errc::no_such_file_or_directory);
            if (!sys::path::has_root_path(includeFileNameUtf8) && !referencingDir.empty())
            {
                SmallString<256> besideReferencing(referencingDir);
                sys::path::append(besideReferencing, includeFileNameUtf8);
                if (isImportFileAt(besideReferencing))
                {
                    includeBuf = sourceMgr.OpenIncludeFile(besideReferencing.str().str(), actualFilePath);
                }
            }

            if (!includeBuf)
            {
                includeBuf = sourceMgr.OpenIncludeFile(includeFileNameUtf8, actualFilePath);
            }

            mlir::Location referenceLocation = location;
            if (reference)
            {
                auto start = reference->pos.textPos > 0 ? reference->pos.textPos : reference->pos.pos;
                referenceLocation = loc2(referencing, convertWideToUTF8(referencing->fileName), start,
                                         static_cast<int>(reference->_end) - start);
            }

            if (!includeBuf)
            {
                emitError(referenceLocation) << TSLANG_CODE(20652) << "can't open file: " << includeFileNameUtf8;
                anyMissing = true;
                return;
            }

            // the declarations tslang wrote beside a shared library: see loadIncludeFile
            if (isLibraryDeclarationsText((*includeBuf)->getBuffer()))
            {
                emitError(referenceLocation) << TSLANG_CODE(20688) << "'" << includeFileNameUtf8
                                             << "' holds the declarations of a shared library, which `import` reads "
                                                "beside the library; the library itself is not there";
                anyMissing = true;
                return;
            }

            auto includeFilePath = canonicalFilePath(actualFilePath);
            if (!seenFiles.insert(includeFilePath).second)
            {
                return;
            }

            // the references of a module the JIT cache declares (loadImportReferences): one generated already is
            // skipped by the caller, and the files it references were generated before it; one parsed for an earlier
            // pass (discovery, then the module) is that parse again
            SourceFile includeFile;
            if (skipEmittedReferences)
            {
                if (emittedFiles.contains(includeFilePath))
                {
                    return;
                }

                // (not one being generated: its marks are in use)
                auto parsed = parsedReferences.find(includeFilePath);
                if (parsed != parsedReferences.end() && !referencesInProgress.contains(includeFilePath))
                {
                    includeFile = parsed->second;
                    markUnprocessed(includeFile);
                }
            }

            if (includeFile)
            {
                auto includeFileDir = sys::path::parent_path(actualFilePath).str();
                for (auto &refFile : includeFile->referencedFiles)
                {
                    loadReferencedFile(refFile.fileName, includeFile, &refFile, includeFileDir, fromDefaultLib);
                }

                includeFiles.push_back(includeFile);
                return;
            }

            if (fromDefaultLib)
            {
                defaultLibFiles.insert(includeFilePath);
            }

            auto id = sourceMgr.AddNewSourceBuffer(std::move(*includeBuf), SMLoc());

            SmallString<256> fullPath;
            if (!sys::path::has_root_path(actualFilePath))
            {
                sys::path::append(fullPath, dirName.getValue());
            }

            sys::path::append(fullPath, actualFilePath);

            const auto *sourceBuf = sourceMgr.getMemoryBuffer(id);

            auto actualFilePathW = convertUTF8toWide(fullPath.str().str());

            includeFile = parseSourceText(actualFilePathW, sourceBuf->getBuffer(), includeFilePath, true);
            if (skipEmittedReferences && !referencesInProgress.contains(includeFilePath))
            {
                parsedReferences[includeFilePath] = includeFile;
            }

            // the library's functions, known before any code is: a function of the program by one of their names
            // is one of its own (getNameOfFunction)
            if (fromDefaultLib)
            {
                for (auto statement : includeFile->statements)
                {
                    if (statement == SyntaxKind::FunctionDeclaration && statement.as<FunctionDeclaration>()->name)
                    {
                        libraryFunctionNames.insert(MLIRHelper::getName(statement.as<FunctionDeclaration>()->name));
                    }
                }
            }

            // the directory of the file opened, which is where its own references are
            auto includeFileDir = sys::path::parent_path(actualFilePath).str();
            for (auto &refFile : includeFile->referencedFiles)
            {
                loadReferencedFile(refFile.fileName, includeFile, &refFile, includeFileDir, fromDefaultLib);
            }

            includeFiles.push_back(includeFile);
        };

        // only the default lib is in filesToProcess
        for (auto &fileToProcess : filesToProcess)
        {
            loadReferencedFile(fileToProcess, sourceFile, nullptr, StringRef(), true);
        }

        auto sourceFileDir = sys::path::parent_path(fullPath).str();
        for (auto &refFile : sourceFile->referencedFiles)
        {
            loadReferencedFile(refFile.fileName, sourceFile, &refFile, sourceFileDir, false);
        }

        if (anyMissing)
        {
            return {SourceFile(), {}};
        }

        return {sourceFile, includeFiles};
    }

    std::pair<SourceFile, std::vector<SourceFile>> MLIRGenImpl::loadImportFile(mlir::Location location, StringRef fullPath,
                                                                               StringRef canonicalPath)
    {
        auto cached = parsedImports.find(canonicalPath);
        if (cached == parsedImports.end())
        {
            auto loaded = loadIncludeFile(location, fullPath);
            if (loaded.first)
            {
                parsedImports[canonicalPath] = loaded;
            }

            return loaded;
        }

        // An import already on the generation stack is never reloaded (filesInProgress), so no pass
        // is still using these nodes.
        markUnprocessed(cached->second.first);
        for (auto includeFile : cached->second.second)
        {
            markUnprocessed(includeFile);
        }

        return cached->second;
    }

    // A parse used again as freshly parsed: a pass marks the statements and members it generated `processed`, and the
    // next module generates them all again. The rest MLIRGen writes into the tree (accessor methods added to a class,
    // internal flags) is the same every time, as it already was for discovery followed by codegen of one parse.
    static void markUnprocessed(SourceFile sourceFile)
    {
        // (a work list, not a recursion: one level of it per level of a long `a + b + c ...` overflowed the stack when
        // a JIT-cache compile reused the parse - tsc's binderBinaryExpressionStress)
        llvm::SmallVector<Node> work{sourceFile.as<Node>()};
        FuncT<> pushNode = [&](Node child) -> Node {
            if (child)
            {
                work.push_back(child);
            }

            return undefined;
        };
        ArrayFuncT<> pushArray = [&](NodeArray<Node> children) -> Node {
            for (auto child : children)
            {
                if (child)
                {
                    work.push_back(child);
                }
            }

            return undefined;
        };

        while (!work.empty())
        {
            auto node = work.pop_back_val();
            node->processed = false;
            forEachChild(node, pushNode, pushArray);
        }
    }

    // The length of the comments, blank lines and `#!` line at the top of a text: where a `/// <reference>` may be
    // (a reference after the first statement is an ordinary comment). None for a UTF-16 text: not scanned.
    static std::optional<size_t> leadingCommentsLength(StringRef text)
    {
        if (text.starts_with("\xFF\xFE") || text.starts_with("\xFE\xFF"))
        {
            return std::nullopt;
        }

        size_t at = text.starts_with("\xEF\xBB\xBF") ? 3 : 0;
        auto lineEnd = [&](size_t from) {
            auto end = text.find('\n', from);
            return end == StringRef::npos ? text.size() : end + 1;
        };

        if (text.substr(at).starts_with("#!"))
        {
            at = lineEnd(at);
        }

        while (at < text.size())
        {
            auto c = text[at];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v')
            {
                at++;
            }
            else if (text.substr(at).starts_with("//"))
            {
                at = lineEnd(at);
            }
            else if (text.substr(at).starts_with("/*"))
            {
                auto end = text.find("*/", at + 2);
                if (end == StringRef::npos)
                {
                    return text.size();
                }

                at = end + 2;
            }
            else
            {
                break;
            }
        }

        return at;
    }

    std::pair<SourceFile, std::vector<SourceFile>> MLIRGenImpl::loadImportReferences(mlir::Location location, StringRef path)
    {
        auto text = llvm::MemoryBuffer::getFile(path);
        auto length = text ? leadingCommentsLength((*text)->getBuffer()) : std::nullopt;
        if (!length)
        {
            // (unread or UTF-16: parsed whole, as before)
            return loadImportFile(location, path, path);
        }

        auto id = sourceMgr.AddNewSourceBuffer(
            llvm::MemoryBuffer::getMemBufferCopy((*text)->getBuffer().take_front(*length), path), SMLoc());
        const auto *sourceBuf = sourceMgr.getMemoryBuffer(id);
        auto sourceFileLoc =
            mlir::FileLineColLoc::get(builder.getContext(), sourceBuf->getBufferIdentifier(), /*line=*/0, /*column=*/0);

        MLIRValueGuard<bool> skipGuard(skipEmittedReferences);
        skipEmittedReferences = true;
        // the file's top, not the file: not counted
        MLIRValueGuard<bool> countGuard(countTopParse);
        countTopParse = false;
        return loadSourceBuf(sourceFileLoc, sourceBuf);
    }

    MLIRGenImpl::ImportUnit *MLIRGenImpl::recordingImportUnit()
    {
        if (importRecordStack.empty() || importRecordStack.back().empty())
        {
            return nullptr;
        }

        return &importUnits[importRecordStack.back()];
    }

    // `/// <reference path="used.ts" />` with `function make(): Late` in used.ts and `class Late` in this file: used.ts is generated
    // first, and names what is not declared yet. Asked once nothing in it can be done without: the file's types and classes are
    // declared here. One that needs something of used.ts in its turn fails here, says nothing - its name is known by then - and
    // is declared where it is written. Was any tried?
    bool MLIRGenImpl::declareTypesOfReferencingFile(SourceFile file, const GenContext &genContext)
    {
        SourceFileScope sourceFileScope(*this, file);
        MLIRNamespaceGuard moduleGuard(currentNamespace);
        currentNamespace = rootNamespace;
        enterModuleNamespace(file);

        auto anyTried = false;
        for (auto progress = true; progress;)
        {
            progress = false;
            for (auto &statement : file->statements)
            {
                if ((statement != SyntaxKind::InterfaceDeclaration && statement != SyntaxKind::TypeAliasDeclaration
                     && statement != SyntaxKind::EnumDeclaration && statement != SyntaxKind::ClassDeclaration)
                    || declaredForReferences.contains(statement.operator->()))
                {
                    continue;
                }

                anyTried = true;
                std::vector<mlir::Diagnostic> said;
                auto insertionPointBefore = builder.saveInsertionPoint();
                auto declared = false;
                {
                    mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [&](mlir::Diagnostic &diag) {
                        said.push_back(std::move(diag));
                        return mlir::success();
                    });
                    declared = mlir::succeeded(mlirGen(statement, genContext));
                }

                if (!declared)
                {
                    builder.restoreInsertionPoint(insertionPointBefore);
                    continue;
                }

                for (auto &diag : said)
                {
                    builder.getContext()->getDiagEngine().emit(std::move(diag));
                }

                declaredForReferences.insert(statement.operator->());
                progress = true;
            }
        }

        return anyTried;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenRecordedInclude(SourceFile includeFile, const GenContext &genContext)
    {
        MLIRNamespaceGuard rootGuard(currentNamespace);
        currentNamespace = rootNamespace;
        auto key = fileKey(includeFile);
        importRecordStack.push_back(importUnits[key].recorded ? std::string() : key);

        // A program's `/// <reference>`d file's top-level code (`wgf_presentation_set(...)`, `print("a")`) runs
        // when the program starts, from a global constructor of its own after the file's variables are
        // initialized, as an imported module's does (generateModuleInitCode). Generated with its declarations it
        // was left at module level, outside any function, and the compiler crashed translating it to LLVM IR
        // (GitHub #1144 item 7). The default library's files are left as they are.
        SmallVector<Statement> heldCode;
        if (!declarationMode && !defaultLibFiles.contains(key))
        {
            for (auto statement : includeFile->statements)
            {
                if (isCodeStatment(statement) && !statement->processed)
                {
                    statement->processed = true;
                    heldCode.push_back(statement);
                }
            }
        }

        // the file's code, run by global constructors, is cut where its namespaces are (#1193)
        NamespaceCodeContainer fileContainer;
        fileContainer.runsCode = !heldCode.empty();
        auto *savedContainer = namespaceCodeContainer;
        namespaceCodeContainer = &fileContainer;
        auto result = mlirGen(includeFile->statements, genContext);
        namespaceCodeContainer = savedContainer;
        for (auto statement : heldCode)
        {
            statement->processed = false;
        }

        if (mlir::succeeded(result) && !heldCode.empty())
        {
            result = generateModuleInitCode(loc(includeFile), includeFile->statements, genContext);
        }

        auto recorded = importRecordStack.back();
        importRecordStack.pop_back();
        if (!recorded.empty())
        {
            if (mlir::succeeded(result))
            {
                importUnits[recorded].recorded = true;
            }
            else
            {
                importUnits.erase(recorded);
            }
        }

        return result;
    }

    bool MLIRGenImpl::replayImportGlobals(StringRef path)
    {
        llvm::StringSet<> visited;
        mlir::SmallVector<ImportUnit *> units;

        // A file `importKey` references, generated into this module the first time it is reached
        // here, as generating the import would (mlirCodeGenModule); recorded on the way. A file a
        // module referenced is emitted by its discovery's dummy run first, so a nested import
        // finds it there and skips it: it is first generated, and recorded, only here.
        auto generateReferencedFile = [&](StringRef importKey, StringRef key) {
            auto parsed = parsedImports.find(importKey);
            if (parsed == parsedImports.end())
            {
                return false;
            }

            for (auto includeFile : parsed->second.second)
            {
                if (fileKey(includeFile) != key)
                {
                    continue;
                }

                mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
                mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &diag) {
                    postponedMessages.emplace_back(new mlir::Diagnostic(std::move(diag)));
                });

                GenContext genContext{};
                genContext.rootContext = &genContext;
                genContext.postponedMessages = &postponedMessages;

                SourceFileScope sourceFileScope(*this, includeFile);
                if (mlir::failed(mlirGenRecordedInclude(includeFile, genContext)))
                {
                    return false;
                }

                emittedFiles.insert(key);
                return true;
            }

            return false;
        };

        std::function<bool(StringRef, StringRef)> collect = [&](StringRef parentKey, StringRef key) {
            if (!visited.insert(key).second)
            {
                return true;
            }

            // in this module already, and so are its globals
            if (emittedFiles.contains(key))
            {
                return true;
            }

            auto found = importUnits.find(key);
            if ((found == importUnits.end() || !found->second.recorded) && !parentKey.empty() &&
                generateReferencedFile(parentKey, key))
            {
                return true;
            }

            if (found == importUnits.end() || !found->second.recorded || !found->second.skippable)
            {
                return false;
            }

            units.push_back(&found->second);
            for (auto &child : found->second.children)
            {
                if (!collect(key, child))
                {
                    return false;
                }
            }

            return true;
        };

        if (!collect(StringRef(), path))
        {
            return false;
        }

        for (auto *unit : units)
        {
            for (auto &[name, variableDeclaration] : unit->globals)
            {
                if (!fullNameGlobalsMap.count(name))
                {
                    fullNameGlobalsMap.insert(name, variableDeclaration);
                }
            }
        }

        return true;
    }

    mlir::LogicalResult MLIRGenImpl::showMessages(SourceFile module, std::vector<SourceFile> includeFiles)
    {
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &diag) {
            sourceMgrHandler.emit(diag);
        });

        if (mlir::failed(report(module, includeFiles)))
        {
            return mlir::failure();
        }

        return mlir::success();
    }

    mlir::ModuleOp MLIRGenImpl::mlirGenSourceFile(SourceFile module, std::vector<SourceFile> includeFiles)
    {
        if (mlir::failed(showMessages(module, includeFiles)))
        {
            return nullptr;
        }        

        DITableScopeT debugSourceFileScope(debugScope);
        if (mlir::failed(mlirGenCodeGenInit(module)))
        {
            return nullptr;
        }

        SymbolTableScopeT varScope(symbolTable);
        llvm::ScopedHashTableScope<StringRef, NamespaceInfo::TypePtr> fullNamespacesMapScope(fullNamespacesMap);
        llvm::ScopedHashTableScope<StringRef, VariableDeclarationDOM::TypePtr> fullNameGlobalsMapScope(
            fullNameGlobalsMap);
        llvm::ScopedHashTableScope<StringRef, GenericFunctionInfo::TypePtr> fullNameGenericFunctionsMapScope(
            fullNameGenericFunctionsMap);
        llvm::ScopedHashTableScope<StringRef, EnumInfo::TypePtr> fullNameEnumsMapScope(fullNameEnumsMap);
        llvm::ScopedHashTableScope<StringRef, ClassInfo::TypePtr> fullNameClassesMapScope(fullNameClassesMap);
        // the specializations deferred while this module is generated go with its classes (DeferredClassSpecialization)
        auto savedDeferredClassSpecializations = deferredClassSpecializations;
        auto restoreDeferredClassSpecializations = llvm::make_scope_exit(
            [&]() { deferredClassSpecializations = std::move(savedDeferredClassSpecializations); });
        auto savedDeferredInterfaceSpecializations = deferredInterfaceSpecializations;
        auto restoreDeferredInterfaceSpecializations = llvm::make_scope_exit(
            [&]() { deferredInterfaceSpecializations = std::move(savedDeferredInterfaceSpecializations); });
        llvm::ScopedHashTableScope<StringRef, GenericClassInfo::TypePtr> fullNameGenericClassesMapScope(
            fullNameGenericClassesMap);
        llvm::ScopedHashTableScope<StringRef, InterfaceInfo::TypePtr> fullNameInterfacesMapScope(fullNameInterfacesMap);
        llvm::ScopedHashTableScope<StringRef, GenericInterfaceInfo::TypePtr> fullNameGenericInterfacesMapScope(
            fullNameGenericInterfacesMap);
        SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);

        // an imported module importing the program back does not generate the program again
        filesInProgress.insert(fileKey(module));
        enterModuleNamespace(module);
        mainModuleNamespace = currentNamespace->isModule ? currentNamespace : NamespaceInfo::TypePtr();
        currentNamespace = rootNamespace;
        // nor does a library holding the program declare the program again
        auto programSuffix = moduleSymbolSuffix(fileKey(module));
        declSymbolsInProgress.insert(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_") + programSuffix);
        declSymbolsInProgress.insert(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_generic_") + programSuffix);

        // the @gpu and @npu functions, whose calls are launches: known before any call of one is generated
        for (auto statement : module->statements)
        {
            if (statement == SyntaxKind::FunctionDeclaration && statement.as<FunctionDeclaration>()->name)
            {
                auto functionDeclaration = statement.as<FunctionDeclaration>();
                if (functionDeclaration->body && functionDeclaration->body == SyntaxKind::Block)
                    moduleFunctionDeclarations[MLIRHelper::getName(functionDeclaration->name)] = functionDeclaration;
                iterateDecorators(functionDeclaration, GenContext(), [&](StringRef name, SmallVector<StringRef>) {
                    if (name == "gpu")
                    {
                        gpuLaunchedFunctions.insert(MLIRHelper::getName(functionDeclaration->name));
                    }

                    if (name == "npu")
                    {
                        npuLaunchedFunctions.insert(MLIRHelper::getName(functionDeclaration->name));
                    }

                    // (an @npu function is a @kernel that a call launches: npuLaunch finds it here)
                    if (name == "kernel" || name == "npu")
                    {
                        gpuKernelFunctions[MLIRHelper::getName(functionDeclaration->name)] = functionDeclaration;
                    }
                });
            }
        }

        static const char *gpuLaunchers[] = {"gpuLaunch", "gpuReduce", "gpuMap", "gpuFilter", "gpuFold",
                                             "gpuSort",   "gpuScan",   "gpuMin", "gpuMax",    "gpuMatMul"};
        for (auto launcher : gpuLaunchers)
        {
            gpuProgram = gpuProgram || module->text.find(convertUTF8toWide(launcher)) != string::npos;
        }

        gpuProgram = gpuProgram || !gpuKernelFunctions.empty() || !gpuLaunchedFunctions.empty();

        if (mlir::failed(predeclareCachedImports(module, includeFiles)))
        {
            return nullptr;
        }

        stage = Stages::Discovering;
        auto storeDebugInfo = compileOptions.generateDebugInfo;
        compileOptions.generateDebugInfo = false;
        // (before the discovery pass: a class or a function made in `main` is named after it, and the pass left ones of
        // another name behind, `.f_main.B` beside `.f_.u.main.B`, whose members the vtable did not have, #2399)
        mainCalledByFile = hasGlobalCode(module->statements) && callsMainAtTopLevel(module->statements);
        if (mlir::succeeded(mlirDiscoverAllDependencies(module, includeFiles)))
        {
            if (wholeNumberPlaces && wholeNumberPlaces->size() > wholeNumberPlacesKnown)
            {
                return nullptr;
            }

            stage = Stages::SourceGeneration;
            compileOptions.generateDebugInfo = storeDebugInfo;
            if (mlir::succeeded(mlirCodeGenModule(module, includeFiles)))
            {
                if (compileOptions.findImportDepth)
                {
                    auto mainPath = convertWideToUTF8(module->fileName);
                    auto mainFile = canonicalFilePath(mainPath);
                    moduleImportPaths.try_emplace(mainFile, mainPath);
                    // (only its imports are read: the parse just generated has them, and it was parsed once more, #2406)
                    parsedImports.try_emplace(mainFile, std::make_pair(module, includeFiles));
                    llvm::StringSet<> onPath;
                    llvm::StringMap<int> depths;
                    compileOptions.importDepth = importDepthOf(loc(module), mainFile, onPath, depths);
                }

                devirtualizeClosedMethods();
                markFinalClasses();
                markDebugStatements();
                return theModule;
            }
        }

        return nullptr;
    }

    // A call through a class's vtable to a method that no class overrides reaches that method
    // alone, so it is made a direct call, as one on a @final receiver is (ClassMethodAccess): LLVM
    // can inline it. Every class the module made is known by now, the imported sources' too; a
    // class code outside the module may extend - exported, declared or imported, a C++ binding,
    // or one of its subclasses so - keeps its methods virtual.
    // The classes whose objects are of that class only, for -mm=own (OWN_FINAL_CLASSES_ATTR_NAME,
    // TSLANG 84): a @final class, or a declared @cpp one (a C++ object, which holds nothing of ours).
    void MLIRGenImpl::markDebugStatements()
    {
        if (!compileOptions.generateDebugInfo || debugStatements.empty())
        {
            return;
        }

        llvm::SmallVector<mlir::NamedAttribute> files;
        for (auto &entry : debugStatements)
        {
            files.push_back(builder.getNamedAttr(entry.getKey(), builder.getDenseI32ArrayAttr(entry.getValue())));
        }

        theModule->setAttr(DEBUG_STATEMENTS_ATTR_NAME, builder.getDictionaryAttr(files));
    }

    void MLIRGenImpl::markFinalClasses()
    {
        llvm::SmallVector<mlir::Attribute> finals;
        for (auto &classInfo : moduleClasses)
        {
            if (classInfo->isFinal || (classInfo->isCppVTable && classInfo->isDeclaration))
            {
                auto name = builder.getStringAttr(classInfo->fullName);
                if (!llvm::is_contained(finals, name))
                {
                    finals.push_back(name);
                }
            }
        }

        if (!finals.empty())
        {
            theModule->setAttr(OWN_FINAL_CLASSES_ATTR_NAME, builder.getArrayAttr(finals));
        }

        // Each class of the module that extends another, with its base: a release routine of the base
        // (OwnershipRoutineLogic) tells an object of a subclass by its vtable and releases the fields
        // the subclass adds too. Not a C++ class, whose vtable is C++'s; not a generic declaration.
        llvm::SmallVector<mlir::Attribute> bases;
        for (auto &classInfo : moduleClasses)
        {
            if (classInfo->isCppVTable || !classInfo->classType || classInfo->baseClasses.empty() ||
                !classInfo->hasVirtualTable)
            {
                continue;
            }

            auto &base = classInfo->baseClasses.front();
            if (!base->classType || base->isCppVTable || !base->hasVirtualTable)
            {
                continue;
            }

            auto entry = builder.getArrayAttr({mlir::TypeAttr::get(classInfo->classType), mlir::TypeAttr::get(base->classType)});
            if (!llvm::is_contained(bases, entry))
            {
                bases.push_back(entry);
            }
        }

        if (!bases.empty())
        {
            theModule->setAttr(CLASS_BASES_ATTR_NAME, builder.getArrayAttr(bases));
        }

        // (CLASSES_WITHOUT_RTTI_ATTR_NAME)
        llvm::SmallVector<mlir::Attribute> withoutRtti;
        for (auto &classInfo : moduleClasses)
        {
            if (classInfo->classType && (classInfo->isCppVTable || classInfo->isValue || classInfo->isStatic))
            {
                withoutRtti.push_back(mlir::TypeAttr::get(classInfo->classType));
            }
        }

        if (!withoutRtti.empty())
        {
            theModule->setAttr(CLASSES_WITHOUT_RTTI_ATTR_NAME, builder.getArrayAttr(withoutRtti));
        }

        markReadonlyFields();
    }

    // -mm=own: the fields of each class that are `readonly` where they are declared (OWN_READONLY_FIELDS_ATTR_NAME):
    // nothing but the declaring class's constructor writes one (checkReadonlyFieldAssignment), so it is released
    // only with its object, as a stable private field is (OWN_STABLE_FIELDS_ATTR_NAME). Not one a subclass here
    // redeclares writable - the subclass writes the same slot. A class code outside the module may extend is
    // marked so: a subclass there may redeclare the field, and the signature pass counts it only in a program
    // no other module links.
    void MLIRGenImpl::markReadonlyFields()
    {
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            return;
        }

        auto seenOutside = [](const ClassInfo::TypePtr &classInfo) {
            return classInfo->isExport || classInfo->isPublic || classInfo->isDeclaration || classInfo->isImport ||
                   classInfo->isDynamicImport || classInfo->isCppVTable;
        };

        // does a class here extending `classInfo`, directly or not, redeclare `name` writable?
        auto redeclaredWritable = [&](ClassInfo *classInfo, llvm::StringRef name) {
            return llvm::any_of(moduleClasses, [&](const ClassInfo::TypePtr &other) {
                if (other.get() == classInfo || !other->hasBase(classInfo->classType))
                {
                    return false;
                }

                auto found = other->declaredFields.find(name);
                return found != other->declaredFields.end() && !found->second;
            });
        };

        llvm::SmallVector<mlir::Attribute> entries;
        for (auto &classInfo : moduleClasses)
        {
            if (classInfo->isCppVTable || !classInfo->classType || classInfo->isValue)
            {
                continue;
            }

            auto storageType = dyn_cast<mlir_ts::ClassStorageType>(classInfo->classType.getStorageType());
            if (!storageType)
            {
                continue;
            }

            for (auto [position, field] : llvm::enumerate(storageType.getFields()))
            {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                if (!name)
                {
                    continue;
                }

                ClassInfo *declaring = nullptr;
                auto isReadonly = classInfo->declaredFieldReadonly(name.getValue(), &declaring);
                if (!isReadonly || !*isReadonly || !declaring || redeclaredWritable(declaring, name.getValue()))
                {
                    continue;
                }

                auto entry = builder.getArrayAttr({mlir::TypeAttr::get(storageType), builder.getI32IntegerAttr(position),
                                                   builder.getBoolAttr(seenOutside(classInfo))});
                if (!llvm::is_contained(entries, entry))
                {
                    entries.push_back(entry);
                }
            }
        }

        if (!entries.empty())
        {
            theModule->setAttr(OWN_READONLY_FIELDS_ATTR_NAME, builder.getArrayAttr(entries));
        }

        // A subclass in another module that redeclares a field writable writes it in its own objects only. An
        // object of a class here that no code outside can name or extend is not one of those: a field readonly
        // where declared nearest to its class, and redeclared writable by no subclass of it here, is stable in
        // it, whoever may extend the base class it is declared in (TSLANG 249: `this.world` of a class here
        // extending an imported `RideBase`).
        llvm::SmallVector<mlir::Attribute> closedEntries;
        for (auto &classInfo : moduleClasses)
        {
            if (classInfo->isCppVTable || !classInfo->classType || classInfo->isValue || seenOutside(classInfo))
            {
                continue;
            }

            auto closedStorage = dyn_cast<mlir_ts::ClassStorageType>(classInfo->classType.getStorageType());
            if (!closedStorage)
            {
                continue;
            }

            auto depth = 0;
            for (auto base = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front(); base && depth < 64;
                 base = base->baseClasses.empty() ? ClassInfo::TypePtr() : base->baseClasses.front(), ++depth)
            {
                // a base no code outside extends either: its own entry says so already
                if (!seenOutside(base) || base->isCppVTable || !base->classType || base->isValue)
                {
                    continue;
                }

                auto baseStorage = dyn_cast<mlir_ts::ClassStorageType>(base->classType.getStorageType());
                if (!baseStorage)
                {
                    continue;
                }

                for (auto [position, field] : llvm::enumerate(baseStorage.getFields()))
                {
                    auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                    if (!name)
                    {
                        continue;
                    }

                    auto isReadonly = classInfo->declaredFieldReadonly(name.getValue());
                    if (!isReadonly || !*isReadonly || redeclaredWritable(classInfo.get(), name.getValue()))
                    {
                        continue;
                    }

                    auto entry = builder.getArrayAttr({mlir::TypeAttr::get(closedStorage), mlir::TypeAttr::get(baseStorage),
                                                       builder.getI32IntegerAttr(position)});
                    if (!llvm::is_contained(closedEntries, entry))
                    {
                        closedEntries.push_back(entry);
                    }
                }
            }
        }

        if (!closedEntries.empty())
        {
            theModule->setAttr(OWN_CLOSED_READONLY_FIELDS_ATTR_NAME, builder.getArrayAttr(closedEntries));
        }
    }

    void MLIRGenImpl::devirtualizeClosedMethods()
    {
        auto seenOutside = [](const ClassInfo::TypePtr &classInfo) {
            return classInfo->isExport || classInfo->isPublic || classInfo->isDeclaration || classInfo->isImport ||
                   classInfo->isDynamicImport || classInfo->isCppVTable;
        };

        llvm::StringSet<> candidates;
        llvm::StringSet<> kept;
        for (auto &classInfo : moduleClasses)
        {
            // the classes it extends, directly or not
            llvm::SmallVector<ClassInfo::TypePtr> ancestors;
            llvm::SmallPtrSet<ClassInfo *, 8> seen;
            llvm::SmallVector<ClassInfo::TypePtr> pending(classInfo->baseClasses.begin(), classInfo->baseClasses.end());
            while (!pending.empty())
            {
                auto base = pending.pop_back_val();
                if (base && seen.insert(base.get()).second)
                {
                    ancestors.push_back(base);
                    pending.append(base->baseClasses.begin(), base->baseClasses.end());
                }
            }

            auto outside = seenOutside(classInfo);
            for (auto &method : classInfo->methods)
            {
                if (method.isStatic)
                {
                    continue;
                }

                // an abstract method has no body to call
                if (outside || method.isAbstract)
                {
                    kept.insert(method.funcName);
                }
                else
                {
                    candidates.insert(method.funcName);
                }

                // a method of the same name in a base class, which this one overrides
                for (auto &ancestor : ancestors)
                {
                    for (auto &baseMethod : ancestor->methods)
                    {
                        if (!baseMethod.isStatic && baseMethod.name == method.name && baseMethod.funcName != method.funcName)
                        {
                            kept.insert(baseMethod.funcName);
                        }
                    }
                }
            }

            // a class seen from outside may be extended there, overriding any method it has
            if (outside)
            {
                for (auto &ancestor : ancestors)
                {
                    for (auto &baseMethod : ancestor->methods)
                    {
                        kept.insert(baseMethod.funcName);
                    }
                }
            }
        }

        llvm::SmallVector<mlir_ts::ThisVirtualSymbolRefOp> virtualRefs;
        theModule.walk([&](mlir_ts::ThisVirtualSymbolRefOp virtualRefOp) {
            auto symbol = virtualRefOp.getIdentifier();
            if (candidates.contains(symbol) && !kept.contains(symbol))
            {
                virtualRefs.push_back(virtualRefOp);
            }
        });

        for (auto virtualRefOp : virtualRefs)
        {
            mlir::OpBuilder refBuilder(virtualRefOp);
            auto directRefOp = refBuilder.create<mlir_ts::ThisSymbolRefOp>(
                virtualRefOp.getLoc(), virtualRefOp.getType(), virtualRefOp.getThisVal(), virtualRefOp.getIdentifierAttr());
            virtualRefOp.getResult().replaceAllUsesWith(directRefOp.getResult());
            auto vtable = virtualRefOp.getVtable();
            virtualRefOp.erase();
            if (auto *vtableOp = vtable.getDefiningOp(); vtableOp && vtableOp->use_empty() && mlir::isMemoryEffectFree(vtableOp))
            {
                vtableOp->erase();
            }
        }

        // a getter or setter no class overrides, the same: named by the op, as a @final one is. Only the one the op
        // calls counts - `a.v` where a subclass overrides the setter alone still reads through a's getter.
        llvm::SmallVector<mlir_ts::ThisIndirectAccessorOp> accessors;
        theModule.walk([&](mlir_ts::ThisIndirectAccessorOp accessorOp) { accessors.push_back(accessorOp); });

        for (auto accessorOp : accessors)
        {
            auto closedAccessor = [&](mlir::Value accessor) {
                auto refOp = accessor.getDefiningOp<mlir_ts::VirtualSymbolRefOp>();
                return refOp && candidates.contains(refOp.getIdentifier()) && !kept.contains(refOp.getIdentifier())
                           ? refOp.getIdentifierAttr()
                           : mlir::FlatSymbolRefAttr();
            };

            auto getter = closedAccessor(accessorOp.getGetAccessor());
            auto setter = closedAccessor(accessorOp.getSetAccessor());
            if ((accessorOp.getSetValue() && !setter) || (accessorOp.getNumResults() > 0 && !getter))
            {
                continue;
            }

            mlir::OpBuilder accessorBuilder(accessorOp);
            auto directOp = accessorBuilder.create<mlir_ts::ThisAccessorOp>(
                accessorOp.getLoc(), accessorOp->getResultTypes(), accessorOp.getThisVal(), getter, setter, accessorOp.getSetValue());
            directOp->setDiscardableAttrs(accessorOp->getDiscardableAttrDictionary());
            accessorOp->replaceAllUsesWith(directOp);

            llvm::SmallVector<mlir::Value> unused{accessorOp.getGetAccessor(), accessorOp.getSetAccessor()};
            accessorOp.erase();
            while (!unused.empty())
            {
                auto *unusedOp = unused.pop_back_val().getDefiningOp();
                if (unusedOp && mlir::isa<mlir_ts::VirtualSymbolRefOp, mlir_ts::UndefOp>(unusedOp) && unusedOp->use_empty())
                {
                    unused.append(unusedOp->operand_begin(), unusedOp->operand_end());
                    unusedOp->erase();
                }
            }
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenCodeGenInit(SourceFile module)
    {
        sourceFile = module;

        auto location = loc(module);
        if (compileOptions.generateDebugInfo)
        {
            auto isOptimized = false;

            MLIRDebugInfoHelper mdi(builder, debugScope);
            mdi.setFile(mainSourceFileName);
            location = mdi.getCompileUnit(location, "TypeScript Compiler", isOptimized);
        }

        // We create an empty MLIR module and codegen functions one at a time and
        // add them to the module.
        theModule = mlir::ModuleOp::create(location, mainSourceFileName);

        if (!compileOptions.moduleTargetTriple.empty())
        {
            theModule->setAttr(
                mlir::LLVM::LLVMDialect::getTargetTripleAttrName(), 
                builder.getStringAttr(compileOptions.moduleTargetTriple));

            // DataLayout for IndexType
            // TODO: seems u need to do it on LLVM level, as LLVMTypeHelper knows size of index
            auto indexSize = mlir::DataLayoutEntryAttr::get(builder.getIndexType(), builder.getI32IntegerAttr(compileOptions.sizeBits()));
            theModule->setAttr("dlti.dl_spec", mlir::DataLayoutSpecAttr::get(builder.getContext(), {indexSize}));

            // The layout lowering sizes with. LowerToLLVM reads this attribute to build its type
            // converter (pointer sizes, struct and union layout, alignment) and fails without it,
            // so it is required, not decoration; obj.cpp sets the TargetMachine's layout again only
            // after lowering. It also makes --emit=llvm output carry the triple's own layout rather
            // than LLVM's default 64-bit one. Derived from the triple via LLVM's own target
            // registry, using a default TargetOptions, so it matches what obj.cpp later sets for
            // every supported target. On an ABI-name-sensitive backend (ARM, Mips, PowerPC, RISCV)
            // obj.cpp additionally threads a `-target-abi` into TargetOptions, which could change the
            // layout there but not here: lowering's layout would then differ from codegen's. No
            // supported target is affected.
            //
            // --emit=llvm (dump.cpp:dumpLLVMIR) never calls lookupTarget itself, so this is the
            // only place on that path that validates the triple. A silently-swallowed failure
            // here would reproduce the exact bug this task fixes: IR naming a triple but carrying
            // the wrong (default) layout. So treat both failure modes as fatal, consistent with
            // obj.cpp's handling of the same lookup.
            std::string errorMessage;
            llvm::Triple targetTriple(compileOptions.moduleTargetTriple);
            auto *target = llvm::TargetRegistry::lookupTarget(targetTriple, errorMessage);
            if (!target)
            {
                emitError(location) << TSLANG_CODE(20689) << "unable to find target for triple '"
                    << compileOptions.moduleTargetTriple << "': " << errorMessage;
                return mlir::failure();
            }

            std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
                targetTriple, "generic", "", llvm::TargetOptions(), std::nullopt));
            if (!machine)
            {
                emitError(location) << TSLANG_CODE(20690) << "unable to create target machine for triple '"
                    << compileOptions.moduleTargetTriple << "'";
                return mlir::failure();
            }

            auto dataLayout = machine->createDataLayout();

            // MLIRGen sizes things with the arch's pointer width (TargetInfo/sizeBits) and lowering
            // with this layout. For ABI-by-environment triples (gnux32, gnuabin32, ilp32) the arch is
            // 64-bit but the ABI's pointers are 32-bit, so the two disagree and nothing downstream can
            // reconcile them. Treat that the same as the lookup failures above: fatal, and naming the
            // triple.
            if (dataLayout.getPointerSizeInBits(0) != static_cast<unsigned>(compileOptions.sizeBits()))
            {
                emitError(location) << TSLANG_CODE(20691) << "target triple '"
                    << compileOptions.moduleTargetTriple << "' has " << dataLayout.getPointerSizeInBits(0)
                    << "-bit pointers but a " << compileOptions.sizeBits()
                    << "-bit architecture; this ABI is not supported";
                return mlir::failure();
            }

            theModule->setAttr(
                mlir::LLVM::LLVMDialect::getDataLayoutAttrName(),
                builder.getStringAttr(dataLayout.getStringRepresentation()));
        }

        builder.setInsertionPointToStart(theModule.getBody());

        if (!compileOptions.importedOwnFacts.empty())
        {
            addImportedOwnObjectFacts(compileOptions.importedOwnFacts);
        }

        return mlir::success();
    }

    // The facts of the objects --own-facts names (SHARED_LIB_OWN_OBJECT_FACTS): a function's name
    // alone joins the imported no-drops ones; one with places goes to SHARED_LIB_OWN_DROP_FIELDS_ATTR_NAME.
    // A line whose slot type does not parse here gives that function no facts at all.
    void addImportedOwnNoDropsTo(mlir::OpBuilder &builder, mlir::ModuleOp theModule, StringRef factsText);
    void addImportedOwnObjectFactsTo(mlir::OpBuilder &builder, mlir::ModuleOp theModule, StringRef factsText);

    void MLIRGenImpl::addImportedOwnObjectFacts(StringRef factsText)
    {
        addImportedOwnObjectFactsTo(builder, theModule, factsText);
    }

    void MLIRGenImpl::addImportedOwnNoDrops(StringRef factsText)
    {
        addImportedOwnNoDropsTo(builder, theModule, factsText);
    }

    // (free of MLIRGenImpl: the driver also calls it on a module already generated - addImportedOwnFactsToModule)
    void addImportedOwnObjectFactsTo(mlir::OpBuilder &builder, mlir::ModuleOp theModule, StringRef factsText)
    {
        std::string noDrops;
        llvm::SmallVector<mlir::NamedAttribute> dropFields;
        llvm::SmallVector<mlir::Attribute> freshResults;
        llvm::SmallVector<mlir::NamedAttribute> resultPlaces;
        llvm::StringSet<> seen;
        llvm::StringSet<> localFresh;
        // `<position> <slot type>`, with the class of the field behind it when known (OWN_OBJECT_FACTS_PLACE_CLASS), or
        // null when it does not parse here
        auto placeOf = [&](StringRef part) -> mlir::Attribute {
            auto [placeText, classText] = part.rsplit(OWN_OBJECT_FACTS_PLACE_CLASS);
            auto [positionText, typeText] = placeText.split(' ');
            int64_t position;
            auto type = typeText.empty() ? mlir::Type() : mlir::parseType(typeText, builder.getContext());
            if (positionText.getAsInteger(10, position) || !type)
            {
                return {};
            }

            llvm::SmallVector<mlir::Attribute, 3> place{builder.getI64IntegerAttr(position), mlir::TypeAttr::get(type)};
            // (a class that does not parse is not known: any class's field then)
            if (auto fieldClass = classText.empty() ? mlir::Type() : mlir::parseType(classText, builder.getContext()))
            {
                place.push_back(mlir::TypeAttr::get(fieldClass));
            }

            return builder.getArrayAttr(place);
        };
        llvm::SmallVector<StringRef> lines;
        factsText.split(lines, '\n', -1, false);
        for (auto line : lines)
        {
            llvm::SmallVector<StringRef> parts;
            line.trim().split(parts, '\t', -1, false);
            // a function a module does not export (OWN_OBJECT_FACTS_LOCAL): kept apart, below every exported line
            if (parts.size() == 3 && parts[1] == OWN_OBJECT_FACTS_LOCAL && parts[2] == OWN_OBJECT_FACTS_FRESH_RESULT)
            {
                localFresh.insert(parts.front());
                continue;
            }

            if (parts.empty() || !seen.insert(parts.front()).second)
            {
                continue;
            }

            if (parts.size() > 1 && parts.back() == OWN_OBJECT_FACTS_FRESH_RESULT)
            {
                freshResults.push_back(builder.getStringAttr(parts.front()));
                parts.pop_back();
            }

            // the places its result is read through (OWN_OBJECT_FACTS_RESULT_PLACE), all or none
            llvm::SmallVector<mlir::Attribute> readThrough;
            auto placesParse = true;
            while (parts.size() > 1 && parts.back().starts_with(OWN_OBJECT_FACTS_RESULT_PLACE))
            {
                auto place = placeOf(parts.back().drop_front(StringRef(OWN_OBJECT_FACTS_RESULT_PLACE).size()));
                placesParse = placesParse && place;
                readThrough.insert(readThrough.begin(), place);
                parts.pop_back();
            }

            if (placesParse && !readThrough.empty())
            {
                resultPlaces.push_back(builder.getNamedAttr(parts.front(), builder.getArrayAttr(readThrough)));
            }

            if (parts.size() == 1)
            {
                noDrops += parts.front().str() + "\n";
                continue;
            }

            // it may destroy anything: only its fresh result, if any, is known
            if (parts.size() == 2 && parts.back() == OWN_OBJECT_FACTS_DROPS_ANY)
            {
                continue;
            }

            llvm::SmallVector<mlir::Attribute> places;
            for (auto part : llvm::drop_begin(parts))
            {
                auto place = placeOf(part);
                if (!place)
                {
                    places.clear();
                    break;
                }

                places.push_back(place);
            }

            if (!places.empty())
            {
                dropFields.push_back(builder.getNamedAttr(parts.front(), builder.getArrayAttr(places)));
            }
        }

        addImportedOwnNoDropsTo(builder, theModule, noDrops);
        if (!dropFields.empty())
        {
            theModule->setAttr(SHARED_LIB_OWN_DROP_FIELDS_ATTR_NAME, builder.getDictionaryAttr(dropFields));
        }

        if (!freshResults.empty())
        {
            theModule->setAttr(SHARED_LIB_OWN_FRESH_RESULTS_ATTR_NAME, builder.getArrayAttr(freshResults));
        }

        if (!resultPlaces.empty())
        {
            theModule->setAttr(SHARED_LIB_OWN_RESULT_PLACES_ATTR_NAME, builder.getDictionaryAttr(resultPlaces));
        }

        // (a name another module exports is that function's, whatever a module that does not export it says)
        llvm::SmallVector<StringRef> localNames;
        for (auto &entry : localFresh)
        {
            if (!seen.contains(entry.getKey()))
            {
                localNames.push_back(entry.getKey());
            }
        }

        llvm::sort(localNames);
        if (!localNames.empty())
        {
            llvm::SmallVector<mlir::Attribute> names;
            for (auto name : localNames)
            {
                names.push_back(builder.getStringAttr(name));
            }

            theModule->setAttr(SHARED_LIB_OWN_LOCAL_FRESH_RESULTS_ATTR_NAME, builder.getArrayAttr(names));
        }
    }

    // The module's exported declarations, as a global the passes can read (the ownership signature
    // pass looks for the names another module can see in it). It never reaches the binary: once the
    // module is LLVM IR, it is taken out and written beside the object or library (tslang's
    // librarydecls.cpp, TypeScript/LibraryDeclarations.h).
    mlir::LogicalResult MLIRGenImpl::createDeclarationExportGlobalVar(const GenContext &genContext)
    {
        if (!declExports.rdbuf()->in_avail() || !compileOptions.embedExportDeclarations)
        {
            return mlir::success();
        }

        // the library's classes have member tables (`<class>.members`): an importer checks their layout against
        // them when the library loads (mlirGenImportSharedLib)
        auto declText = std::string(MEMBERS_MARKER "\n");
        if (auto defaultExport = defaultExportByFile.find(canonicalFilePath(mainSourceFileName));
            defaultExport != defaultExportByFile.end())
        {
            declText += DEFAULT_EXPORT_MARKER + defaultExport->second + "\n";
        }

        if (auto exportEquals = exportEqualsByFile.find(canonicalFilePath(mainSourceFileName));
            exportEquals != exportEqualsByFile.end())
        {
            declText += EXPORT_EQUALS_MARKER + exportEquals->second + "\n";
        }

        declText += declExports.str();

        LLVM_DEBUG(llvm::dbgs() << "\n!! export declaration: \n" << declText << "\n";);

        auto typeWithInit = [&](mlir::Location location, const GenContext &genContext) {
            auto litValue = V(mlirGenStringValue(location, declText, true));
            return std::make_tuple(litValue.getType(), litValue, TypeProvided::No);            
        };

        auto loc = mlir::UnknownLoc::get(builder.getContext());

        VariableClass varClass = VariableType::Var;
        varClass.isExport = true;
        varClass.isPublic = true;

        std::string varName(SHARED_LIB_DECLARATIONS_2UNDERSCORE);
        varName.append("_");
        varName.append(moduleSymbolSuffix(mainSourceFileName));
        
        auto varNameRef = StringRef(varName).copy(stringAllocator);
        
        registerVariable(loc, varNameRef, true, varClass, typeWithInit, genContext);
        return success();
    }

    // Records which memory model this module was built under, so an importer can tell whether
    // objects arriving from it are managed the same way its own are. Emitted alongside the
    // declaration text and under the same condition: a module that exports no declarations
    // cannot be imported, so there is no boundary to mark.
    mlir::LogicalResult MLIRGenImpl::createMemoryModelExportGlobalVar(const GenContext &genContext)
    {
        if (!declExports.rdbuf()->in_avail() || !compileOptions.embedExportDeclarations)
        {
            return mlir::success();
        }

        auto modelName = std::string(memoryModelName(compileOptions.memoryModel));

        auto typeWithInit = [&](mlir::Location location, const GenContext &genContext) {
            auto litValue = V(mlirGenStringValue(location, modelName, true));
            return std::make_tuple(litValue.getType(), litValue, TypeProvided::No);
        };

        auto loc = mlir::UnknownLoc::get(builder.getContext());

        VariableClass varClass = VariableType::Var;
        varClass.isExport = true;
        varClass.isPublic = true;

        // the model is part of the symbol name, so reading it back is a symbol enumeration
        // rather than a data load
        std::string varName(SHARED_LIB_MEMORY_MODEL);
        varName.append(modelName);
        varName.append("_");
        varName.append(moduleSymbolSuffix(mainSourceFileName));

        auto varNameRef = StringRef(varName).copy(stringAllocator);

        registerVariable(loc, varNameRef, true, varClass, typeWithInit, genContext);

        return mlir::success();
    }

    // The names in a library's SHARED_LIB_OWN_FACTS text, one per line, added to the ones this
    // module already has from other libraries.
    void addImportedOwnNoDropsTo(mlir::OpBuilder &builder, mlir::ModuleOp theModule, StringRef factsText)
    {
        llvm::SmallVector<mlir::Attribute> names;
        llvm::StringSet<> seen;
        if (auto existing = theModule->getAttrOfType<mlir::ArrayAttr>(SHARED_LIB_OWN_NO_DROPS_ATTR_NAME))
        {
            for (auto name : existing.getAsRange<mlir::StringAttr>())
            {
                seen.insert(name.getValue());
                names.push_back(name);
            }
        }

        llvm::SmallVector<StringRef> lines;
        factsText.split(lines, '\n', -1, false);
        for (auto line : lines)
        {
            line = line.trim();
            if (!line.empty() && seen.insert(line).second)
            {
                names.push_back(builder.getStringAttr(line));
            }
        }

        if (!names.empty())
        {
            theModule->setAttr(SHARED_LIB_OWN_NO_DROPS_ATTR_NAME, builder.getArrayAttr(names));
        }
    }

    mlir::LogicalResult MLIRGenImpl::createGenericClassDeclarationExportGlobalVar(const GenContext &genContext)
    {
        if (!genericDeclExports.rdbuf()->in_avail() || !compileOptions.embedExportDeclarations)
        {
            return mlir::success();
        }

        auto declText = genericDeclExports.str();
        // the importer compiles their code from this text, and checks its reads as this file says (checksReads)
        if (auto checks = checkReadsOfFile(sourceFile))
        {
            declText = std::string("// @check-reads ") + (*checks ? "true" : "false") + "\n" + declText;
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! export generic class declaration: \n" << declText << "\n";);

        auto typeWithInit = [&](mlir::Location location, const GenContext &genContext) {
            auto litValue = V(mlirGenStringValue(location, declText, true));
            return std::make_tuple(litValue.getType(), litValue, TypeProvided::No);
        };

        auto loc = mlir::UnknownLoc::get(builder.getContext());

        VariableClass varClass = VariableType::Var;
        varClass.isExport = true;
        varClass.isPublic = true;

        // "generic" in the middle keeps the "__decls" prefix (so the existing
        // symbol.starts_with(SHARED_LIB_DECLARATIONS_2UNDERSCORE) enumeration in
        // mlirGenImportSharedLib still finds it) while staying distinguishable from the
        // regular per-file "__decls_<file>_<hash>" global, so that call site can tell the
        // two apart and parse each with the right file_d_ts flag.
        std::string varName(SHARED_LIB_DECLARATIONS_2UNDERSCORE);
        varName.append("_generic_");
        varName.append(moduleSymbolSuffix(mainSourceFileName));

        auto varNameRef = StringRef(varName).copy(stringAllocator);

        registerVariable(loc, varNameRef, true, varClass, typeWithInit, genContext);

        return mlir::success();
    }

    bool MLIRGenImpl::isCodeStatment(SyntaxKind kind)
    {
        static std::set<SyntaxKind> codeStatements {
            SyntaxKind::ExpressionStatement,
            SyntaxKind::IfStatement,
            SyntaxKind::ReturnStatement,
            SyntaxKind::LabeledStatement,
            SyntaxKind::DoStatement,
            SyntaxKind::WhileStatement,
            SyntaxKind::ForStatement,
            SyntaxKind::ForInStatement,
            SyntaxKind::ForOfStatement,
            SyntaxKind::ContinueStatement,
            SyntaxKind::BreakStatement,
            SyntaxKind::SwitchStatement,
            SyntaxKind::ThrowStatement,
            SyntaxKind::TryStatement,
            SyntaxKind::WithStatement,
            SyntaxKind::Block,
            SyntaxKind::DebuggerStatement
        };

        return codeStatements.find(kind) != codeStatements.end();    
    }

    // `class X extends T1(T2(B)) { }` is `const m = T1(T2(B)); class X extends m { }`: what a mixin is given is made once, before
    // the class. The base expression is read each time the class is, and the class made for `T2(B)` was made there too (#2329)
    void MLIRGenImpl::hoistNestedMixins(NodeArray<Statement> &statements)
    {
        auto nestedCallOf = [](Statement statement) -> ExpressionWithTypeArguments {
            if (statement != SyntaxKind::ClassDeclaration)
            {
                return undefined;
            }

            for (auto &clause : statement.as<ClassDeclaration>()->heritageClauses)
            {
                if (clause->token != SyntaxKind::ExtendsKeyword || clause->types.size() != 1)
                {
                    continue;
                }

                auto extending = clause->types.front();
                if (extending->expression == SyntaxKind::CallExpression
                    && llvm::any_of(extending->expression.as<CallExpression>()->arguments,
                                    [](auto argument) { return argument == SyntaxKind::CallExpression; }))
                {
                    return extending;
                }
            }

            return undefined;
        };

        if (llvm::none_of(statements, [&](auto statement) { return !!nestedCallOf(statement); }))
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Statement> hoisted;
        for (auto &statement : statements)
        {
            if (auto extending = nestedCallOf(statement))
            {
                auto call = extending->expression;
                auto placed = [&](auto node) {
                    node->pos = call->pos;
                    node->_end = call->_end;
                    return node;
                };
                auto name = stows(".mixin" + std::to_string((int)call->pos));
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(placed(nf.createVariableDeclaration(nf.createIdentifier(name), undefined, undefined, call)));
                hoisted.push_back(placed(nf.createVariableStatement(
                    undefined, placed(nf.createVariableDeclarationList(declarations, NodeFlags::Const)))));
                extending->expression = placed(nf.createIdentifier(name));
            }

            hoisted.push_back(statement);
        }

        statements = hoisted;
    }

    // An interface or a type alias is known in the whole file, whatever is written before it. Read in order, the values above
    // it were typed without it: the object of `const p = { x: 1 }; interface P { x: number }; f(p)` had integer fields for
    // its readers and `number` ones where it was made (#2318), and a callback's parameter had no type yet (#2323). They
    // are declared first; one that needs a value or a class (`typeof v`) fails here, says nothing,
    // and is declared in its turn.
    void MLIRGenImpl::hoistTypeDeclarations(NodeArray<Statement> statements, const GenContext &genContext)
    {
        SmallVector<Statement> late;
        auto anyValue = false;
        for (auto &statement : statements)
        {
            // (a file with its own dictionary class: an interface of an index signature is one only once the class is known)
            if (statement == SyntaxKind::ClassDeclaration && statement.as<ClassDeclaration>()->name
                && MLIRHelper::getName(statement.as<ClassDeclaration>()->name) == OBJECT_DICTIONARY_CLASS_NAME)
            {
                return;
            }

            if (statement != SyntaxKind::InterfaceDeclaration && statement != SyntaxKind::TypeAliasDeclaration)
            {
                anyValue = anyValue || statement == SyntaxKind::VariableStatement || statement == SyntaxKind::FunctionDeclaration
                           || statement == SyntaxKind::ClassDeclaration || isCodeStatment(statement);
                continue;
            }

            if (statement->processed)
            {
                continue;
            }

            auto asksForValue = false;
            ts::visitPreorder(statement, [&](Node node) {
                asksForValue = asksForValue || node == SyntaxKind::TypeQuery;
                return !asksForValue;
            });
            if (!asksForValue)
            {
                late.push_back(statement);
            }
        }

        // (one may name another below it: read in order, a value was made with the first known by half, its field of the
        // other's type left out)
        for (auto progress = true; progress && anyValue && !late.empty();)
        {
            progress = false;
            for (auto &statement : late)
            {
                if (statement->processed)
                {
                    continue;
                }

                std::vector<mlir::Diagnostic> said;
                auto insertionPointBefore = builder.saveInsertionPoint();
                auto declared = false;
                {
                    mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [&](mlir::Diagnostic &diag) {
                        said.push_back(std::move(diag));
                        return mlir::success();
                    });
                    declared = mlir::succeeded(mlirGen(statement, genContext));
                }

                if (!declared)
                {
                    builder.restoreInsertionPoint(insertionPointBefore);
                    continue;
                }

                for (auto &diag : said)
                {
                    builder.getContext()->getDiagEngine().emit(std::move(diag));
                }

                statement->processed = true;
                progress = true;
            }
        }
    }

    int MLIRGenImpl::processStatements(NodeArray<Statement> statements,
                          const GenContext &genContext,
                          bool isRoot,
                          bool skipCode)
    {
        clearState(statements);
        // (declared already, for a file it references)
        for (auto &statement : statements)
        {
            statement->processed = statement->processed || declaredForReferences.contains(statement.operator->());
        }

        hoistTypeDeclarations(statements, genContext);

        auto notResolved = 0;
        do
        {
            // main cycles
            auto noErrorLocation = true;
            mlir::Location errorLocation = mlir::UnknownLoc::get(builder.getContext());
            auto lastTimeNotResolved = notResolved;
            notResolved = 0;

            // clear previous errors
            genContext.postponedMessages->clear();
            for (auto &statement : statements)
            {
                if (statement->processed)
                {
                    continue;
                }

                if (isRoot && (isCodeStatment(statement) || statement == SyntaxKind::VariableStatement))
                {
                    continue;
                }

                if (skipCode && isCodeStatment(statement))
                {
                    continue;
                }

                // A statement that fails can leave the builder before an op it made and then erased (`a = new C()`
                // with C not an A: the next try inserted through that dangling position). Where it was before
                // the statement is still good.
                auto insertionPointBefore = builder.saveInsertionPoint();
                auto errorsBefore = errorCount(genContext.postponedMessages);
                if (failed(mlirGen(statement, genContext)))
                {
                    builder.restoreInsertionPoint(insertionPointBefore);
                    if (errorCount(genContext.postponedMessages) == errorsBefore)
                    {
                        emitError(loc(statement)) << TSLANG_CODE(20692) << "failed statement";
                    }

                    notResolved++;
                    if (noErrorLocation)
                    {
                        errorLocation = loc(statement);
                        noErrorLocation = false;
                    }

                    if (genContext.isStopped())
                    {
                        return notResolved;
                    }
                }
                else
                {
                    statement->processed = true;
                }
            }

            // the generic classes' instances that waited for a declaration of these. One left by the discovery is made again by the
            // module's pass, which says what is wrong with it
            auto unfinished = finishClassSpecializations(genContext);
            if (!genContext.allowPartialResolve)
            {
                notResolved += unfinished;
            }

            if (lastTimeNotResolved > 0 && lastTimeNotResolved == notResolved)
            {
                break;
            }

        } while (notResolved > 0);

        // clear states to be able to run second time
        clearState(statements);
        
        return notResolved;
    }

    // `var v = 1; ... var v = 2;` outside a function: the second declaration, an assignment to the first, which
    // the code runs (mlirGen(VariableDeclarationList) leaves it to the code)
    bool MLIRGenImpl::isRepeatedVarStatement(Statement statement)
    {
        if (statement != SyntaxKind::VariableStatement)
        {
            return false;
        }

        auto declarationList = statement.as<VariableStatement>()->declarationList;
        if ((declarationList->flags & (NodeFlags::Let | NodeFlags::Const | NodeFlags::Using | NodeFlags::Ambient)) != NodeFlags::None)
        {
            return false;
        }

        auto any = false;
        for (auto declaration : declarationList->declarations)
        {
            if (declaration->name != SyntaxKind::Identifier || !declaration->initializer)
            {
                continue;
            }

            auto found = moduleVarFirstDeclaration.find(concatFullNamespaceName(MLIRHelper::getName(declaration->name)));
            if (found != moduleVarFirstDeclaration.end() && found->second != declaration->pos.pos)
            {
                any = true;
            }
        }

        return any;
    }

    bool MLIRGenImpl::callsMainAtTopLevel(NodeArray<Statement> statements)
    {
        // a call written in the top-level code itself (`main();`, `main().then(...)`, `await main();`, `if (x)
        // main();`), not one in a function, a class or a namespace, which may never run
        // (a work list, not a recursion: a walk of every node recursed once per level of a long `a + b + c ...`, and
        // 600 of them overflowed the stack - tsc's binderBinaryExpressionStress)
        llvm::SmallVector<Node> work;
        for (auto statement : statements)
        {
            work.push_back(statement);
        }

        ts::FuncT<> pushNode = [&](Node child) -> Node {
            if (child)
            {
                work.push_back(child);
            }

            return undefined;
        };
        ts::ArrayFuncT<> pushArray = [&](NodeArray<Node> children) -> Node {
            for (auto child : children)
            {
                if (child)
                {
                    work.push_back(child);
                }
            }

            return undefined;
        };

        while (!work.empty())
        {
            auto node = work.pop_back_val();
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::ClassExpression:
            case SyntaxKind::ModuleDeclaration:
            case SyntaxKind::InterfaceDeclaration:
            case SyntaxKind::TypeAliasDeclaration:
                continue;
            default:
                break;
            }

            if (node == SyntaxKind::CallExpression)
            {
                auto callee = node.as<CallExpression>()->expression;
                if (callee == SyntaxKind::Identifier && MLIRHelper::getName(callee.as<Identifier>()) == MAIN_ENTRY_NAME)
                {
                    return true;
                }
            }

            ts::forEachChild(node, pushNode, pushArray);
        }

        return false;
    }

    bool MLIRGenImpl::hasGlobalCode(NodeArray<Statement> statements) {
        // `var v = 1; var v = 2;`: the second is an assignment to the first, which has to run somewhere - the
        // module's code (see mlirGen(VariableDeclarationList))
        llvm::StringSet<> varNames;
        for (auto &statement : statements)
        {
            if (isCodeStatment(statement))
            {
                return true;
            }

            if (statement == SyntaxKind::VariableStatement)
            {
                auto declarationList = statement.as<VariableStatement>()->declarationList;
                auto isVar = (declarationList->flags & (NodeFlags::Let | NodeFlags::Const | NodeFlags::Using | NodeFlags::Ambient)) == NodeFlags::None;
                for (auto declaration : declarationList->declarations)
                {
                    if (!isVar || declaration->name != SyntaxKind::Identifier)
                    {
                        continue;
                    }

                    auto name = MLIRHelper::getName(declaration->name);
                    if (!varNames.insert(name).second && declaration->initializer)
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    // Whether anything at the root runs when the program starts - code, or a variable whose
    // initializer does. Deliberately a wider question than hasGlobalCode: that one asks only
    // whether an entry function has to be built to hold statements held back from the module
    // level, and answering it "yes" for variables moves them out of the module scope where the
    // file's own functions have to be able to see them.
    bool MLIRGenImpl::hasGlobalInitialization(NodeArray<Statement> statements) {
        for (auto &statement : statements)
        {
            if (isCodeStatment(statement) || statement == SyntaxKind::VariableStatement)
            {
                return true;
            }
        }

        return false;
    }

    void MLIRGenImpl::addGlobalConstructor(mlir::Location location, StringRef funcName, bool afterGlobals,
                                           std::optional<int64_t> reservedPriority)
    {
        mlir::OpBuilder::InsertionGuard insertGuard(builder);
        MLIRCodeLogicHelper mclh(builder, location, compileOptions);

        // after the globals declared before it, which the lowering gives their initializers in this order
        if (afterGlobals)
        {
            // ...and after the ones of this kind before it
            mlir::Operation *lastGlobal = nullptr;
            for (auto &op : *theModule.getBody())
            {
                if (isa<mlir_ts::GlobalOp>(&op)
                    || (isa<mlir_ts::GlobalConstructorOp>(&op) && op.hasAttr(AFTER_GLOBALS_ATTR_NAME)))
                {
                    lastGlobal = &op;
                }
            }

            if (lastGlobal)
            {
                builder.setInsertionPointAfter(lastGlobal);
            }
            else
            {
                builder.setInsertionPointToStart(theModule.getBody());
            }

            auto ctorOp = builder.create<mlir_ts::GlobalConstructorOp>(
                location, mlir::FlatSymbolRefAttr::get(builder.getContext(), funcName),
                builder.getIndexAttr(LAST_GLOBAL_CONSTRUCTOR_PRIORITY));
            ctorOp->setAttr(AFTER_GLOBALS_ATTR_NAME, builder.getUnitAttr());
            return;
        }

        builder.setInsertionPointToStart(theModule.getBody());
        mclh.seekLastOp<mlir_ts::GlobalConstructorOp>(theModule.getBody());

        // each one after every one before it: LLVM leaves the order of equal priorities undefined,
        // and a global's initializer may read one made before it (#446)
        auto priority = reservedPriority ? *reservedPriority : reserveGlobalConstructorPriority();

        builder.create<mlir_ts::GlobalConstructorOp>(
            location, mlir::FlatSymbolRefAttr::get(builder.getContext(), funcName), builder.getIndexAttr(priority));
    }

    // The next global constructor's priority in the module being made: above every constructor made already and every
    // priority a global was given (GLOBAL_CONSTRUCTOR_PRIORITY_ATTR_NAME). A global of the module takes one when it is
    // made, in the order of the source, so a class's static constructor runs after the initializers of the globals
    // before it, as in TypeScript - the lowering made a global's own constructor after every one MLIRGen made: `const
    // x = f(); class C { static y = x; }` gave C.y null (TSLANG 191).
    int64_t MLIRGenImpl::reserveGlobalConstructorPriority()
    {
        auto *module = theModule.getOperation();
        auto next = nextGlobalConstructorPriority.find(module);
        if (next == nextGlobalConstructorPriority.end())
        {
            int64_t priority = LAST_GLOBAL_CONSTRUCTOR_PRIORITY;
            for (auto existing : theModule.getBody()->getOps<mlir_ts::GlobalConstructorOp>())
            {
                priority = std::max<int64_t>(priority, existing.getPriority().getSExtValue() + 1);
            }

            for (auto globalOp : theModule.getBody()->getOps<mlir_ts::GlobalOp>())
            {
                if (auto reserved = globalOp->getAttrOfType<mlir::IntegerAttr>(GLOBAL_CONSTRUCTOR_PRIORITY_ATTR_NAME))
                {
                    priority = std::max<int64_t>(priority, reserved.getInt() + 1);
                }
            }

            next = nextGlobalConstructorPriority.insert({module, priority}).first;
        }

        return next->second++;
    }

    // `const base = f(); class K { static x = base; }`: a class's static fields and blocks run where it is written. Run from
    // global constructors, before the file's own code, `base` was not made yet: K.x was null (#2301)
    void MLIRGenImpl::runStaticConstructorsHere(Statement statement)
    {
        auto found = staticConstructorsOfClass.find(statement.operator->());
        if (found == staticConstructorsOfClass.end())
        {
            return;
        }

        // (in the order they would run)
        SmallVector<mlir_ts::GlobalConstructorOp> constructorOps;
        for (auto existing : theModule.getBody()->getOps<mlir_ts::GlobalConstructorOp>())
        {
            if (llvm::is_contained(found->second, existing.getGlobalName()))
            {
                constructorOps.push_back(existing);
            }
        }

        llvm::stable_sort(constructorOps, [](mlir_ts::GlobalConstructorOp left, mlir_ts::GlobalConstructorOp right) {
            return left.getPriority().getSExtValue() < right.getPriority().getSExtValue();
        });

        for (auto constructorOp : constructorOps)
        {
            if (auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(constructorOp.getGlobalName()))
            {
                constructorOp.erase();
                builder.create<mlir_ts::CallOp>(loc(statement), funcOp, mlir::ValueRange{});
            }
        }
    }

    static constexpr const char *GENERIC_CLASS_PLACE_ATTR_NAME = "generic_class_place";

    void MLIRGenImpl::markGenericClassPlace(Statement statement)
    {
        auto place = builder.create<mlir_ts::UndefOp>(loc(statement), getUndefinedType());
        place->setAttr(GENERIC_CLASS_PLACE_ATTR_NAME, builder.getI64IntegerAttr(genericClassPlaces.size()));
        genericClassPlaces.push_back(statement);
    }

    void MLIRGenImpl::runGenericStaticConstructors()
    {
        if (genericClassPlaces.empty())
        {
            return;
        }

        SmallVector<mlir_ts::UndefOp> places;
        theModule.walk([&](mlir_ts::UndefOp place) {
            if (place->hasAttr(GENERIC_CLASS_PLACE_ATTR_NAME))
            {
                places.push_back(place);
            }
        });

        mlir::OpBuilder::InsertionGuard insertGuard(builder);
        for (auto place : places)
        {
            builder.setInsertionPoint(place);
            runStaticConstructorsHere(genericClassPlaces[place->getAttrOfType<mlir::IntegerAttr>(GENERIC_CLASS_PLACE_ATTR_NAME).getInt()]);
            place.erase();
        }
    }

    // The statements of the file's own code, or of a namespace in it, in the order of the source: the variables are made where
    // they are written, and what a namespace runs is run where it is
    mlir::LogicalResult MLIRGenImpl::generateStatementsInOrder(NodeArray<Statement> statements, const GenContext &rootGenContext, bool ofNamespace)
    {
        // (a namespace's function runs where the namespace is, after the file's code before it)
        auto anyCodeBefore = ofNamespace;
        for (auto statement : statements)
        {
            auto isVariableStatement = statement == SyntaxKind::VariableStatement;
            if (statement == SyntaxKind::ModuleDeclaration)
            {
                anyCodeBefore |= callNamespaceCode(statement.as<ModuleDeclaration>());
            }

            // (a namespace that is not run here reads nothing of the file's, runsInFileOrder: no class is made for it before)
            if (statement == SyntaxKind::ClassDeclaration && anyCodeBefore)
            {
                if (!statement.as<ClassDeclaration>()->typeParameters.empty())
                {
                    markGenericClassPlace(statement);
                }

                runStaticConstructorsHere(statement);
            }

            if (isCodeStatment(statement) || isVariableStatement)
            {
                anyCodeBefore = true;
                auto wasConst = isVariableStatement && (statement.as<VariableStatement>()->declarationList->flags &
                                                        NodeFlags::Const) == NodeFlags::Const;
                if (isVariableStatement)
                {
                    // patch VariableStatement
                    auto variableStatement = statement.as<VariableStatement>();
                    variableStatement->declarationList->flags &= ~NodeFlags::Let;
                    auto hasArrowDeclaration = llvm::any_of(
                        variableStatement->declarationList->declarations, 
                        [](auto decl) {
                            return decl->initializer == SyntaxKind::ArrowFunction ||
                                   decl->initializer == SyntaxKind::FunctionExpression;
                        });
                    if (!hasArrowDeclaration)
                    {
                        variableStatement->declarationList->flags &= ~NodeFlags::Const;
                    }
                }

                GenContext statementGenContext(rootGenContext);
                statementGenContext.rootFunctionConst =
                    isVariableStatement
                    && (statement.as<VariableStatement>()->declarationList->flags & NodeFlags::Const) == NodeFlags::Const;
                statementGenContext.rootStatementWasConst = wasConst;
                auto errorsBefore = errorCount(statementGenContext.postponedMessages);
                if (failed(mlirGen(statement, statementGenContext)))
                {
                    if (errorCount(statementGenContext.postponedMessages) == errorsBefore)
                    {
                        emitError(loc(statement)) << TSLANG_CODE(20692) << "failed statement";
                    }

                    return mlir::failure();
                }
            }

        }

        return mlir::success();
    }

    // Does a namespace of a file with code of its own run anything that may read or write what the file's code made before it?
    // (a constant, `namespace A { export const max = 5; }`, is made before all of it, as ever)
    bool MLIRGenImpl::runsInFileOrder(NodeArray<Statement> statements)
    {
        if (hasGlobalCode(statements))
        {
            return true;
        }

        auto reads = false;
        auto readsIn = [&](Expression initializer) {
            initializer = initializer ? stripParentheses(initializer) : Expression();
            if (!initializer || initializer == SyntaxKind::ArrowFunction || initializer == SyntaxKind::FunctionExpression)
            {
                return;
            }

            visitPreorder(initializer, [&](Node node) {
                reads |= node == SyntaxKind::CallExpression || node == SyntaxKind::NewExpression
                    || (node == SyntaxKind::Identifier && fileCodeVariables.contains(MLIRHelper::getName(node.as<Identifier>())));
                // (a function in it does not run here)
                return !reads && node != SyntaxKind::ArrowFunction && node != SyntaxKind::FunctionExpression;
            });
        };
        for (auto statement : statements)
        {
            if (hasModifier(statement, SyntaxKind::DeclareKeyword))
            {
                continue;
            }

            // (the static fields of a class are made where it is, #2960)
            if (statement == SyntaxKind::ClassDeclaration)
            {
                for (auto member : statement.as<ClassDeclaration>()->members)
                {
                    reads |= member == SyntaxKind::ClassStaticBlockDeclaration;
                    if (member == SyntaxKind::PropertyDeclaration && hasModifier(member, SyntaxKind::StaticKeyword))
                    {
                        readsIn(member.as<PropertyDeclaration>()->initializer);
                    }
                }
            }

            if (statement != SyntaxKind::VariableStatement)
            {
                continue;
            }

            for (auto declaration : statement.as<VariableStatement>()->declarationList->declarations)
            {
                readsIn(declaration->initializer);
            }
        }

        return reads;
    }

    bool MLIRGenImpl::runsInOrder(ModuleDeclaration moduleDeclarationAST)
    {
        auto body = moduleDeclarationAST->body;
        if (body && body == SyntaxKind::ModuleDeclaration)
        {
            return runsInOrder(body.as<ModuleDeclaration>());
        }

        return namespacesInOrder.contains(moduleDeclarationAST.operator->());
    }

    // `const t = [1]; namespace A { t.push(2); } print(t.length);`: the code of a namespace of the file that runs code of its own
    // is a function, which that code calls where the namespace is. Run from a global constructor, before the file's code, it read
    // `t` before it was made (#2948)
    mlir::LogicalResult MLIRGenImpl::generateNamespacesInOrder(NodeArray<Statement> statements, const GenContext &genContext)
    {
        for (auto statement : statements)
        {
            if (statement != SyntaxKind::ModuleDeclaration)
            {
                continue;
            }

            auto moduleDeclaration = statement.as<ModuleDeclaration>();
            MLIRNamespaceGuard nsGuard(currentNamespace);
            while (moduleDeclaration->body && moduleDeclaration->name != SyntaxKind::StringLiteral)
            {
                registerNamespace(MLIRHelper::getName(moduleDeclaration->name, stringAllocator));
                if (moduleDeclaration->body != SyntaxKind::ModuleDeclaration)
                {
                    break;
                }

                moduleDeclaration = moduleDeclaration->body.as<ModuleDeclaration>();
            }

            if (!moduleDeclaration->body || moduleDeclaration->body != SyntaxKind::ModuleBlock
                || moduleDeclaration->name == SyntaxKind::StringLiteral)
            {
                continue;
            }

            auto inner = moduleDeclaration->body.as<ModuleBlock>()->statements;
            EXIT_IF_FAILED(generateNamespacesInOrder(inner, genContext))
            auto found = namespacesInOrder.find(moduleDeclaration.operator->());
            if (found == namespacesInOrder.end())
            {
                continue;
            }

            mlir::OpBuilder::InsertionGuard insertGuard(builder);
            auto location = loc(moduleDeclaration);
            auto name = MLIRHelper::getAnonymousName(location, ".init", "");
            auto fullName = getFullNamespaceName(name);
            if (mlir::failed(mlirGenFunctionBody(location, name, fullName, getFunctionType({}, {}, false),
                [&](mlir::Location location, const GenContext &genContext) {
                    GenContext rootGenContext(genContext);
                    rootGenContext.rootStatementsFuncOp = genContext.funcOp;
                    return generateStatementsInOrder(inner, rootGenContext, /*ofNamespace*/ true);
                }, genContext, 0, true)))
            {
                return mlir::failure();
            }

            found->second = fullName.str();
        }

        return mlir::success();
    }

    // what generateNamespacesInOrder made for the namespace, and for those in one that has nothing to run itself
    bool MLIRGenImpl::callNamespaceCode(ModuleDeclaration moduleDeclarationAST)
    {
        auto body = moduleDeclarationAST->body;
        if (!body)
        {
            return false;
        }

        if (body == SyntaxKind::ModuleDeclaration)
        {
            return callNamespaceCode(body.as<ModuleDeclaration>());
        }

        auto found = namespacesInOrder.find(moduleDeclarationAST.operator->());
        if (found != namespacesInOrder.end())
        {
            if (auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(found->second))
            {
                builder.create<mlir_ts::CallOp>(loc(moduleDeclarationAST), funcOp, mlir::ValueRange{});
            }

            return true;
        }

        auto any = false;
        if (body == SyntaxKind::ModuleBlock)
        {
            for (auto statement : body.as<ModuleBlock>()->statements)
            {
                if (statement == SyntaxKind::ModuleDeclaration)
                {
                    any |= callNamespaceCode(statement.as<ModuleDeclaration>());
                }
            }
        }

        return any;
    }

    mlir::LogicalResult MLIRGenImpl::generateGlobalEntryCode(mlir::Location location, NodeArray<Statement> statements,
                          bool hasDeferredStatements, const GenContext &genContext)
    {
        // create function
        //auto name = MLIRHelper::getAnonymousName(location, ".main", "");
        auto useGlobalCtor = false;
        std::string name = MAIN_ENTRY_NAME;
        // (`main` whatever the file is: what starts the program calls it)
        auto fullGlobalFuncName = StringRef(name).copy(stringAllocator);

        // A library - a module linked beside the program, or one the JIT cache compiles for an
        // import - runs its top level from a global constructor: a `main` of its own was a second
        // one at link time (#447).
        if (!compileOptions.generateEntryPoint && hasDeferredStatements && !lookupModuleSymbol(fullGlobalFuncName))
        {
            name = MLIRHelper::getAnonymousName(location, "." MAIN_ENTRY_NAME, "");
            fullGlobalFuncName = getFullNamespaceName(name);
            useGlobalCtor = true;
        }
        else if (lookupModuleSymbol(fullGlobalFuncName))
        {
            // a user-written `main` already is the entry point, so with nothing deferred to run
            // ahead of it there is nothing left to generate
            if (!hasDeferredStatements)
            {
                return mlir::success();
            }

            // create global ctor
            name = MLIRHelper::getAnonymousName(location, "." MAIN_ENTRY_NAME, "");
            fullGlobalFuncName = getFullNamespaceName(name);
            useGlobalCtor = true;
        }

        mlir::OpBuilder::InsertionGuard insertGuard(builder);

        EXIT_IF_FAILED(generateNamespacesInOrder(statements, genContext))

        // create global construct
        auto funcType = getFunctionType({}, {}, false);

        if (mlir::failed(mlirGenFunctionBody(location, name, fullGlobalFuncName, funcType,
            [&](mlir::Location location, const GenContext &genContext) {
                // nothing was held back from the module level, so this is an empty entry point
                // that exists only to be the program's entry (see the call site)
                if (!hasDeferredStatements)
                {
                    return mlir::success();
                }

                // the root's own statements: its variables are still the module's to export
                GenContext rootGenContext(genContext);
                rootGenContext.rootStatementsFuncOp = genContext.funcOp;

                // `using r = new Res();` of the file's own code: disposed at its end (#2321)
                SmallVector<ts::VariableDeclarationDOM::TypePtr> rootUsingVars;
                rootGenContext.usingVars = &rootUsingVars;

                EXIT_IF_FAILED(generateStatementsInOrder(statements, rootGenContext))
                return mlirGenDisposable(location, DisposeDepth::CurrentScope, {}, &rootGenContext);
            }, genContext, 0, true)))
        {
            return mlir::failure();
        }

        if (useGlobalCtor)
        {
            addGlobalConstructor(location, fullGlobalFuncName);
        }
        
        return mlir::success();
    }

    // An imported module's top-level statements - `print("module init")` beside its exports - run
    // when the program starts, from a global constructor of their own, after the module's variables
    // are initialized. They were generated at the importer's module level, outside any function,
    // which LLVM rejected ("Global is referenced by parentless instruction", #447).
    // The code is cut where a namespace in it reserved the priority of the code before it (NamespaceCodeContainer,
    // #1193): each part is a function of its own, run by a constructor with that priority; the last part takes the
    // next priority.
    mlir::LogicalResult MLIRGenImpl::generateModuleInitCode(mlir::Location location, NodeArray<Statement> statements,
                          const GenContext &genContext)
    {
        mlir::OpBuilder::InsertionGuard insertGuard(builder);

        auto name = MLIRHelper::getAnonymousName(location, ".init", "");
        auto fullName = getFullNamespaceName(name);
        // generated already: a namespace runs its code before its declarations are tried again (mlirGenNamespace)
        if (lookupModuleSymbol(fullName))
        {
            return mlir::success();
        }

        auto isCode = [&](Statement statement) { return isCodeStatment(statement) || isRepeatedVarStatement(statement); };
        auto *module = theModule.getOperation();
        auto funcType = getFunctionType({}, {}, false);
        auto generatePart = [&](size_t begin, size_t end, mlir::Location partLocation, StringRef partName,
                                std::optional<int64_t> priority) {
            auto partFullName = getFullNamespaceName(partName);
            if (mlir::failed(mlirGenFunctionBody(partLocation, partName, partFullName, funcType,
                [&](mlir::Location location, const GenContext &genContext) {
                    for (auto index = begin; index < end; index++)
                    {
                        auto statement = statements[index];
                        if (isCode(statement) && failed(mlirGen(statement, genContext)))
                        {
                            emitError(loc(statement)) << TSLANG_CODE(20692) << "failed statement";
                            return mlir::failure();
                        }
                    }

                    return mlir::success();
                }, genContext, 0, true)))
            {
                return mlir::failure();
            }

            addGlobalConstructor(partLocation, partFullName, false, priority);
            return mlir::success();
        };

        // the parts before the namespaces that cut the code; the first keeps the name of the whole
        size_t begin = 0;
        auto first = true;
        auto lastPriority = std::numeric_limits<int64_t>::min();
        for (size_t index = 0; index < statements.size(); index++)
        {
            auto statement = statements[index];
            if (statement != SyntaxKind::ModuleDeclaration && statement != SyntaxKind::VariableStatement)
            {
                continue;
            }

            auto found = namespaceCodeBeforePriority.find((void *)statement.operator->());
            if (found == namespaceCodeBeforePriority.end() || found->second.first != module)
            {
                continue;
            }

            auto anyCode = llvm::any_of(llvm::seq(begin, index), [&](size_t at) { return isCode(statements[at]); });
            // (a variable that was tried again is made later than those after it: the code is not cut at them, to keep its order)
            if (statement == SyntaxKind::VariableStatement && (!anyCode || found->second.second < lastPriority))
            {
                continue;
            }

            lastPriority = std::max(lastPriority, found->second.second);
            if (first || anyCode)
            {
                auto partLocation = first ? location : loc(statements[begin]);
                auto partName = first ? name : MLIRHelper::getAnonymousName(partLocation, ".init", "");
                EXIT_IF_FAILED(generatePart(begin, index, partLocation, partName, found->second.second))
                first = false;
            }

            // (a repeated `var` is code)
            begin = statement == SyntaxKind::VariableStatement ? index : index + 1;
        }

        // the rest, after every namespace in it
        auto partLocation = first || begin >= statements.size() ? location : loc(statements[begin]);
        auto partName = first ? name : MLIRHelper::getAnonymousName(partLocation, ".init", "");
        if (!first && !llvm::any_of(llvm::seq(begin, statements.size()), [&](size_t at) { return isCode(statements[at]); }))
        {
            return mlir::success();
        }

        return generatePart(begin, statements.size(), partLocation, partName, std::nullopt);
    }

    mlir::LogicalResult MLIRGenImpl::outputDiagnostics(mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> &postponedMessages,
                                          int notResolved)
    {
        // print errors, or hand them to the importer of this file
        if (notResolved && importDiagnostics)
        {
            for (auto &diag : postponedMessages)
            {
                importDiagnostics->push_back(std::move(diag));
            }
        }
        else if (notResolved)
        {
            // (the reason first, when a function tried again lost it: sharedElementsRefusal)
            if (sharedElementsRefusal && llvm::none_of(postponedMessages, [&](auto &diag) {
                    return StringRef(diag->str()).contains(sharedElementsRefusal->second);
                }))
            {
                auto reason = std::make_unique<mlir::Diagnostic>(sharedElementsRefusal->first, mlir::DiagnosticSeverity::Error);
                *reason << sharedElementsRefusal->second;
                postponedMessages.insert(postponedMessages.begin(), std::move(reason));
            }

            printDiagnostics(sourceMgrHandler, postponedMessages, compileOptions.disableWarnings);
        }

        postponedMessages.clear();

        // we return error when we can't generate code
        if (notResolved)
        {
            return mlir::failure();
        }

        return mlir::success();
    }

    // Cheap dry runs phase 2 B: the modules the JIT cache compiled that the program imports are declared once, for
    // real, before the discovery pass. Discovery resolved against declarations of its own made of the same text, which
    // the real pass then made again: a third of an edit's MLIR generation. What they declare is in the compile's maps
    // and the globals in this file's scope (mlirGenSourceFile), seen by both passes, and each pass skips the import as
    // one emitted already (predeclaredFiles). An import with no declarations to read is left to the passes.
    mlir::LogicalResult MLIRGenImpl::predeclareCachedImports(SourceFile module, const std::vector<SourceFile> &includeFiles)
    {
        if ((compileOptions.isJit && !compileOptions.jitCache) || compileOptions.moduleDeclarations.empty())
        {
            return mlir::success();
        }

        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &diag) {
            postponedMessages.emplace_back(new mlir::Diagnostic(std::move(diag)));
        });

        // the generic classes instantiated here: their types alone (predeclaringCachedImports)
        MLIRValueGuard<bool> predeclaringGuard(predeclaringCachedImports);
        predeclaringCachedImports = true;

        // what the real pass declares them in: its stage, and its exports put back (mlirCodeGenModule starts its own)
        MLIRValueGuard<Stages> stageGuard(stage);
        stage = Stages::SourceGeneration;
        auto savedDeclExports = declExports.str();
        auto savedGenericDeclExports = genericDeclExports.str();
        auto savedExportedTypes = exportedTypes;
        auto savedExportCheckedDependenciesTypes = exportCheckedDependenciesTypes;
        auto restoreExports = llvm::make_scope_exit([&]() {
            declExports.str("");
            declExports.clear();
            declExports << savedDeclExports;
            genericDeclExports.str("");
            genericDeclExports.clear();
            genericDeclExports << savedGenericDeclExports;
            exportedTypes = savedExportedTypes;
            exportCheckedDependenciesTypes = savedExportCheckedDependenciesTypes;
        });

        GenContext genContext{};
        genContext.rootContext = &genContext;
        genContext.postponedMessages = &postponedMessages;

        // as mlirGen(ImportDeclaration) and mlirGenInclude find it, up to reading its declarations
        struct CachedImport
        {
            mlir::Location location;
            std::string canonicalPath;
        };
        SmallVector<CachedImport> cachedImports;
        for (auto statement : module->statements)
        {
            if (statement != SyntaxKind::ImportDeclaration)
            {
                continue;
            }

            auto importDeclaration = statement.as<ImportDeclaration>();
            if (!importDeclaration->moduleSpecifier || importDeclaration->moduleSpecifier != SyntaxKind::StringLiteral)
            {
                continue;
            }

            auto specifier = convertWideToUTF8(importDeclaration->moduleSpecifier.as<ts::StringLiteral>()->text);
            if (isAmbientModuleImport(specifier) || existsImportAt(importLibraryPath(specifier)))
            {
                continue;
            }

            auto fullPath = includeFilePath(specifier);
            auto canonicalPath = canonicalFilePath(fullPath);
            if (emittedFiles.contains(canonicalPath) || filesInProgress.contains(canonicalPath)
                || !compileOptions.moduleDeclarations.count(canonicalPath))
            {
                continue;
            }

            auto suffix = moduleSymbolSuffix(fullPath);
            auto declSymbol = std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_") + suffix;
            auto genericDeclSymbol = std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_generic_") + suffix;
            auto location = loc(importDeclaration);
            if (emittedFiles.contains(declSymbol) || emittedFiles.contains(genericDeclSymbol)
                || libraryHoldingModule(location, fullPath, {declSymbol, genericDeclSymbol}))
            {
                continue;
            }

            // `import x from "m"` and `import * as m from "m"`: one module, declared once
            if (llvm::any_of(cachedImports, [&](auto &cached) { return cached.canonicalPath == canonicalPath; }))
            {
                continue;
            }

            cachedImports.push_back({location, canonicalPath});
        }

        if (cachedImports.empty())
        {
            return mlir::success();
        }

        SmallVector<std::string> canonicalPaths;
        for (auto &cached : cachedImports)
        {
            canonicalPaths.push_back(cached.canonicalPath);
        }

        llvm::StringSet<> emittedBefore;
        for (auto &key : emittedFiles)
        {
            emittedBefore.insert(key.getKey());
        }

        // what the program references first (the default library's declarations among them): the imports'
        // declarations name what those declare. Generated as the real pass generates them (mlirCodeGenModule), which
        // then skips them, and so does discovery.
        for (auto includeFile : includeFiles)
        {
            if (emittedFiles.contains(fileKey(includeFile)))
            {
                continue;
            }

            SourceFileScope sourceFileScope(*this, includeFile);
            MLIRValueGuard<SourceFile> referencingGuard(referencingFile, module);
            if (failed(mlirGenRecordedInclude(includeFile, genContext)))
            {
                printDiagnostics(sourceMgrHandler, postponedMessages, compileOptions.disableWarnings);
                return mlir::failure();
            }

            emittedFiles.insert(fileKey(includeFile));
        }

        // after those: a file of theirs a module references too is not loaded again
        findReachedDeclarations(module, includeFiles, canonicalPaths);
        auto forgetReached = llvm::make_scope_exit([&]() {
            reachedDeclarations.reset();
            parsedDeclarationTexts.clear();
            predeclaredReferences.clear();
        });

        for (auto &[location, canonicalPath] : cachedImports)
        {
            auto declared = mlirGenIncludeDeclarations(location, canonicalPath, genContext);
            if (declared && mlir::failed(*declared))
            {
                printDiagnostics(sourceMgrHandler, postponedMessages, compileOptions.disableWarnings);
                return mlir::failure();
            }
        }

        // their warnings, as the real pass would print them
        printDiagnostics(sourceMgrHandler, postponedMessages, compileOptions.disableWarnings);

        for (auto &key : emittedFiles)
        {
            if (!emittedBefore.contains(key.getKey()))
            {
                predeclaredFiles.insert(key.getKey());
            }
        }

        return mlir::success();
    }

    // Of the modules predeclareCachedImports declares from the JIT cache, the declarations the program can reach by
    // name: the identifiers of the files generated as source with it (the program, the files it and the modules
    // reference) and the modules' default exports name statements of their declarations, whose own identifiers name
    // more. A function or global never named is left out: no code of the program can call or read it. So is a class
    // whose name, and every name its `extends`/`implements` has, are never reached: an object of it can reach the
    // program only as one of those (cast from `any` to an interface needs the class's vtable for it, made where the
    // class is declared). Any other statement (an interface, an enum, a type alias, a generic's text) is declared
    // whatever it names, and does not reach its own name by being declared (docs/compile-time-work.md section 9).
    // All of them are when another way in could name what is left out: an import declared otherwise (from source,
    // which names what it likes), a re-export, `require`, a name given as a string, a namespace import used other than
    // as `ns.name`, or TSLANG_JIT_DECLS_ALL=1.
    void MLIRGenImpl::findReachedDeclarations(SourceFile module, const std::vector<SourceFile> &includeFiles,
                                              ArrayRef<std::string> canonicalPaths)
    {
        reachedDeclarations.reset();
        parsedDeclarationTexts.clear();
        predeclaredReferences.clear();
        if (getenv("TSLANG_JIT_DECLS_ALL") || compileOptions.declareAllModuleDeclarations)
        {
            return;
        }

        auto &moduleDeclarations = compileOptions.moduleDeclarations;

        // the modules, those they import first, as mlirGenIncludeDeclarations takes them
        auto otherwiseDeclared = false;
        SmallVector<std::string> modules;
        for (auto &canonicalPath : canonicalPaths)
        {
            for (auto &import : moduleDeclarations[canonicalPath].imports)
            {
                if (emittedFiles.contains(import))
                {
                    continue;
                }

                if (filesInProgress.contains(import) || !moduleDeclarations.count(import))
                {
                    otherwiseDeclared = true;
                }
                else if (!llvm::is_contained(modules, import))
                {
                    modules.push_back(import);
                }
            }

            if (!llvm::is_contained(modules, canonicalPath))
            {
                modules.push_back(canonicalPath);
            }
        }

        if (otherwiseDeclared)
        {
            return;
        }

        // generated as source with them: what the program and the modules reference, loaded here for
        // mlirGenIncludeDeclarations too (predeclaredReferences)
        std::vector<SourceFile> sourceFiles{module};
        sourceFiles.insert(sourceFiles.end(), includeFiles.begin(), includeFiles.end());
        for (auto &modulePath : modules)
        {
            auto [moduleSource, references] = loadImportReferences(builder.getUnknownLoc(), modulePath);
            if (!moduleSource)
            {
                return;
            }

            for (auto reference : references)
            {
                // one the modules share once
                if (llvm::none_of(sourceFiles, [&](auto sourceFile) { return fileKey(sourceFile) == fileKey(reference); }))
                {
                    sourceFiles.push_back(reference);
                }
            }

            predeclaredReferences[modulePath] = std::move(references);
        }

        llvm::StringSet<> names;
        std::vector<std::string> namesToFollow;
        llvm::DenseSet<const void *> reached;
        auto follow = [&](StringRef name) {
            if (names.insert(name).second)
            {
                namesToFollow.push_back(name.str());
            }
        };

        // Every module these files import is one of them, a library's or an ambient one (and so is every module those
        // import, above). A name of a module is only that of a namespace import read as `ns.name`, not one given in a
        // string (`import { "f" as g }`, `ns["f"]`) or the namespace as a value. One walk of each file: the names it
        // has (how many times each), its namespace imports and their `ns.name` reads.
        for (auto sourceFile : sourceFiles)
        {
            llvm::StringMap<int> uses;
            llvm::StringMap<int> memberReads;
            SmallVector<std::string> namespaceImports;
            ts::VisitorAST visitor([&](ts::Node node) {
                SyntaxKind kind = node;
                switch (kind)
                {
                case SyntaxKind::Identifier:
                    uses[MLIRHelper::getName(node.as<Identifier>())]++;
                    break;
                case SyntaxKind::PropertyAccessExpression:
                    if (auto expression = node.as<PropertyAccessExpression>()->expression;
                        expression == SyntaxKind::Identifier)
                    {
                        memberReads[MLIRHelper::getName(expression.as<Identifier>())]++;
                    }
                    break;
                case SyntaxKind::NamespaceImport:
                    namespaceImports.push_back(MLIRHelper::getName(node.as<NamespaceImport>()->name));
                    break;
                case SyntaxKind::ExportDeclaration:
                    otherwiseDeclared |= !!node.as<ExportDeclaration>()->moduleSpecifier;
                    break;
                case SyntaxKind::ImportEqualsDeclaration:
                    otherwiseDeclared |=
                        node.as<ImportEqualsDeclaration>()->moduleReference == SyntaxKind::ExternalModuleReference;
                    break;
                case SyntaxKind::ImportSpecifier:
                    if (auto propertyName = node.as<ImportSpecifier>()->propertyName)
                    {
                        otherwiseDeclared |= propertyName != SyntaxKind::Identifier;
                    }
                    break;
                case SyntaxKind::ImportDeclaration: {
                    auto moduleSpecifier = node.as<ImportDeclaration>()->moduleSpecifier;
                    if (!moduleSpecifier || moduleSpecifier != SyntaxKind::StringLiteral)
                    {
                        otherwiseDeclared = true;
                        break;
                    }

                    auto specifier = convertWideToUTF8(moduleSpecifier.as<ts::StringLiteral>()->text);
                    if (isAmbientModuleImport(specifier) || sys::fs::exists(importLibraryPath(specifier)))
                    {
                        break;
                    }

                    auto canonicalPath = canonicalFilePath(includeFilePath(specifier));
                    if (!llvm::is_contained(canonicalPaths, canonicalPath) && !emittedFiles.contains(canonicalPath))
                    {
                        otherwiseDeclared = true;
                    }
                    break;
                }
                default:
                    break;
                }
            });
            visitor.visit(sourceFile);

            // its own name in the import is one use, each `ns.name` one more
            for (auto &namespaceImport : namespaceImports)
            {
                otherwiseDeclared |= uses.lookup(namespaceImport) != 1 + memberReads.lookup(namespaceImport);
            }

            for (auto &use : uses)
            {
                follow(use.getKey());
            }
        }

        if (otherwiseDeclared)
        {
            return;
        }

        // a function or global by name: an overload, or a statement of several, under each
        llvm::StringMap<SmallVector<Statement, 1>> byName;
        // the interfaces extending each name: an object reached as one of those is reached as the name too
        llvm::StringMap<SmallVector<std::string, 1>> extendedBy;
        // a module's declaration is printed in its namespace, one to a block (`namespace m1_123 { function f(): void; }`):
        // it is that declaration which is reached or not (#1577)
        auto declarationIn = [](Statement statement) -> Statement {
            if (statement == SyntaxKind::ModuleDeclaration && statement.as<ModuleDeclaration>()->body
                && statement.as<ModuleDeclaration>()->body == SyntaxKind::ModuleBlock)
            {
                auto statements = statement.as<ModuleDeclaration>()->body.as<ModuleBlock>()->statements;
                if (statements.size() == 1)
                {
                    return statements.front();
                }
            }

            return statement;
        };
        auto reachStatement = [&](Statement statement) {
            if (!reached.insert(declarationKey(statement)).second)
            {
                return;
            }

            // not an interface's own name: it is declared whatever names it, not reached by that, and a class
            // implementing it is kept only when something reached names it (or an interface extending it, extendedBy).
            // A class reached names itself: a class extending it inherits what it implements.
            const void *ownName = nullptr;
            if (auto declaration = declarationIn(statement);
                declaration == SyntaxKind::InterfaceDeclaration && declaration.as<InterfaceDeclaration>()->name)
            {
                ownName = declarationKey(declaration.as<InterfaceDeclaration>()->name);
            }

            ts::VisitorAST identifiers([&](ts::Node node) {
                if (node == SyntaxKind::Identifier && declarationKey(node) != ownName)
                {
                    follow(MLIRHelper::getName(node.as<Identifier>()));
                }
            });
            identifiers.visit(statement);
        };

        // (`implements m1_123.Speaker`: its module is no name that reaches the class)
        llvm::StringSet<> moduleNames;
        for (auto &modulePath : modules)
        {
            moduleNames.insert(moduleNamespaceName(moduleSymbolSuffix(modulePath)));
        }

        for (auto &modulePath : modules)
        {
            auto libraryModules = parseLibraryDeclarations(moduleDeclarations[modulePath].text);
            if (!libraryModules)
            {
                return;
            }

            for (auto &libraryModule : *libraryModules)
            {
                // the default export: `import x from` names it by x
                if (auto name = defaultExportOf(libraryModule.declarations); !name.empty())
                {
                    follow(name);
                }

                // ...and what it says `export =` of: `import x = require(...)` does
                if (auto name = exportEqualsOf(libraryModule.declarations); !name.empty())
                {
                    follow(name);
                }

                for (auto isGeneric : {true, false})
                {
                    auto declSymbol = std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE) + (isGeneric ? "_generic_" : "_")
                                      + libraryModule.suffix;
                    StringRef text = isGeneric ? libraryModule.genericDeclarations : libraryModule.declarations;
                    if (text.empty() || emittedFiles.contains(declSymbol) || declSymbolsInProgress.contains(declSymbol)
                        || parsedDeclarationTexts.count(declSymbol))
                    {
                        continue;
                    }

                    auto source = parsePartialSource(convertUTF8toWide(declarationText(text)), !isGeneric);
                    parsedDeclarationTexts[declSymbol] = source;
                    for (auto declared : source->statements)
                    {
                        auto statement = declarationIn(declared);
                        auto isDefault = hasModifier(statement, SyntaxKind::DefaultKeyword);
                        if (!isGeneric && !isDefault && statement == SyntaxKind::FunctionDeclaration
                            && statement.as<FunctionDeclaration>()->name
                            && statement.as<FunctionDeclaration>()->name == SyntaxKind::Identifier)
                        {
                            byName[MLIRHelper::getName(statement.as<FunctionDeclaration>()->name)].push_back(declared);
                            continue;
                        }

                        // a class by its name, and by each name its `extends`/`implements` has: an object of it can
                        // reach the program as what it extends or implements (and be cast from `any` to that), whose
                        // vtables for its interfaces are made where the class is declared
                        if (!isGeneric && !isDefault && statement == SyntaxKind::ClassDeclaration
                            && statement.as<ClassDeclaration>()->name
                            && statement.as<ClassDeclaration>()->name == SyntaxKind::Identifier)
                        {
                            auto classDeclaration = statement.as<ClassDeclaration>();
                            byName[MLIRHelper::getName(classDeclaration->name)].push_back(declared);
                            ts::VisitorAST heritageNames([&](ts::Node node) {
                                if (node == SyntaxKind::Identifier
                                    && !moduleNames.contains(MLIRHelper::getName(node.as<Identifier>())))
                                {
                                    byName[MLIRHelper::getName(node.as<Identifier>())].push_back(declared);
                                }
                            });
                            for (auto heritageClause : classDeclaration->heritageClauses)
                            {
                                heritageNames.visit(heritageClause);
                            }

                            continue;
                        }

                        if (statement == SyntaxKind::InterfaceDeclaration && statement.as<InterfaceDeclaration>()->name
                            && statement.as<InterfaceDeclaration>()->name == SyntaxKind::Identifier)
                        {
                            auto interfaceDeclaration = statement.as<InterfaceDeclaration>();
                            auto interfaceName = MLIRHelper::getName(interfaceDeclaration->name);
                            ts::VisitorAST heritageNames([&](ts::Node node) {
                                if (node == SyntaxKind::Identifier
                                    && !moduleNames.contains(MLIRHelper::getName(node.as<Identifier>())))
                                {
                                    extendedBy[MLIRHelper::getName(node.as<Identifier>())].push_back(interfaceName);
                                }
                            });
                            for (auto heritageClause : interfaceDeclaration->heritageClauses)
                            {
                                heritageNames.visit(heritageClause);
                            }
                        }

                        if (!isGeneric && !isDefault && statement == SyntaxKind::VariableStatement)
                        {
                            auto declarations = statement.as<VariableStatement>()->declarationList->declarations;
                            if (llvm::all_of(declarations, [](auto declaration) {
                                    return declaration->name == SyntaxKind::Identifier;
                                }))
                            {
                                for (auto declaration : declarations)
                                {
                                    byName[MLIRHelper::getName(declaration->name)].push_back(declared);
                                }

                                continue;
                            }
                        }

                        reachStatement(declared);
                    }
                }
            }
        }

        while (!namesToFollow.empty())
        {
            auto name = namesToFollow.back();
            namesToFollow.pop_back();
            if (auto found = byName.find(name); found != byName.end())
            {
                for (auto statement : found->second)
                {
                    reachStatement(statement);
                }
            }

            if (auto found = extendedBy.find(name); found != extendedBy.end())
            {
                for (auto &extending : found->second)
                {
                    follow(extending);
                }
            }
        }

        reachedDeclarations = std::move(reached);
    }

    mlir::LogicalResult MLIRGenImpl::mlirDiscoverAllDependencies(SourceFile module, std::vector<SourceFile> includeFiles)
    {
        StatsModeScope dryRunTime(stats, 1);
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &diag) {
            postponedMessages.emplace_back(new mlir::Diagnostic(std::move(diag)));
        });

        llvm::ScopedHashTableScope<StringRef, VariableDeclarationDOM::TypePtr> fullNameGlobalsMapScope(
            fullNameGlobalsMap);

        // The names the discovery declares are its own, as its ops are: the top-level code runs here outside any
        // function, so a local it declares - the narrowed copy of `y` after `isNum(y)` of an `asserts n is number`
        // (narrowByAssertionCall) - went into the outermost scope, and the module's generation resolved `y` to that
        // erased value, even before the call (#1461)
        SymbolTableScopeT discoveryVarScope(symbolTable);

        // Discovery emits into a throwaway module, so its cleanup can never disturb real module
        // content. When this discovery pass is nested (an 'import' of a local source file triggers
        // mlirGenInclude during SourceGeneration), the real module already holds generated content
        // (e.g. default-lib function bodies such as 'console.log') that must survive.
        DiscoveryModuleScope discoveryModuleScope(*this);

        // what a dummy run registers is not what generating the file registers (importUnits)
        importRecordStack.push_back(std::string());
        auto notRecording = llvm::make_scope_exit([&]() { importRecordStack.pop_back(); });

        // Process of discovery here
        GenContext genContextPartial{};
        genContextPartial.allowPartialResolve = true;
        genContextPartial.dummyRun = true;
        genContextPartial.moduleDiscovery = true;
        genContextPartial.rootContext = &genContextPartial;
        genContextPartial.postponedMessages = &postponedMessages;

        // (what is declared here goes with the discovery's module)
        MLIRValueGuard<llvm::DenseSet<const void *>> declaredGuard(declaredForReferences, declaredForReferences);
        MLIRNamespaceGuard rootGuard(currentNamespace);
        currentNamespace = rootNamespace;
        for (auto includeFile : includeFiles)
        {
            if (emittedFiles.contains(fileKey(includeFile)))
            {
                continue;
            }

            SourceFileScope sourceFileScope(*this, includeFile);
            MLIRValueGuard<SourceFile> referencingGuard(referencingFile, module);

            if (failed(mlirGen(includeFile->statements, genContextPartial)))
            {
                outputDiagnostics(postponedMessages, 1);
                return mlir::failure();
            }

            emittedFiles.insert(fileKey(includeFile));
        }

        hoistNestedMixins(module->statements);
        enterModuleNamespace(module);
        auto notResolved = processStatements(module->statements, genContextPartial);
        currentNamespace = rootNamespace;
        if (notResolved)
        {
            // (one that did not fail the discovery is reported by the generation that follows)
            takeExcessiveInstantiationError();
        }

        // clean up; the ops this pass created go away with the discovery module on scope exit
        clearTempModule();

        // clear state
        for (auto &statement : module->statements)
        {
            statement->processed = false;
        }

        if (failed(outputDiagnostics(postponedMessages, notResolved)))
        {
            return mlir::failure();
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirCodeGenModule(SourceFile module, std::vector<SourceFile> includeFiles,
                                          bool validate, bool isMain)
    {
        StatsModeScope realTime(stats, 0);
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedWarningsMessages;
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &diag) {
            if (diag.getSeverity() == mlir::DiagnosticSeverity::Error)
            {
                postponedMessages.emplace_back(new mlir::Diagnostic(std::move(diag)));
            }
            else
            {
                postponedWarningsMessages.emplace_back(new mlir::Diagnostic(std::move(diag)));
            }
        });

        // A failed generation reports its warnings too, ahead of its errors: a body whose discovery-pass generation
        // is skipped (cheap dry runs) has no other pass to report them from - `f(1)` of `f<T extends string>` lost
        // its "does not satisfy the constraint" beside the error it leads to
        auto outputDiagnosticsOnFailure = [&]() {
            printDiagnostics(sourceMgrHandler, postponedWarningsMessages, compileOptions.disableWarnings);
            postponedWarningsMessages.clear();
            return outputDiagnostics(postponedMessages, 1);
        };

        // Process generating here
        declExports.str("");
        declExports.clear();
        GenContext genContext{};
        genContext.rootContext = &genContext;
        genContext.postponedMessages = &postponedMessages;

        // a file the program, or another import, already emitted into this module is skipped
        for (auto includeFile : includeFiles)
        {
            if (auto *unit = recordingImportUnit())
            {
                unit->children.push_back(fileKey(includeFile));
            }

            if (emittedFiles.contains(fileKey(includeFile)))
            {
                continue;
            }

            SourceFileScope sourceFileScope(*this, includeFile);
            MLIRValueGuard<SourceFile> referencingGuard(referencingFile, module);

            if (failed(mlirGenRecordedInclude(includeFile, genContext)))
            {
                outputDiagnosticsOnFailure();
                return mlir::failure();
            }

            emittedFiles.insert(fileKey(includeFile));
        }

        auto anyGlobalCode = hasGlobalCode(module->statements);
        // `function main() {} ... main();`: the file runs its `main` itself, once (#1215)
        // (an imported file's is its own: the importing file's comes back)
        MLIRValueGuard<bool> mainCalledGuard(mainCalledByFile);
        mainCalledByFile = isMain && anyGlobalCode && callsMainAtTopLevel(module->statements);
        // an imported file's code, run by global constructors, is cut where its namespaces are (#1193); the main file's
        // runs in its entry point, after every global's initializer and every constructor
        NamespaceCodeContainer fileContainer;
        fileContainer.runsCode = !isMain && anyGlobalCode && !declarationMode;
        auto *savedContainer = namespaceCodeContainer;
        namespaceCodeContainer = &fileContainer;
        // An imported module's top-level code is never generated at this module's level: read as
        // declarations it is its own object's to run, and included with its bodies it runs from a
        // global constructor (generateModuleInitCode).
        MLIRNamespaceGuard moduleGuard(currentNamespace);
        enterModuleNamespace(module);
        MLIRValueGuard<bool> fileCodeGuard(fileRunsCode);
        fileRunsCode = isMain && anyGlobalCode && !declarationMode;
        if (fileRunsCode)
        {
            SmallVector<Statement> ofFile(module->statements.begin(), module->statements.end());
            while (!ofFile.empty())
            {
                auto statement = ofFile.pop_back_val();
                if (statement == SyntaxKind::ClassDeclaration && statement.as<ClassDeclaration>()->name)
                {
                    fileCodeVariables.insert(MLIRHelper::getName(statement.as<ClassDeclaration>()->name));
                }

                // (`A.B.n` of a namespace that runs code is made where that is run)
                if (statement == SyntaxKind::ModuleDeclaration && statement.as<ModuleDeclaration>()->name == SyntaxKind::Identifier)
                {
                    auto moduleDeclaration = statement.as<ModuleDeclaration>();
                    fileCodeVariables.insert(MLIRHelper::getName(moduleDeclaration->name));
                    if (moduleDeclaration->body == SyntaxKind::ModuleDeclaration)
                    {
                        ofFile.push_back(moduleDeclaration->body.as<Statement>());
                    }
                    else if (moduleDeclaration->body == SyntaxKind::ModuleBlock)
                    {
                        llvm::append_range(ofFile, moduleDeclaration->body.as<ModuleBlock>()->statements);
                    }
                }

                if (statement == SyntaxKind::VariableStatement)
                {
                    for (auto declaration : statement.as<VariableStatement>()->declarationList->declarations)
                    {
                        visitPreorder(declaration->name, [&](Node node) {
                            if (node == SyntaxKind::Identifier)
                            {
                                fileCodeVariables.insert(MLIRHelper::getName(node.as<Identifier>()));
                            }

                            return true;
                        });
                    }
                }
            }
        }

        auto notResolved = processStatements(module->statements, genContext, isMain && anyGlobalCode, !isMain);
        // (the parse of an imported file may be used again)
        for (auto &statement : module->statements)
        {
            declaredForReferences.erase(statement.operator->());
        }

        namespaceCodeContainer = savedContainer;
        if (notResolved == 0 && !isMain && anyGlobalCode && !declarationMode &&
            mlir::failed(generateModuleInitCode(loc(module), module->statements, genContext)))
        {
            notResolved = 1;
        }

        // what is made for the module as a whole is at the top
        currentNamespace = rootNamespace;

        // the keys adapters of what the statements boxed into `any` (MLIRGenImpl::ensureAnyKeysAdapter)
        if (notResolved == 0)
        {
            makePendingAnyKeysAdapters(genContext);
        }

        notResolved += takeExcessiveInstantiationError();

        if (notResolved ? (outputDiagnosticsOnFailure(), true) : failed(outputDiagnostics(postponedMessages, 0)))
        {
            return mlir::failure();
        }
       
        if (isMain && notResolved == 0)
        {
            // generate code to run at global entry.
            //
            // A program still needs `main` when the root holds no code to defer into it: root-level
            // variables initialize from the global constructors either way, but with no `main` there
            // is nothing for the JIT to call and nothing for the CRT to link against, which is how
            // `class S {} const s = new S();` used to fail with "Symbols not found: [ main ]".
            //
            // A root that only declares things gets no entry point, because that is what a library
            // looks like and its object is linked next to a program that has a `main` of its own -
            // emitting one here is a duplicate symbol at link time.
            //
            // `isExecutable` alone is not the test: it is set only by `--emit=exe`, while everything
            // that links a program compiles with `--emit=obj` and drives the linker itself (same trap
            // as giveEntryPointAnExitCode in LowerToLLVM.cpp). But `--emit=obj` compiles the libraries
            // too, and a library root initializing a variable looks exactly like a program root doing
            // the same, so the object path has to be told which file is the program - that is what
            // generateEntryPoint carries. Guessing it from the emit action instead put a `main` in
            // every library object, and two of those failed to link.
            auto needsEntryPoint = compileOptions.generateEntryPoint && hasGlobalInitialization(module->statements);
            enterModuleNamespace(module);
            auto entryGenerated = !(anyGlobalCode || needsEntryPoint) || mlir::succeeded(
                generateGlobalEntryCode(loc(module), module->statements, anyGlobalCode, genContext));
            currentNamespace = rootNamespace;
            if (!entryGenerated)
            {
                outputDiagnosticsOnFailure();
                return mlir::failure();
            }

            // exports
            if (mlir::failed(createDeclarationExportGlobalVar(genContext))) {
                outputDiagnosticsOnFailure();
                return mlir::failure();
            }

            if (mlir::failed(createGenericClassDeclarationExportGlobalVar(genContext))) {
                outputDiagnosticsOnFailure();
                return mlir::failure();
            }

            if (mlir::failed(createMemoryModelExportGlobalVar(genContext))) {
                outputDiagnosticsOnFailure();
                return mlir::failure();
            }
        }

        if (isMain)
        {
            makeLibraryErrorAdapters(loc(module), genContext);
        }

        // ...and of what the entry code boxed: made here, inside the module's own generation (after it, they
        // missed what it does next and left references unlowered)
        makePendingAnyKeysAdapters(genContext);

        // what reads the object an interface value holds (`__read_held_object`), now that the types it can be of are known
        if (isMain && mlir::failed(makeHeldObjectCalls(genContext)))
        {
            outputDiagnosticsOnFailure();
            return mlir::failure();
        }

        makeFunctionNameText();
        makeFunctionLength();

        // the `any` to interface casts made before a later body gave a class a vtable for the interface
        refreshAnyToInterfaceCasts(genContext);
        keepAnyToInterfaceCastsLocal();

        // the member tables the class vtables name (MLIRGenMemberTable.cpp): of every file in the module at once, at the
        // program's end. At the end of an import included with its bodies (--jit-cache=false), a class of it that a
        // later import reads by key had no keys (#2624)
        if (isMain)
        {
            makeMemberTables(genContext);

            // ...and by the casts made since: a function of these can box a value, whose adapter has casts again
            while (llvm::any_of(heldObjectCalls, [&](auto &call) { return !!theModule.lookupSymbol(call.declaredName); }))
            {
                if (mlir::failed(makeHeldObjectCalls(genContext)))
                {
                    outputDiagnosticsOnFailure();
                    return mlir::failure();
                }

                makePendingAnyKeysAdapters(genContext);
            }
        }

        clearTempModule();

        eraseUnusedWeakFieldReads();

        // the built-in `Symbol` read as a value (`x.constructor === Symbol`): a name `Symbol(...)`, `Symbol.for(...)`
        // and the well-known keys are resolved through, with nothing in the program behind it (the lowering failed
        // on its address, "'llvm.mlir.addressof' op must reference a global")
        auto builtinValueUsed = false;
        SmallVector<mlir_ts::SymbolRefOp> symbolRefOps;
        theModule.walk([&](mlir_ts::SymbolRefOp symbolRefOp) {
            if (isa<mlir_ts::SymbolType>(symbolRefOp.getType()))
            {
                symbolRefOps.push_back(symbolRefOp);
            }
        });

        // (erased after the walk: the walk had already stepped onto an op it erased)
        for (auto symbolRefOp : symbolRefOps)
        {
            if (symbolRefOp->use_empty()
                || mlir::SymbolTable::lookupNearestSymbolFrom(symbolRefOp, symbolRefOp.getIdentifierAttr()))
            {
                continue;
            }

            // a `const` given it (`const S = Symbol`, TSLANG 233) has debug info under --di: it describes a value with
            // nothing behind it at run time, so it goes (the calls through the const are made at compile time)
            SmallVector<mlir::Operation *, 4> debugUsers;
            for (auto *user : symbolRefOp->getUsers())
            {
                if (isa<mlir_ts::DebugVariableOp>(user))
                {
                    debugUsers.push_back(user);
                }
            }

            for (auto *user : debugUsers)
            {
                user->erase();
            }

            if (!symbolRefOp->use_empty())
            {
                emitError(symbolRefOp.getLoc()) << TSLANG_CODE(20693) << "the built-in '"
                    << symbolRefOp.getIdentifier()
                    << "' is not a value: only 'Symbol(...)', 'Symbol.for(...)' and its well-known keys "
                       "('Symbol.iterator') are supported";
                builtinValueUsed = true;
            }
        }

        if (builtinValueUsed)
        {
            outputDiagnosticsOnFailure();
            return mlir::failure();
        }

        // the scope-exit releases of the module's top-level code (each function's own were settled at its end)
        releaseCapturedSlotsAsCells(theModule);

        // a pointer cast to a string for a C function alone is given as it is
        passPointersToC(theModule);
        warnOfTextFromC(theModule);

        // the slots of virtual calls made before their class had a vtable
        assignPendingVirtualIndexes();

        // the slots the module's virtual calls read, recorded with the vtables (makeMemberTables), again now that the
        // module is complete: a call made since then counts too (#1339)
        if (theModule->hasAttr(VIRTUAL_SLOT_READS_ATTR_NAME))
        {
            theModule->setAttr(VIRTUAL_SLOT_READS_ATTR_NAME, getVirtualSlotReadsAttr());

            // ...and the classes it reads by name
            SmallVector<StringRef> classNames;
            for (auto &entry : memberTableRequests)
            {
                classNames.push_back(entry.getKey());
            }

            llvm::sort(classNames);
            SmallVector<mlir::Attribute> classAttrs;
            for (auto name : classNames)
            {
                classAttrs.push_back(builder.getStringAttr(name));
            }

            theModule->setAttr(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME, builder.getArrayAttr(classAttrs));
        }

        // Verify the module after we have finished constructing it, this will check
        // the structural properties of the IR and invoke any specific verifiers we
        // have on the TypeScript operations.
        runGenericStaticConstructors();
        if (validate && failed(mlir::verify(theModule)))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! broken module: \n" << theModule << "\n";);

            theModule.emitError() << TSLANG_CODE(20694) << "module verification error";

            // to show all errors now
            outputDiagnosticsOnFailure();
            return mlir::failure();
        }

        printDiagnostics(sourceMgrHandler, postponedWarningsMessages, compileOptions.disableWarnings);

        return mlir::success();
    }

    bool MLIRGenImpl::registerNamespace(llvm::StringRef namePtr, bool isFunctionNamespace)
    {
        if (isFunctionNamespace)
        {
            std::string res;
            res += ".f_";
            res += namePtr;
            namePtr = StringRef(res).copy(stringAllocator);
        }
        else
        {
            namePtr = StringRef(namePtr).copy(stringAllocator);
        }

        auto fullNamePtr = getFullNamespaceName(namePtr);
        auto &namespacesMap = getNamespaceMap();
        auto it = namespacesMap.find(namePtr);
        if (it == namespacesMap.end())
        {
            auto newNamespacePtr = std::make_shared<NamespaceInfo>();
            newNamespacePtr->name = namePtr;
            newNamespacePtr->fullName = fullNamePtr;
            newNamespacePtr->namespaceType = getNamespaceType(fullNamePtr);
            newNamespacePtr->parentNamespace = currentNamespace;
            newNamespacePtr->isFunctionNamespace = isFunctionNamespace;

            namespacesMap.insert({namePtr, newNamespacePtr});
            if (!isFunctionNamespace && !fullNamespacesMap.count(fullNamePtr))
            {
                // TODO: full investigation needed, if i register function namespace as full namespace, it will fail
                // running
                fullNamespacesMap.insert(fullNamePtr, newNamespacePtr);
            }

            currentNamespace = newNamespacePtr;
        }
        else
        {
            currentNamespace = it->getValue();
            return false;
        }

        return true;
    }

    mlir::LogicalResult MLIRGenImpl::exitNamespace()
    {
        // TODO: it will increase reference count, investigate how to fix it
        currentNamespace = currentNamespace->parentNamespace;
        return mlir::success();
    }

    // A namespace declared in several blocks (`namespace N { class C {} } namespace N { class C {} }`): what a block
    // does not export is its own, and another block may declare that name too ("redefinition of symbol named
    // 'N.C.constructor'", TSLANG 140/147). The namespace is one, so such a name of a later block is renamed in that
    // block to one no program can write (`.C.<pos>`), once: its declaration and the names reading it, not a property
    // or a member named so.
    void MLIRGenImpl::renameNamespaceBlockLocals(ModuleBlock block, StringRef namespaceFullName)
    {
        // the block is named by its file and place: a file is parsed again (a library's declarations, discovery), and
        // its blocks are then other nodes
        auto fileName = sourceFile ? convertWideToUTF8(sourceFile->fileName) : std::string();
        if (StringRef(fileName).ends_with(".d.ts"))
        {
            // declarations only, of members a library exports (its declarations file lists them without `export`)
            return;
        }

        // ...as a `declare namespace` does, in any file: its members are exported without `export` (the second block of
        // `declare namespace TypeScript { interface IIndexable<T> ...; function createIntrinsicsObject<T>(): IIndexable<T> }`
        // named its own IIndexable, and the function was "declared again with another signature", TSLANG 191)
        if ((block->flags & NodeFlags::Ambient) == NodeFlags::Ambient ||
            llvm::any_of(block->statements, [](auto statement) { return (statement->flags & NodeFlags::Ambient) == NodeFlags::Ambient; }))
        {
            return;
        }

        auto blockKey = fileName + ":" + std::to_string(block->pos.pos);
        llvm::StringSet<> clashing;
        for (auto &statement : block->statements)
        {
            // what is exported, and a declaration without a body (`declare`, an overload), is not the block's own
            if (hasModifier(statement, SyntaxKind::ExportKeyword) || hasModifier(statement, SyntaxKind::DeclareKeyword)
                || (statement == SyntaxKind::FunctionDeclaration && !statement.as<FunctionDeclaration>()->body))
            {
                continue;
            }

            SmallVector<Node> declaredNames;
            switch ((SyntaxKind)statement)
            {
            case SyntaxKind::ClassDeclaration:
                declaredNames.push_back(statement.as<ClassDeclaration>()->name);
                break;
            case SyntaxKind::FunctionDeclaration:
                declaredNames.push_back(statement.as<FunctionDeclaration>()->name);
                break;
            case SyntaxKind::InterfaceDeclaration:
                declaredNames.push_back(statement.as<InterfaceDeclaration>()->name);
                break;
            case SyntaxKind::EnumDeclaration:
                declaredNames.push_back(statement.as<EnumDeclaration>()->name);
                break;
            case SyntaxKind::TypeAliasDeclaration:
                declaredNames.push_back(statement.as<TypeAliasDeclaration>()->name);
                break;
            case SyntaxKind::VariableStatement:
                for (auto declaration : statement.as<VariableStatement>()->declarationList->declarations)
                {
                    declaredNames.push_back(declaration->name);
                }
                break;
            default:
                break;
            }

            for (auto declaredName : declaredNames)
            {
                if (declaredName != SyntaxKind::Identifier)
                {
                    continue;
                }

                auto name = MLIRHelper::getName(declaredName);
                auto key = (namespaceFullName + "|" + name).str();
                auto [it, inserted] = namespaceBlockNames.try_emplace(key, blockKey);
                if (!inserted && it->second != blockKey)
                {
                    clashing.insert(name);
                }
            }
        }

        if (clashing.empty())
        {
            return;
        }

        // the names a member, a property or an imported/exported name is given are not names read here
        llvm::DenseSet<void *> memberNames;
        auto skipName = [&](Node name) {
            if (name)
            {
                memberNames.insert(static_cast<void *>(name.operator->()));
            }
        };

        auto suffix = S(".") + stows(std::to_string(block->pos.pos));
        ts::FuncT<> visitNode;
        ts::ArrayFuncT<> visitArray;
        visitNode = [&](Node node) -> Node {
            if (!node)
            {
                return undefined;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::ObjectLiteralExpression:
                // `{ count }`: the property keeps its name, its value is the renamed one (`{ count: .count.<pos> }`)
                for (auto &property : node.as<ObjectLiteralExpression>()->properties)
                {
                    if (property != SyntaxKind::ShorthandPropertyAssignment)
                    {
                        continue;
                    }

                    auto shorthand = property.as<ShorthandPropertyAssignment>();
                    auto name = MLIRHelper::getName(shorthand->name);
                    if (!clashing.contains(name) || shorthand->objectAssignmentInitializer)
                    {
                        continue;
                    }

                    NodeFactory nf(NodeFactoryFlags::None);
                    auto value = nf.createIdentifier(S(".") + stows(name) + suffix);
                    value->pos = shorthand->name->pos;
                    value->_end = shorthand->name->_end;
                    auto assignment = nf.createPropertyAssignment(nf.createIdentifier(stows(name)), value);
                    assignment->pos = shorthand->pos;
                    assignment->_end = shorthand->_end;
                    property = assignment;
                }
                break;
            case SyntaxKind::PropertyAccessExpression:
                skipName(node.as<PropertyAccessExpression>()->name);
                break;
            case SyntaxKind::QualifiedName:
                skipName(node.as<QualifiedName>()->right);
                break;
            case SyntaxKind::BindingElement:
                skipName(node.as<BindingElement>()->propertyName);
                break;
            case SyntaxKind::PropertyAssignment:
            case SyntaxKind::ShorthandPropertyAssignment:
            case SyntaxKind::PropertyDeclaration:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::PropertySignature:
            case SyntaxKind::MethodSignature:
            case SyntaxKind::EnumMember:
            case SyntaxKind::ImportSpecifier:
            case SyntaxKind::ExportSpecifier:
                skipName(node->getDeclarationName());
                break;
            default:
                break;
            }

            if (node == SyntaxKind::Identifier)
            {
                if (!memberNames.contains(static_cast<void *>(node.operator->())))
                {
                    auto identifier = node.as<Identifier>();
                    auto name = MLIRHelper::getName(identifier);
                    if (clashing.contains(name))
                    {
                        identifier->escapedText = S(".") + stows(name) + suffix;
                    }
                }

                return undefined;
            }

            ts::forEachChild(node, visitNode, visitArray);
            return undefined;
        };
        visitArray = [&](NodeArray<Node> array) -> Node {
            for (auto node : array)
            {
                visitNode(node);
            }

            return undefined;
        };

        for (auto &statement : block->statements)
        {
            visitNode(statement);
        }
    }

    // `declare module "m" { ... }` of the root: what an import of "m" is (bindAmbientModuleImport), with the name its
    // `export = X` gives - through an `import X = C.D` of the block. Recorded when its file is read (lowerDefaultExports),
    // so an ambient module declared later in the file is known to one that requires it (TSLANG 191). Not `declare
    // module "./a" { ... }`, which adds to the module of that file (an augmentation).
    void MLIRGenImpl::recordAmbientModule(ModuleDeclaration moduleDeclarationAST)
    {
        if (moduleDeclarationAST->name != SyntaxKind::StringLiteral)
        {
            return;
        }

        auto name = MLIRHelper::getName(moduleDeclarationAST->name);
        if (StringRef(name).starts_with(".") || StringRef(name).starts_with("/"))
        {
            return;
        }

        std::string exportEquals;
        if (auto block = moduleDeclarationAST->body; block && block == SyntaxKind::ModuleBlock)
        {
            std::function<std::string(Node)> entityName = [&](Node node) -> std::string {
                if (node == SyntaxKind::Identifier)
                {
                    return MLIRHelper::getName(node.as<Identifier>());
                }

                if (node == SyntaxKind::QualifiedName)
                {
                    auto left = entityName(node.as<QualifiedName>()->left);
                    return left.empty() ? left : left + "." + MLIRHelper::getName(node.as<QualifiedName>()->right);
                }

                return std::string();
            };

            for (auto statement : block.as<ModuleBlock>()->statements)
            {
                if (statement == SyntaxKind::ExportAssignment && statement.as<ExportAssignment>()->isExportEquals)
                {
                    exportEquals = entityName(statement.as<ExportAssignment>()->expression);
                }
            }

            for (auto statement : block.as<ModuleBlock>()->statements)
            {
                if (!exportEquals.empty() && statement == SyntaxKind::ImportEqualsDeclaration &&
                    MLIRHelper::getName(statement.as<ImportEqualsDeclaration>()->name) == exportEquals)
                {
                    auto target = entityName(statement.as<ImportEqualsDeclaration>()->moduleReference);
                    if (!target.empty())
                    {
                        exportEquals = target;
                    }
                }
            }
        }

        // `declare module "foo";` - no body: whatever is imported from it is an `any`
        if (!moduleDeclarationAST->body)
        {
            exportEquals = "*";
        }

        ambientModuleExportEquals[name] = exportEquals;
        if (readFacts)
        {
            readFacts->ambientModules.push_back({name, exportEquals});
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenNamespace(ModuleDeclaration moduleDeclarationAST, const GenContext &genContext)
    {
        auto location = loc(moduleDeclarationAST);

        auto namespaceName = MLIRHelper::getName(moduleDeclarationAST->name, stringAllocator);
        auto namePtr = namespaceName;

        if (isAtFileLevel())
        {
            recordAmbientModule(moduleDeclarationAST);
        }

        // (a module declared without a body has nothing to generate: it crashed)
        if (!moduleDeclarationAST->body)
        {
            return mlir::success();
        }

        MLIRNamespaceGuard nsGuard(currentNamespace);
        // `declare module "m" { ... }`: "m" is the module for every file, whichever declares it, so not in this file's
        // namespace (#1577); its declarations may name what the file declares
        auto declaredIn = currentNamespace;
        auto isAmbientModule = declaredIn->isModule && moduleDeclarationAST->name == SyntaxKind::StringLiteral;
        if (isAmbientModule)
        {
            currentNamespace = rootNamespace;
        }

        registerNamespace(namePtr);
        if (isAmbientModule)
        {
            openModules(declaredIn);
        }

        DITableScopeT debugNamespaceScope(debugScope);
        if (compileOptions.generateDebugInfo)
        {
            MLIRDebugInfoHelper mdi(builder, debugScope);
            mdi.setNamespace(location, namePtr, hasModifier(moduleDeclarationAST, SyntaxKind::ExportKeyword));
        }

        // A namespace at the module level has no function to put its code in: `namespace M { var a = 10; a++; }`
        // emitted `a++` among the module's globals, and LLVM crashed on the parentless load. Its declarations
        // stay where they are, and its code statements run from a global constructor of their own, as an
        // imported module's do (generateModuleInitCode).
        auto body = moduleDeclarationAST->body;

        if (body == SyntaxKind::ModuleBlock)
        {
            renameNamespaceBlockLocals(body.as<ModuleBlock>(), currentNamespace->fullName);
        }

        // `@owned declare namespace N { function f(): string; }` says it of every function in it
        // (declaresOwnedResult), which finds the namespace through the parents - and the parser
        // leaves a namespace's statements without one. Linked here only for such a namespace.
        if (body && declaresOwnedResult(moduleDeclarationAST, genContext))
        {
            body->parent = moduleDeclarationAST;
            if (body == SyntaxKind::ModuleBlock)
            {
                for (auto &statement : body.as<ModuleBlock>()->statements)
                {
                    if (!statement->parent)
                    {
                        statement->parent = body;
                    }
                }
            }
        }

        // The code around this namespace, if it is generated and not yet, is cut where this namespace is: its part before
        // the namespace takes a priority reserved now, before any of this namespace's (NamespaceCodeContainer, #1193).
        // The namespaces in this one see this one's code.
        auto *container = namespaceCodeContainer;
        // `namespace A.B { ... }`: B is where A is (its key in the code around A)
        auto *declarationKey =
            namespaceDeclarationKey ? namespaceDeclarationKey : (void *)moduleDeclarationAST.operator->();
        namespaceDeclarationKey = nullptr;
        if (container && container->runsCode && !container->initGenerated)
        {
            auto &before = namespaceCodeBeforePriority[declarationKey];
            if (before.first != theModule.getOperation())
            {
                before = {theModule.getOperation(), reserveGlobalConstructorPriority()};
            }
        }

        NamespaceCodeContainer ownContainer;
        auto restoreContainer = llvm::make_scope_exit([&]() {
            namespaceCodeContainer = container;
            namespaceDeclarationKey = nullptr;
        });
        if (body == SyntaxKind::ModuleDeclaration)
        {
            namespaceDeclarationKey = declarationKey;
        }
        else
        {
            namespaceCodeContainer = &ownContainer;
        }

        if (!genContext.funcOp && body == SyntaxKind::ModuleBlock)
        {
            auto statements = body.as<ModuleBlock>()->statements;
            // (the file's own code runs it where it is, generateNamespacesInOrder)
            if (fileRunsCode && !genContext.dummyRun && !isAmbientModule && !declarationMode
                && !hasModifier(moduleDeclarationAST, SyntaxKind::DeclareKeyword) && runsInFileOrder(statements))
            {
                namespacesInOrder.insert({moduleDeclarationAST.operator->(), std::string()});
                return processStatements(statements, genContext, true) ? mlir::failure() : mlir::success();
            }

            if (hasGlobalCode(statements))
            {
                ownContainer.runsCode = !declarationMode;
                for (auto &statement : statements)
                {
                    if (isCodeStatment(statement))
                    {
                        statement->processed = true;
                    }
                }

                auto result = mlirGen(statements, genContext);

                // a `var` the code declares in a block (`for (var i = 0; ...)`, `if (c) { var i = 3; }`) is the
                // namespace's, declared when the code is generated: a function of the namespace reading it failed
                // with "can't resolve name: i" (TSLANG 173). The code goes first, then what failed is tried again.
                if (mlir::failed(result) && !declarationMode)
                {
                    ownContainer.initGenerated = true;
                    if (mlir::succeeded(generateModuleInitCode(location, statements, genContext)))
                    {
                        result = mlirGen(statements, genContext);
                    }
                }

                clearState(statements);
                EXIT_IF_FAILED(result)

                if (declarationMode)
                {
                    return mlir::success();
                }

                return generateModuleInitCode(location, statements, genContext);
            }
        }

        return mlirGenBody(body, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ModuleDeclaration moduleDeclarationAST, const GenContext &genContext)
    {
        return mlirGenNamespace(moduleDeclarationAST, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenInclude(mlir::Location location, StringRef filePath, const GenContext &genContext)
    {
        // what it declares is its own module's, not the importer's (#1577)
        MLIRNamespaceGuard rootGuard(currentNamespace);
        currentNamespace = rootNamespace;

        auto fullPath = includeFilePath(filePath);
        auto canonicalPath = canonicalFilePath(fullPath);
        if (importNesting == 0 && !llvm::is_contained(compileOptions.directImports, canonicalPath))
        {
            compileOptions.directImports.push_back(canonicalPath);
        }

        // the file being recorded reached this one: its globals come with it (replayImportGlobals)
        auto *recordingUnit = recordingImportUnit();
        if (recordingUnit)
        {
            recordingUnit->children.push_back(canonicalPath);
        }

        // Already in this module - referenced with `/// <reference path>`, or imported directly
        // and through another module - so its declarations are all there. Or an import cycle back
        // to a file still being generated: generating it again would never end; what the cycle
        // needs from it and it has not declared yet stays unresolved.
        if (emittedFiles.contains(canonicalPath))
        {
            return mlir::success();
        }

        if (filesInProgress.contains(canonicalPath))
        {
            compileOptions.importCycle = true;
            if (recordingUnit)
            {
                recordingUnit->skippable = false;
            }

            return mlir::success();
        }

        // Declared by a library already imported: one built from several modules carries each
        // one's declarations (mlirGenImportSharedLib), this one's among them.
        auto suffix = moduleSymbolSuffix(fullPath);
        auto declSymbol = std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_") + suffix;
        auto genericDeclSymbol = std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_generic_") + suffix;
        if (emittedFiles.contains(declSymbol) || emittedFiles.contains(genericDeclSymbol))
        {
            if (recordingUnit)
            {
                recordingUnit->skippable = false;
            }

            return mlir::success();
        }

        // Held by a library that its own imports reach: test-runner -shared links every module
        // but the program into one, so with main -> m2 -> m1 the library m1 holds m2 as well. The
        // program finds the module there - linked with the library alone, it has no other
        // definition of what the module's source declares - so the library is imported in its
        // place. Found before the source is read: once generated, even by discovery, the source's
        // declarations would stand beside the library's.
        if (auto library = libraryHoldingModule(location, fullPath, {declSymbol, genericDeclSymbol}))
        {
            if (recordingUnit)
            {
                recordingUnit->skippable = false;
            }

            return mlirGenImportSharedLib(location, library->path, library->dynamic, genContext);
        }

        // In a discovery module, an import discovered once already is not generated again: what
        // discovery resolves against it is in the compile's maps, but for the globals it put in
        // fullNameGlobalsMap, which belongs to each module and is put back. theModule still
        // generates every import. Generated again into each discovery module that reached it, an
        // import was generated 211 times for powder_sandbox's checks.ts.
        if (discoveryDepth > 0 && discoveredImports.contains(canonicalPath) && replayImportGlobals(canonicalPath))
        {
            return mlir::success();
        }

        // compiled already (the JIT cache): what it declares is read from its declarations, its bodies are in its object
        if (!compileOptions.isJit || compileOptions.jitCache)
        {
            if (auto declared = mlirGenIncludeDeclarations(location, canonicalPath, genContext))
            {
                return *declared;
            }
        }

        // what it imports is its own import, not this module's
        MLIRValueGuard<int> importNestingGuard(importNesting);
        importNesting++;

        filesInProgress.insert(canonicalPath);
        declSymbolsInProgress.insert(declSymbol);
        declSymbolsInProgress.insert(genericDeclSymbol);
        auto inProgress = llvm::make_scope_exit([&]() {
            filesInProgress.erase(canonicalPath);
            declSymbolsInProgress.erase(declSymbol);
            declSymbolsInProgress.erase(genericDeclSymbol);
        });

        // An import that points to a .ts file: compiled, it is a declaration - the module is
        // compiled into an object of its own, and the objects are linked into one program. The
        // JIT does the same with its cache (the module's object is loaded beside the program's);
        // without it there is no other object, so it is included with its bodies, as a
        // referenced file is. (An import that points to a library is mlirGenImportSharedLib.) A
        // .d.ts is read as declarations either way.
        MLIRValueGuard<bool> vg(declarationMode);
        declarationMode = !compileOptions.isJit || compileOptions.jitCache;

        // What the imported module exports is its own to export: it is compiled separately, with
        // its declarations in its own __decls. Added to this module's too, a library holding both
        // (test-runner -shared links every module into one) declared them twice in one import.
        // It also must not reset what this module has collected (mlirCodeGenModule starts a fresh
        // declExports). So the export state is set aside and put back; a type the import
        // declared is added again if one of this module's own exports depends on it.
        auto savedDeclExports = declExports.str();
        auto savedGenericDeclExports = genericDeclExports.str();
        auto savedExportedTypes = exportedTypes;
        auto savedExportCheckedDependenciesTypes = exportCheckedDependenciesTypes;
        auto restoreExports = llvm::make_scope_exit([&]() {
            declExports.str("");
            declExports.clear();
            declExports << savedDeclExports;
            genericDeclExports.str("");
            genericDeclExports.clear();
            genericDeclExports << savedGenericDeclExports;
            exportedTypes = savedExportedTypes;
            exportCheckedDependenciesTypes = savedExportCheckedDependenciesTypes;
        });

        auto [importSource, importIncludeFiles] = loadImportFile(location, fullPath, canonicalPath);
        if (!importSource)
        {
            return mlir::failure();
        }

        if (mlir::failed(showMessages(importSource, importIncludeFiles)))
        {
            return mlir::failure();
        }          

        // we need to override filename to track it in DBG info
        SourceFileScope sourceFileScope(*this, importSource);

        // An import cycle (a imports b imports a) fails b on its first attempt: a has not declared
        // what b needs yet. a's processStatements tries the import again once it has, so b's errors
        // are the importer's to report, and only if the import still fails.
        mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> diagnostics;
        auto generated = false;
        {
            MLIRValueGuard<mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> *> diagnosticsGuard(importDiagnostics);
            importDiagnostics = &diagnostics;

            // discovered once already (generated into an earlier module): its declarations are
            // known, and discovering it again would generate every import inside it twice more
            generated = discoveredImports.contains(canonicalPath) ||
                        mlir::succeeded(mlirDiscoverAllDependencies(importSource, importIncludeFiles));
            if (generated)
            {
                // the first generation that succeeds is recorded (importUnits)
                auto record = !importUnits[canonicalPath].recorded;
                if (record)
                {
                    importUnits.erase(canonicalPath);
                }

                importRecordStack.push_back(record ? canonicalPath : std::string());
                generated = mlir::succeeded(mlirCodeGenModule(importSource, importIncludeFiles, false, false));
                importRecordStack.pop_back();
                if (record)
                {
                    if (generated)
                    {
                        importUnits[canonicalPath].recorded = true;
                    }
                    else
                    {
                        importUnits.erase(canonicalPath);
                    }
                }
            }
        }

        // the import's own diagnostic handlers are gone: these reach the importer's
        for (auto &diag : diagnostics)
        {
            builder.getContext()->getDiagEngine().emit(std::move(*diag));
        }

        if (generated)
        {
            // only now: an import that failed is tried again on the next pass, and must fail
            // again rather than find itself already done. Its library declarations, if a
            // library holding it is imported later, are then not declared again either.
            emittedFiles.insert(canonicalPath);
            emittedFiles.insert(declSymbol);
            emittedFiles.insert(genericDeclSymbol);
            discoveredImports.insert(canonicalPath);

            // the object the JIT has to load for it; after the ones it imports, which were
            // generated inside it. A pass generated again (discovery, then the module) finds it
            // listed already.
            if (!StringRef(canonicalPath).ends_with(".d.ts") &&
                !llvm::is_contained(compileOptions.sourceImports, canonicalPath))
            {
                compileOptions.sourceImports.push_back(canonicalPath);
            }

            return mlir::success();
        }

        return mlir::failure();
    }

    // An import of a module the JIT cache has compiled (compileOptions.moduleDeclarations): declared from what its
    // object exports instead of generated from its source - which ran every one of its bodies to learn what its
    // functions return. Its declarations name what the modules it imports declare, what it references and the
    // libraries it imports, so those come first. The text is a library's (LibraryDeclarations.h), but the module is
    // not one: the JIT loads its object beside this one, so the declarations are read without their @dllimport, in
    // declaration mode, as its source would be. None: a module it reaches has no declarations here, and the import is
    // generated from its source.
    std::optional<mlir::LogicalResult> MLIRGenImpl::mlirGenIncludeDeclarations(mlir::Location location, StringRef canonicalPath,
                                                                               const GenContext &genContext)
    {
        MLIRNamespaceGuard rootGuard(currentNamespace);
        currentNamespace = rootNamespace;

        // (a file it references may import)
        MLIRValueGuard<int> importNestingGuard(importNesting);
        importNesting++;

        auto &moduleDeclarations = compileOptions.moduleDeclarations;
        auto found = moduleDeclarations.find(canonicalPath.str());
        if (found == moduleDeclarations.end())
        {
            return std::nullopt;
        }

        // (TSLANG_MLIRGEN_STATS: the time in it, by pass)
        auto started = std::chrono::steady_clock::now();
        auto timed = llvm::make_scope_exit([&]() {
            stats.declarationSeconds[discoveryDepth > 0 ? 1 : 0] +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        });

        // the module last, after the ones it imports
        SmallVector<std::string> modules;
        for (auto &import : found->second.imports)
        {
            if (emittedFiles.contains(import))
            {
                continue;
            }

            if (filesInProgress.contains(import) || !moduleDeclarations.count(import))
            {
                return std::nullopt;
            }

            modules.push_back(import);
        }

        modules.push_back(canonicalPath.str());

        struct PendingDeclarations
        {
            std::string text;
            bool isGenericClassDecl;
            std::string declSymbol;
        };

        SmallVector<StringRef> declaredSymbols;
        SmallVector<PendingDeclarations> generics;
        SmallVector<PendingDeclarations> declarations;
        std::string ownFacts;
        for (auto &module : modules)
        {
            auto libraryModules = parseLibraryDeclarations(moduleDeclarations[module].text);
            if (!libraryModules)
            {
                return std::nullopt;
            }

            for (auto &libraryModule : *libraryModules)
            {
                // what `import x from` of it names, as loading its source would have found (lowerDefaultExports)
                if (auto name = defaultExportOf(libraryModule.declarations); !name.empty())
                {
                    defaultExportByFile.try_emplace(module, name);
                }

                if (auto name = exportEqualsOf(libraryModule.declarations); !name.empty())
                {
                    exportEqualsByFile.try_emplace(module, name);
                }

                auto add = [&](std::string declSymbol, StringRef text, bool isGenericClassDecl) {
                    if (text.empty() || emittedFiles.contains(declSymbol) || declSymbolsInProgress.contains(declSymbol))
                    {
                        return;
                    }

                    declaredSymbols.push_back(StringRef(declSymbol).copy(stringAllocator));
                    (isGenericClassDecl ? generics : declarations)
                        .push_back({declarationText(text), isGenericClassDecl, declSymbol});
                };

                add(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_generic_") + libraryModule.suffix,
                    libraryModule.genericDeclarations, true);
                add(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_") + libraryModule.suffix,
                    libraryModule.declarations, false);
                ownFacts += libraryModule.ownFacts;
            }
        }

        // read as an import of its source is read (mlirGenInclude): declared, its definitions in its own object
        MLIRValueGuard<bool> declarationModeGuard(declarationMode);
        declarationMode = true;

        // what they reference and the libraries they import first: their declarations name what those declare.
        // A referenced file (`/// <reference path>`) is generated as the module's source would generate it
        // (mlirCodeGenModule); only the top of the module's text is parsed, for the list (loadImportReferences).
        for (auto &module : modules)
        {
            // loaded already to find what the program reaches (findReachedDeclarations)
            std::vector<SourceFile> includeFiles;
            if (auto loaded = predeclaredReferences.find(module); loaded != predeclaredReferences.end())
            {
                includeFiles = loaded->second;
            }
            else
            {
                auto [moduleSource, references] = loadImportReferences(location, module);
                if (!moduleSource)
                {
                    return mlir::failure();
                }

                includeFiles = std::move(references);
            }

            for (auto includeFile : includeFiles)
            {
                if (emittedFiles.contains(fileKey(includeFile)))
                {
                    continue;
                }

                SourceFileScope sourceFileScope(*this, includeFile);
                auto key = fileKey(includeFile);
                auto inProgress = referencesInProgress.insert(key).second;
                auto generatedInclude = mlirGenRecordedInclude(includeFile, genContext);
                if (inProgress)
                {
                    referencesInProgress.erase(key);
                }

                if (mlir::failed(generatedInclude))
                {
                    return mlir::failure();
                }

                emittedFiles.insert(key);
            }

            for (auto &[library, dynamic] : moduleDeclarations[module].libraries)
            {
                if (!emittedFiles.contains(library) &&
                    mlir::failed(mlirGenImportSharedLib(location, library, dynamic, genContext)))
                {
                    return mlir::failure();
                }
            }
        }

        // Generics first: a declaration elsewhere names their specializations. A declaration naming what is not
        // declared yet is read again once the others are (mlirGenImportSharedLib).
        auto pending = std::move(generics);
        pending.append(declarations.begin(), declarations.end());
        while (!pending.empty())
        {
            SmallVector<PendingDeclarations> notDeclaredYet;
            for (auto &item : pending)
            {
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;

                // parsed already to find what the program reaches of it (findReachedDeclarations)
                auto parsed = parsedDeclarationTexts.find(item.declSymbol);
                auto preparsed = parsed != parsedDeclarationTexts.end();
                auto source = preparsed ? parsed->second
                                        : parsePartialSource(convertUTF8toWide(item.text), !item.isGenericClassDecl);
                // the module's own declarations: what it defines is in its object (mlirGenClassSizeStaticField)
                MLIRValueGuard<bool> ownedGuard(declaringCompiledModule);
                declaringCompiledModule = true;
                if (mlir::failed(parsePartialStatements(source, genContext, false, true, false, true, preparsed)))
                {
                    notDeclaredYet.push_back(item);
                }
            }

            if (notDeclaredYet.size() == pending.size())
            {
                return mlir::failure();
            }

            pending = std::move(notDeclaredYet);
        }

        if (!ownFacts.empty())
        {
            // (all that is known so far: what is not a name alone replaces what the module has)
            if (declaredOwnFacts.find(ownFacts) == std::string::npos)
            {
                declaredOwnFacts += ownFacts;
            }

            addImportedOwnObjectFacts(compileOptions.importedOwnFacts + declaredOwnFacts);
        }

        for (auto &module : modules)
        {
            emittedFiles.insert(module);
            discoveredImports.insert(module);
            if (!llvm::is_contained(compileOptions.sourceImports, module))
            {
                compileOptions.sourceImports.push_back(module);
            }
        }

        for (auto declSymbol : declaredSymbols)
        {
            emittedFiles.insert(declSymbol);
        }

        // What a module re-exports (`export * from "./m"`) is not in its declarations: its importers find it in the modules
        // it imports. One that declares nothing of its own (an index.ts) has its namespace made here.
        for (auto &module : modules)
        {
            MLIRNamespaceGuard moduleGuard(currentNamespace);
            registerNamespace(moduleNamespaceName(moduleSymbolSuffix(module)));
            for (auto &import : moduleDeclarations[module].imports)
            {
                auto imported = rootNamespace->namespacesMap.find(moduleNamespaceName(moduleSymbolSuffix(import)));
                if (imported != rootNamespace->namespacesMap.end())
                {
                    openModules(imported->second);
                }
            }
        }

        stats.declaredModules[discoveryDepth > 0 ? 1 : 0] += modules.size();
        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenImportSharedLib(mlir::Location location, StringRef filePath, bool dynamic, const GenContext &genContext)
    {
        MLIRNamespaceGuard rootGuard(currentNamespace);
        currentNamespace = rootNamespace;

        // Imported into this module already - directly and through another module, say: it is
        // loaded, and its declarations are here. A second copy of them redefines every symbol.
        auto canonicalPath = canonicalFilePath(filePath);

        // what a library declares is not recorded: a file that imports one is generated each time
        if (auto *unit = recordingImportUnit())
        {
            unit->skippable = false;
        }

        if (emittedFiles.contains(canonicalPath))
        {
            return mlir::success();
        }

        // Read the same wherever the import is: inside a module imported as source, which is
        // generated in declaration mode (mlirGenInclude), the globals through which this module
        // calls the library's functions became external, and their initializers - the symbol
        // lookups - were left at the module's top, outside any function.
        MLIRValueGuard<bool> declarationModeGuard(declarationMode);
        declarationMode = false;

        // A library for this process's target is loaded into it, so a JIT'd program finds its
        // symbols. One built for another architecture or OS (an i686 DLL for this x64 compiler, an
        // Android .so on Windows) cannot be; the program loads it at run time, through the global
        // constructor below. Either way its declarations come from the file beside it.
        auto loadIntoCompiler = compileOptions.targetInfo.supportsInProcessJit;
        if (loadIntoCompiler)
        {
            std::string errMsg;
            auto dynLib = llvm::sys::DynamicLibrary::getPermanentLibrary(filePath.str().c_str(), &errMsg);
            if (!dynLib.isValid())
            {
                emitError(location) << TSLANG_CODE(20695) << errMsg;
                return mlir::failure();
            }
        }
        else if (auto machine = Dump::coffMachine(filePath))
        {
            // A DLL for another machine would link, and then not load in the program.
            uint16_t expected = 0;
            llvm::Triple targetTriple(compileOptions.moduleTargetTriple);
            switch (targetTriple.getArch())
            {
            case llvm::Triple::x86:
                expected = llvm::COFF::IMAGE_FILE_MACHINE_I386;
                break;
            case llvm::Triple::x86_64:
                expected = llvm::COFF::IMAGE_FILE_MACHINE_AMD64;
                break;
            case llvm::Triple::aarch64:
                expected = llvm::COFF::IMAGE_FILE_MACHINE_ARM64;
                break;
            default:
                break;
            }

            if (machine != expected)
            {
                emitError(location) << TSLANG_CODE(20696) << "shared library '" << filePath << "' is built for "
                                    << Dump::coffMachineName(machine) << ", but this program targets "
                                    << (expected ? Dump::coffMachineName(expected)
                                                 : targetTriple.getArchName().str());
                return mlir::failure();
            }
        }

        // What the library's modules export, in the file beside it (TypeScript/LibraryDeclarations.h):
        // read without loading or parsing the library, so one built for any target can be imported.
        auto declarationsPath = libraryDeclarationsPath(filePath);
        auto declarationsBuffer = llvm::MemoryBuffer::getFile(declarationsPath);
        if (!declarationsBuffer)
        {
            emitError(location) << TSLANG_CODE(20697) << "shared library '" << filePath << "' has no declarations beside it ('"
                                << declarationsPath << "'): build it again with this tslang, which writes them";
            return mlir::failure();
        }

        auto libraryModules = parseLibraryDeclarations((*declarationsBuffer)->getBuffer());
        if (!libraryModules)
        {
            emitError(location) << TSLANG_CODE(20698) << "'" << declarationsPath << "' is not the declarations of shared library '"
                                << filePath << "' (tslang writes them when it builds the library)";
            return mlir::failure();
        }

        auto libraryModel = std::string("gc");
        auto hasGCtors = false;
        for (auto &libraryModule : *libraryModules)
        {
            if (!libraryModule.memoryModel.empty())
            {
                libraryModel = libraryModule.memoryModel;
            }

            hasGCtors |= libraryModule.hasGCtors;
        }

        auto &moduleNames = libraryModuleNames[canonicalPath];
        moduleNames.clear();
        for (auto &libraryModule : *libraryModules)
        {
            moduleNames.push_back(moduleNamespaceName(libraryModule.suffix));
        }

        if (libraryModel != memoryModelName(compileOptions.memoryModel))
        {
            // Allowed on purpose: an object arriving from a module managed differently is
            // treated as immortal rather than rejected, so it leaks instead of being freed
            // twice. See docs/reference-counting-evaluation.md section 4.
            emitWarning(location) << TSLANG_CODE(20699) << "shared library '" << filePath << "' was built with -mm="
                                  << libraryModel << ", this module with -mm="
                                  << memoryModelName(compileOptions.memoryModel)
                                  << ". Objects crossing between them are never reclaimed.";
        }

        // One collector per process. A gc library that linked Boehm statically brings a second
        // collector into this one, which cannot see this module's references and frees objects it
        // still holds - silently, as wrong values rather than a crash. Windows only: an ELF
        // program exports its collector (exe.cpp), so a shared object's own copy is never called.
        // See docs/single-gc-collector-design.md, step 4.
        if (compileOptions.isWindows && compileOptions.needsGCRuntime() && libraryModel == "gc" &&
            Dump::containsGarbageCollector(filePath))
        {
            emitError(location) << TSLANG_CODE(20700) << "shared library '" << filePath
                                << "' links its own garbage collector (the static gc.lib). Objects crossing "
                                   "between it and this module can be freed while still in use. Rebuild it "
                                   "with tslang --emit=dll, which links gc.dll.";
            return mlir::failure();
        }

        if (libraryModules->empty())
        {
            emitWarning(location) << TSLANG_CODE(20701) << "shared library '" << filePath << "' declares nothing ('" << declarationsPath
                                  << "' lists no module)";
        }

        // load library
        auto name = MLIRHelper::getAnonymousName(location, ".ll", "");
        auto fullInitGlobalFuncName = getFullNamespaceName(name);

        {
            mlir::OpBuilder::InsertionGuard insertGuard(builder);

            // create global construct
            auto funcType = getFunctionType({}, {}, false);

            if (mlir::failed(mlirGenFunctionBody(location, name, fullInitGlobalFuncName, funcType,
                [&](mlir::Location location, const GenContext &genContext) {
                    auto litValue = mlirGenStringValue(location, filePath.str());
                    auto strVal = cast(location, getStringType(), litValue, genContext);
                    builder.create<mlir_ts::LoadLibraryPermanentlyOp>(location, mth.getI32Type(), strVal);

                    // call global inits
                    if (hasGCtors)
                    {
                        auto mlirGctorsNameVal = mlirGenStringValue(location, MLIR_GCTORS);
                        auto strVal = cast(location, getStringType(), mlirGctorsNameVal, genContext);                        
                        auto globalCtorPtr = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(
                            location, mlir_ts::OpaqueType::get(builder.getContext()), strVal);
                        auto funcPtr = builder.create<mlir_ts::CastOp>(location, getFunctionType({}, {}, false), globalCtorPtr);
                        builder.create<mlir_ts::CallIndirectOp>(location, funcPtr, mlir::ValueRange{});                        
                    }

                    return mlir::success();
                }, genContext)))
            {
                return mlir::failure();
            }

            // The shared-lib load + symbol resolution call into the runtime's
            // library list (LLVM's sys::DynamicLibrary under the JIT), which uses
            // std::vector. In debug builds STL
            // iterators take a global lock that the CRT only initializes via its
            // own '_Init_locks'/'initlocks' dynamic initializer (in .CRT$XCU).
            // FIRST_GLOBAL_CONSTRUCTOR_PRIORITY (100) places this ctor BEFORE that
            // CRT init -> entering an uninitialized CRITICAL_SECTION -> crash.
            // Use the same band as the per-symbol __cctors (LAST) so it runs after
            // 'initlocks'; it is emitted before them, so it still loads the library
            // before any tslang_search_for_address_of_symbol runs.
            addGlobalConstructor(location, fullInitGlobalFuncName);
        }

        // A library can hold several modules (test-runner -shared links them all into one), each
        // with its own block in the file, named as its __decls_<module> was. A module already in
        // this module - imported as source, or through another library - is not declared again;
        // see mlirGenInclude. Nor is one whose source is being generated around this import
        // (declSymbolsInProgress): the program, say, built into a library it imports. Its source
        // declares it.
        //
        // The modules' declarations name each other's classes (one module's State holds the
        // Profiler another declares), and nothing orders them: they come in the order the objects
        // were linked. A module's declarations that name what is not declared yet fail, and are
        // read again once others have been; only a pass that declares none of them is a failure.
        struct LibraryDeclarations
        {
            StringRef symbol;
            std::string text;
            bool isGenericClassDecl;
        };

        SmallVector<StringRef> declaredSymbols;
        SmallVector<LibraryDeclarations> pendingDeclarations;
        // the classes the declarations below declare are the library's (their layout is checked as it loads)
        MLIRValueGuard<std::string> currentDynamicLibraryGuard(currentDynamicLibrary);
        currentDynamicLibrary = canonicalPath;
        auto addDeclarations = [&](std::string declSymbol, StringRef text, bool isGenericClassDecl) {
            if (text.empty() || emittedFiles.contains(declSymbol) || declSymbolsInProgress.contains(declSymbol))
            {
                return;
            }

            auto symbol = StringRef(declSymbol).copy(stringAllocator);
            declaredSymbols.push_back(symbol);

            std::string declText = text.str();
            if (dynamic)
            {
                // TODO: use option variable instead of "this hack"
                declText = MLIRHelper::replaceAll(declText.c_str(), "@dllimport", "@dllimport('.')");
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! Shared lib import: \n" << declText << "\n";);

            // a generic class's declaration (see createGenericClassDeclarationExportGlobalVar) must
            // NOT be parsed with the ".d.ts" filename convention used below for every other kind of
            // declaration: that convention makes the parser mark everything ambient/external
            // regardless of any per-declaration @dllimport marker (see the comment on
            // parsePartialStatements's file_d_ts parameter), which would make the generic's
            // instantiated specializations wrongly look like external stubs with no compilable
            // body - they need to be treated as ordinary, fully-compilable local source instead.
            pendingDeclarations.push_back({symbol, std::move(declText), isGenericClassDecl});
        };

        // Generics first: a declaration elsewhere names their specializations (a field typed
        // `Box<Tree>`) - "generic type Box can't be found". Registering a generic only records
        // it, so one naming a class declared after it is fine.
        for (auto &libraryModule : *libraryModules)
        {
            addDeclarations(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_generic_") + libraryModule.suffix,
                            libraryModule.genericDeclarations, true);
        }

        for (auto &libraryModule : *libraryModules)
        {
            addDeclarations(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_") + libraryModule.suffix,
                            libraryModule.declarations, false);
        }

        while (!pendingDeclarations.empty())
        {
            SmallVector<LibraryDeclarations> notDeclaredYet;
            for (auto &declarations : pendingDeclarations)
            {
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;

                auto importData = convertUTF8toWide(declarations.text);
                if (mlir::failed(
                        parsePartialStatements(importData, genContext, false, !declarations.isGenericClassDecl, true)))
                {
                    notDeclaredYet.push_back(declarations);
                }
            }

            // a pass that declared none of them: what they name is nowhere (its errors are the reason)
            if (notDeclaredYet.size() == pendingDeclarations.size())
            {
                return mlir::failure();
            }

            pendingDeclarations = std::move(notDeclaredYet);
        }

        if (dynamic && mlir::failed(mlirGenCheckLibraryMembers(location, filePath, canonicalPath, *libraryModules, genContext)))
        {
            return mlir::failure();
        }

        // What a library built under own says about its functions (SHARED_LIB_OWN_FACTS). Kept in
        // every model, so MLIRGen emits the same under own as under rc; only own reads it.
        for (auto &libraryModule : *libraryModules)
        {
            if (!libraryModule.ownFacts.empty())
            {
                addImportedOwnNoDrops(libraryModule.ownFacts);
            }
        }

        // only now: an import that failed is tried again on the next pass, and must fail again
        // rather than find itself already done
        emittedFiles.insert(canonicalPath);
        if (!llvm::is_contained(compileOptions.sharedLibraryImports, canonicalPath))
        {
            compileOptions.sharedLibraryImports.push_back(canonicalPath);
            if (!dynamic)
            {
                compileOptions.staticSharedLibraryImports.push_back(canonicalPath);
            }
        }

        for (auto declSymbol : declaredSymbols)
        {
            emittedFiles.insert(declSymbol);
        }

        return mlir::success();
    }

    // The program reads a library class's fields at the offsets it was compiled with: when the library loads, a
    // constructor after the one loading it checks each class's member table there against the program's view of it
    // (ts.CheckMembers, MemberTableCheck.h). A library built before tables were has no `// @members` line: not
    // checked, and said so.
    mlir::LogicalResult MLIRGenImpl::mlirGenCheckLibraryMembers(mlir::Location location, StringRef filePath,
                                                                StringRef canonicalPath,
                                                                ArrayRef<LibraryModuleDeclarations> libraryModules,
                                                                const GenContext &genContext)
    {
        SmallVector<ClassInfo::TypePtr> libraryClasses;
        for (auto &classInfo : dynamicImportClasses)
        {
            if (dynamicImportClassLibrary.lookup(classInfo->fullName) == canonicalPath)
            {
                libraryClasses.push_back(classInfo);
            }
        }
        if (libraryClasses.empty())
        {
            return mlir::success();
        }

        auto marked = llvm::all_of(libraryModules, [](auto &libraryModule) {
            return libraryModule.declarations.empty() || StringRef(libraryModule.declarations).contains(MEMBERS_MARKER);
        });
        // built before member tables, its class vtables have no slot for one: every virtual call into them would
        // land one slot off
        if (!marked)
        {
            emitError(location) << TSLANG_CODE(20702) << "shared library '" << filePath
                                << "' was built by an older tslang (its classes have no member tables): build it again with this tslang";
            return mlir::failure();
        }

        // the program's view of each class (MEMBERS_EXPECTED_NAME)
        for (auto &classInfo : libraryClasses)
        {
            makeMemberTable(location, classInfo, genContext, true);
        }

        mlir::OpBuilder::InsertionGuard insertGuard(builder);
        auto name = MLIRHelper::getAnonymousName(location, ".lc", "");
        auto fullName = getFullNamespaceName(name);
        auto funcType = getFunctionType({}, {}, false);
        if (mlir::failed(mlirGenFunctionBody(location, name, fullName, funcType,
            [&](mlir::Location location, const GenContext &genContext) {
                auto stringOf = [&](StringRef text) -> mlir::Value {
                    auto literal = mlirGenStringValue(location, text.str());
                    return V(cast(location, getStringType(), V(literal), genContext));
                };
                auto symbolOf = [&](StringRef symbol) -> mlir::Value {
                    return builder.create<mlir_ts::SearchForAddressOfSymbolOp>(location, getOpaqueType(), stringOf(symbol));
                };

                for (auto &classInfo : libraryClasses)
                {
                    auto expectedRef = builder.create<mlir_ts::AddressOfOp>(
                        location, mlir_ts::RefType::get(getMemberTableHeaderType()),
                        concat(classInfo->fullName, MEMBERS_EXPECTED_NAME), ::mlir::IntegerAttr());
                    auto expected = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), expectedRef);
                    auto actual = symbolOf(concat(classInfo->fullName, MEMBERS_NAME));
                    auto actualSize = symbolOf(concat(classInfo->fullName, SIZE_NAME));
                    auto expectedSize = builder.create<mlir_ts::SizeOfOp>(location, builder.getIndexType(),
                                                                          classInfo->classType.getStorageType());
                    builder.create<mlir_ts::CheckMembersOp>(location, expected, actual, stringOf(filePath),
                                                            stringOf(classInfo->fullName), expectedSize, actualSize);
                }

                return mlir::success();
            }, genContext)))
        {
            return mlir::failure();
        }

        // after the constructor loading the library (the same band, made after it)
        addGlobalConstructor(location, fullName);
        return mlir::success();
    }

    std::string MLIRGenImpl::importLibraryPath(StringRef specifier)
    {
        // The library is named as the target names it, as --emit=dll does (utils.cpp): the path is
        // also what the program loads at run time, so a host's naming would not be found there.
        auto targetIsWindows = llvm::Triple(compileOptions.moduleTargetTriple).getOS() == llvm::Triple::Win32;

        std::string fullPath;
        fullPath += specifier;
        if (!targetIsWindows)
        {
            // rebuild file path
            auto fileName = sys::path::filename(specifier);
            auto path = specifier.substr(0, specifier.size() - fileName.size());
            fullPath = path;
            fullPath += "lib";
            fullPath += fileName;
        }

        if (sys::path::extension(fullPath) == "")
        {
            fullPath += targetIsWindows ? ".dll" : ".so";
        }

        // a module's source named with its extension (`import b = require("./b.json")`) is no library: as one, the
        // JSON file was loaded as a DLL ("Can't open: Unknown error (0xC1)", TSLANG 191)
        auto extension = sys::path::extension(fullPath);
        if (extension != ".dll" && extension != ".so" && extension != ".dylib")
        {
            return std::string();
        }

        return fullPath;
    }

    // What a source module's top-level imports name, read from its text once (moduleImportsCache). A file named by an
    // import seen before (moduleImportPaths) is read by the parse that import makes.
    MLIRGenImpl::ModuleImports &MLIRGenImpl::moduleImportsOf(mlir::Location location, const std::string &file)
    {
        auto &importPaths = moduleImportPaths;
        auto cached = moduleImportsCache.find(file);
        if (cached != moduleImportsCache.end())
        {
            return cached->second;
        }

        ModuleImports imports;
        // A module the JIT cache declares: its manifest lists the modules and libraries it reaches, so its
        // text is not parsed (all of it was, for every module of the program, on each recompile)
        auto declared = compileOptions.moduleDeclarations.find(file);
        if (declared != compileOptions.moduleDeclarations.end())
        {
            imports.sources = declared->second.imports;
            for (auto &[library, dynamic] : declared->second.libraries)
            {
                imports.libraries.push_back({library, dynamic});
            }
        }
        // a file that does not open is the import's to report
        else if (sys::fs::exists(file) && !StringRef(file).ends_with(".d.ts"))
        {
            // The parse the import itself uses (parsedImports): read here first, it was parsed a second time
            // when the module was imported, every module reached so, in every compile. Only read: one already
            // parsed may be being generated (an import cycle), so it is not marked unprocessed. A file
            // named by no import seen here (a module the JIT cache declares lists it) is parsed on its own,
            // under its canonical path, as before. The file's own imports are named from its directory, as
            // generating it names them (SourceFileScope), so each is the path its import will parse it by.
            SourceFile source;
            MLIRValueGuard<llvm::StringRef> fileNameGuard(mainSourceFileName);
            auto importPath = importPaths.find(file);
            auto namedFromOwnDirectory = importPath != importPaths.end();
            if (namedFromOwnDirectory)
            {
                auto parsed = parsedImports.find(file);
                source = parsed != parsedImports.end() ? parsed->second.first
                                                       : loadImportFile(location, importPath->second, file).first;
                // as SourceFileScope names it; after the parse, which looks for referenced files beside the
                // main file too
                if (source)
                {
                    mainSourceFileName = llvm::StringRef(convertWideToUTF8(source->fileName)).copy(stringAllocator);
                }
            }
            else
            {
                source = loadIncludeFile(location, file).first;
            }

            if (source)
            {
                for (auto statement : source->statements)
                {
                    if (statement != SyntaxKind::ImportDeclaration)
                    {
                        continue;
                    }

                    auto importDeclaration = statement.as<ImportDeclaration>();
                    if (importDeclaration->moduleSpecifier != SyntaxKind::StringLiteral)
                    {
                        continue;
                    }

                    auto specifier = convertWideToUTF8(importDeclaration->moduleSpecifier.as<ts::StringLiteral>()->text);
                    auto libraryPath = importLibraryPath(specifier);
                    if (existsImportAt(libraryPath))
                    {
                        imports.libraries.push_back({libraryPath, !MLIRHelper::hasDecorator(importDeclaration, "static")});
                    }
                    else
                    {
                        auto sourcePath = includeFilePath(specifier);
                        auto canonical = canonicalFilePath(sourcePath);
                        // (a path named from another file's directory is not the one its import parses by)
                        if (namedFromOwnDirectory)
                        {
                            importPaths.try_emplace(canonical, sourcePath);
                        }

                        imports.sources.push_back(canonical);
                    }
                }
            }
        }

        return moduleImportsCache.insert({file, std::move(imports)}).first->second;
    }

    // How deep the module's imports go: 0 with no import of a source module, else one more than the deepest of them. An
    // object compiled on its own (--emit=obj) runs its top-level code by that (tslang.cpp, constructorOrder), so an
    // importer's runs after that of the modules it imports, whichever order the objects are linked in. A module back in
    // a cycle counts as none.
    int MLIRGenImpl::importDepthOf(mlir::Location location, const std::string &file, llvm::StringSet<> &onPath,
                                   llvm::StringMap<int> &depths)
    {
        if (auto known = depths.find(file); known != depths.end())
        {
            return known->second;
        }

        if (!onPath.insert(file).second)
        {
            return -1;
        }

        auto depth = 0;
        auto sources = moduleImportsOf(location, file).sources;
        for (auto &source : sources)
        {
            depth = std::max(depth, importDepthOf(location, source, onPath, depths) + 1);
        }

        onPath.erase(file);
        depths[file] = depth;
        return depth;
    }

    std::optional<MLIRGenImpl::ImportedLibrary> MLIRGenImpl::libraryHoldingModule(mlir::Location location, StringRef fullPath,
                                                                                ArrayRef<std::string> declSymbols)
    {
        auto libraryHolds = [&](StringRef libraryPath) {
            auto cached = libraryDeclSymbolsCache.find(libraryPath);
            if (cached == libraryDeclSymbolsCache.end())
            {
                // the modules the file beside it declares, named as mlirGenImportSharedLib names them
                llvm::StringSet<> declSymbolsOfLibrary;
                if (auto buffer = llvm::MemoryBuffer::getFile(libraryDeclarationsPath(libraryPath)))
                {
                    if (auto libraryModules = parseLibraryDeclarations((*buffer)->getBuffer()))
                    {
                        for (auto &libraryModule : *libraryModules)
                        {
                            if (!libraryModule.declarations.empty())
                            {
                                declSymbolsOfLibrary.insert(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_") +
                                                            libraryModule.suffix);
                            }

                            if (!libraryModule.genericDeclarations.empty())
                            {
                                declSymbolsOfLibrary.insert(std::string(SHARED_LIB_DECLARATIONS_2UNDERSCORE "_generic_") +
                                                            libraryModule.suffix);
                            }
                        }
                    }
                }

                cached = libraryDeclSymbolsCache.insert({libraryPath, std::move(declSymbolsOfLibrary)}).first;
            }

            return llvm::any_of(declSymbols, [&](const std::string &symbol) { return cached->second.contains(symbol); });
        };

        // every source module reached through imports, each read once (moduleImportsCache)
        llvm::StringSet<> visited;
        SmallVector<std::string> pending{canonicalFilePath(fullPath)};
        auto &importPaths = moduleImportPaths;
        importPaths.try_emplace(pending.front(), fullPath.str());
        while (!pending.empty())
        {
            auto file = pending.pop_back_val();
            if (!visited.insert(file).second)
            {
                continue;
            }

            auto &imports = moduleImportsOf(location, file);
            for (auto &library : imports.libraries)
            {
                if (libraryHolds(library.path))
                {
                    return library;
                }
            }

            pending.append(imports.sources.begin(), imports.sources.end());
        }

        return std::nullopt;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ImportDeclaration importDeclarationAST, const GenContext &genContext)
    {
        auto location = loc(importDeclarationAST);

        auto result = mlirGen(importDeclarationAST->moduleSpecifier, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto modulePath = V(result);

        auto constantOp = modulePath.getDefiningOp<mlir_ts::ConstantOp>();
        assert(constantOp);
        auto valueAttr = mlir::cast<mlir::StringAttr>(constantOp.getValueAttr());

        auto stringVal = valueAttr.getValue();

        // `import ... from "m"` of a `declare module "m" { ... }` the program has: each name is the module's, as
        // `import x = m.a` makes it, and no file is looked for (it was "can't open file: m.ts", TSLANG 191)
        if (isAmbientModuleImport(stringVal))
        {
            auto importClause = importDeclarationAST->importClause;
            if (!importClause)
            {
                return mlir::success();
            }

            if (importClause->name &&
                mlir::failed(bindAmbientModuleImport(location, stringVal, MLIRHelper::getName(importClause->name), "default", genContext)))
            {
                return mlir::failure();
            }

            if (auto namedBindings = importClause->namedBindings)
            {
                if (namedBindings == SyntaxKind::NamespaceImport)
                {
                    return bindAmbientModuleImport(location, stringVal, MLIRHelper::getName(namedBindings.as<NamespaceImport>()->name),
                                                   StringRef(), genContext);
                }

                if (namedBindings == SyntaxKind::NamedImports)
                {
                    for (auto element : namedBindings.as<NamedImports>()->elements)
                    {
                        auto member = MLIRHelper::getName(element->propertyName ? element->propertyName : element->name);
                        if (mlir::failed(bindAmbientModuleImport(location, stringVal, MLIRHelper::getName(element->name), member, genContext)))
                        {
                            return mlir::failure();
                        }
                    }
                }
            }

            return mlir::success();
        }

        auto fullPath = importLibraryPath(stringVal);
        if (existsImportAt(fullPath))
        {
            //auto dynamic = MLIRHelper::hasDecorator(importDeclarationAST, "dynamic");
            auto dynamic = !MLIRHelper::hasDecorator(importDeclarationAST, "static");

            // this is shared lib.
            if (mlir::failed(mlirGenImportSharedLib(location, fullPath, dynamic, genContext)))
            {
                return mlir::failure();
            }
        }
        else if (mlir::failed(mlirGenInclude(location, stringVal, genContext)))
        {
            return mlir::failure();
        }

        // what the import names is the module's, bound to the name here in this module alone (#1577); a script's names
        // and a .d.ts's are at the top, found there
        if (auto modules = importedModules(stringVal); !modules.empty())
        {
            return bindImportClause(importDeclarationAST->importClause, modules,
                                    canonicalFilePath(includeFilePath(stringVal)));
        }

        // `import x from "./m"`: x is another name for m's default export, read when m was loaded
        // (lowerDefaultExports). Without one, x is left to name what m declares by that name.
        if (auto importClause = importDeclarationAST->importClause; importClause && importClause->name)
        {
            auto defaultExport = defaultExportByFile.find(canonicalFilePath(includeFilePath(stringVal)));
            if (defaultExport != defaultExportByFile.end())
            {
                auto alias = MLIRHelper::getName(importClause->name, stringAllocator);
                bindTopLevelName(alias, defaultExport->second);
            }
        }

        // `import * as x from "./m"` of a module that says `export = X`: x is X, as `import x = require("./m")` makes it
        // (TSLANG 191)
        if (auto importClause = importDeclarationAST->importClause;
            importClause && importClause->namedBindings && importClause->namedBindings == SyntaxKind::NamespaceImport)
        {
            auto exportEquals = exportEqualsByFile.find(canonicalFilePath(includeFilePath(stringVal)));
            if (exportEquals != exportEqualsByFile.end())
            {
                auto alias = MLIRHelper::getName(importClause->namedBindings.as<NamespaceImport>()->name, stringAllocator);
                bindTopLevelName(alias, exportEquals->second);
                return mlir::success();
            }
        }

        return mlirGenImportBindings(importDeclarationAST->importClause);
    }

    // A module's names, made names of the one importing it, which is being generated (currentNamespace). A bare `import
    // "./m"` makes every one of them visible (USER RULING on #1577), after what the importer declares or imports by name.
    mlir::LogicalResult MLIRGenImpl::bindImportClause(ImportClause importClause, ArrayRef<NamespaceInfo::TypePtr> modules,
                                                      StringRef canonicalPath)
    {
        if (!importClause)
        {
            openModules(modules);
            return mlir::success();
        }

        if (importClause->name)
        {
            // (a module with no default export: what it declares by the name)
            auto name = MLIRHelper::getName(importClause->name);
            auto defaultExport = defaultExportByFile.find(canonicalPath);
            bindImport(name, modules, defaultExport != defaultExportByFile.end() ? StringRef(defaultExport->second) : StringRef(name));
        }

        auto namedBindings = importClause->namedBindings;
        if (!namedBindings)
        {
            return mlir::success();
        }

        if (namedBindings == SyntaxKind::NamespaceImport)
        {
            // `import * as x` of a module that says `export = X`: x is X (TSLANG 191)
            auto name = MLIRHelper::getName(namedBindings.as<NamespaceImport>()->name);
            if (auto exportEquals = exportEqualsByFile.find(canonicalPath); exportEquals != exportEqualsByFile.end())
            {
                bindImport(name, modules, exportEquals->second);
            }
            else
            {
                nameModules(name, modules);
            }
        }
        else if (namedBindings == SyntaxKind::NamedImports)
        {
            auto defaultExport = defaultExportByFile.find(canonicalPath);
            for (auto element : namedBindings.as<NamedImports>()->elements)
            {
                auto member = MLIRHelper::getName(element->propertyName ? element->propertyName : element->name);
                if (member == "default" && defaultExport != defaultExportByFile.end())
                {
                    member = defaultExport->second;
                }

                bindImport(MLIRHelper::getName(element->name), modules, member);
            }
        }

        return mlir::success();
    }

    void MLIRGenImpl::openModules(ArrayRef<NamespaceInfo::TypePtr> modules)
    {
        for (auto &module : modules)
        {
            if (module != currentNamespace && !llvm::is_contained(currentNamespace->openModules, module))
            {
                currentNamespace->openModules.push_back(module);
            }
        }
    }

    // `import * as M`: M is the module's namespace; of a library of several modules, one that has the names of each
    void MLIRGenImpl::nameModules(StringRef name, ArrayRef<NamespaceInfo::TypePtr> modules)
    {
        if (modules.size() == 1)
        {
            getNamespaceMap()[name] = modules.front();
            return;
        }

        MLIRNamespaceGuard nsGuard(currentNamespace);
        registerNamespace(name);
        openModules(modules);
    }

    // What follows is for a file that is no module of its own - a script, a .d.ts: its declarations are generated at
    // the top level, whatever the import names, so `import { a }` and `import './m'` need
    // nothing more. `import { a as b }` makes b another name for a. `import * as M` makes M a
    // namespace of its own with nothing in it: a name looked for in it is then looked for at the
    // top level (resolveIdentifier, resolveTypeByName), which is where the module's declarations
    // are, and M.a is the module's a. Symbol names do not change, so the module's own object
    // file still provides the bodies. M.x also finds a top-level x of another file; code that
    // TypeScript accepts means the same.
    mlir::LogicalResult MLIRGenImpl::mlirGenImportBindings(ImportClause importClause)
    {
        if (!importClause || !importClause->namedBindings)
        {
            return mlir::success();
        }

        auto namedBindings = importClause->namedBindings;
        if (namedBindings == SyntaxKind::NamespaceImport)
        {
            auto namespaceName = MLIRHelper::getName(namedBindings.as<NamespaceImport>()->name, stringAllocator);
            MLIRNamespaceGuard nsGuard(currentNamespace);
            registerNamespace(namespaceName);
            currentNamespace->isModuleImport = true;
            return mlir::success();
        }

        if (namedBindings == SyntaxKind::NamedImports)
        {
            for (auto element : namedBindings.as<NamedImports>()->elements)
            {
                if (!element->propertyName)
                {
                    continue;
                }

                auto target = MLIRHelper::getName(element->propertyName, stringAllocator);
                auto alias = MLIRHelper::getName(element->name, stringAllocator);
                bindTopLevelName(alias, target);
            }
        }

        return mlir::success();
    }

    // `alias`, in the file being generated, is another name for what is `target` at the top level: a script's or a .d.ts's
    void MLIRGenImpl::bindTopLevelName(StringRef alias, StringRef target)
    {
        if (currentNamespace != rootNamespace)
        {
            // (also where they are the same: the module may declare the name too)
            bindImport(alias, {rootNamespace}, target);
        }
        else if (alias != target)
        {
            getImportAliasMap()[alias.copy(stringAllocator)] = target.copy(stringAllocator);
        }
    }

    StringRef MLIRGenImpl::resolveImportAlias(StringRef name)
    {
        return getImportAliasMap().lookup(name);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenImportModule(mlir::Location location, StringRef modulePath, const GenContext &genContext)
    {
        auto fullPath = importLibraryPath(modulePath);
        if (existsImportAt(fullPath))
        {
            return mlirGenImportSharedLib(location, fullPath, /*dynamic=*/true, genContext);
        }

        return mlirGenInclude(location, modulePath, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::bindAmbientModuleImport(mlir::Location location, StringRef moduleName, StringRef localName,
                                                             StringRef member, const GenContext &genContext)
    {
        // `import localName = moduleName.<what export = names>.<member>`, made as the parser makes it
        NodeFactory nf(NodeFactoryFlags::None);

        // a module declared without a body (`declare module "foo";`): `declare const localName: any;`
        if (ambientModuleExportEquals.lookup(moduleName) == "*")
        {
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(nf.createVariableDeclaration(nf.createIdentifier(convertUTF8toWide(localName.str())), undefined,
                                                                nf.createToken(SyntaxKind::AnyKeyword), undefined));
            ModifiersArray modifiers;
            modifiers.push_back(nf.createToken(SyntaxKind::DeclareKeyword));
            auto statement = nf.createVariableStatement(modifiers, nf.createVariableDeclarationList(declarations, NodeFlags::Const));
            return mlirGen(statement.as<Statement>(), genContext);
        }
        EntityName reference = nf.createIdentifier(convertUTF8toWide(moduleName.str()));
        auto exportEquals = ambientModuleExportEquals.lookup(moduleName);
        std::string path;
        if (member.empty())
        {
            path = exportEquals;
        }
        else if (member == "default")
        {
            path = exportEquals.empty() ? std::string("default") : exportEquals;
        }
        else
        {
            path = exportEquals.empty() ? member.str() : exportEquals + "." + member.str();
        }

        // a class or a namespace of the module (or the module itself), by its full name: the name is that one. The module
        // may be generated after the import (`declare module "a" { import b = require("b"); }` before `declare module
        // "b"`); a name it gives is looked up when it is used. (Resolved as an expression, `b.b` of a local `b` named
        // as the module found the local.)
        auto fullName = path.empty() ? moduleName.str() : moduleName.str() + "." + path;
        auto moduleGenerated = getNamespaceByFullName(moduleName) != nullptr;
        if (getClassInfoByFullName(fullName) || getNamespaceByFullName(fullName) || !moduleGenerated)
        {
            getImportEqualsMap()[StringRef(localName).copy(stringAllocator)] = StringRef(fullName).copy(stringAllocator);
            return mlir::success();
        }

        SmallVector<StringRef> parts;
        StringRef(path).split(parts, '.', -1, false);
        for (auto part : parts)
        {
            reference = nf.createQualifiedName(reference, nf.createIdentifier(convertUTF8toWide(part.str())));
        }

        // a type the module declares (an interface, a type alias): the name is that type
        if (!parts.empty())
        {
            auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
            NodeArray<TypeNode> noTypeArguments;
            auto typeReference = nf.createTypeReferenceNode(reference, noTypeArguments);
            GenContext typeGenContext(genContext);
            typeGenContext.allowPartialResolve = true;
            mlir::Type type;
            {
                // (the module's name, not the importer's: `import T = require("T")` in a module has made T the type)
                MLIRNamespaceGuard atRoot(currentNamespace);
                currentNamespace = rootNamespace;
                type = getType(typeReference, typeGenContext);
            }

            if (genContext.postponedMessages)
            {
                rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
            }

            // (an interface, or a type alias of the namespace that holds it: a function's name is a type too, its own)
            std::string holder = moduleName.str();
            for (auto part : ArrayRef<StringRef>(parts).drop_back())
            {
                holder += "." + part.str();
            }

            auto holderNamespace = getNamespaceByFullName(holder);
            auto isTypeAlias = holderNamespace && holderNamespace->typeAliasMap.count(parts.back());
            if (type && (isa<mlir_ts::InterfaceType>(type) || isTypeAlias))
            {
                getTypeAliasMap()[StringRef(localName).copy(stringAllocator)] = {type, undefined};
                return mlir::success();
            }
        }

        NodeArray<ModifierLike> modifiers;
        auto declaration = nf.createImportEqualsDeclaration(modifiers, false, nf.createIdentifier(convertUTF8toWide(localName.str())),
                                                            reference);
        return mlirGen(declaration, genContext);
    }

    // `export { a, b as c }`: the file's own a and b are exported (lowerDefaultExports marked them); c is another name
    // for b, as `import { b as c }` makes it. `export { a, b as c } from "./m"` and `export * from "./m"` are m's
    // declarations, made names of this module's namespace, where its importers look for them (NamespaceInfo::importBindings
    // and openModules, #1577). `export * as ns from "./m"` is ns, as
    // `import * as ns` makes it. They were "'export { ... }' and 'export ... from' statements are not supported"
    // (TSLANG 191).
    mlir::LogicalResult MLIRGenImpl::mlirGenExportDeclaration(ExportDeclaration exportDeclarationAST, const GenContext &genContext)
    {
        auto location = loc(exportDeclarationAST);
        std::string defaultOfModule;
        if (auto moduleSpecifier = exportDeclarationAST->moduleSpecifier)
        {
            if (moduleSpecifier != SyntaxKind::StringLiteral)
            {
                emitError(loc(moduleSpecifier)) << TSLANG_CODE(20703) << "the module of 'export ... from' must be a string literal";
                return mlir::failure();
            }

            auto modulePath = convertWideToUTF8(moduleSpecifier.as<ts::StringLiteral>()->text);
            if (mlir::failed(mlirGenImportModule(location, modulePath, genContext)))
            {
                return mlir::failure();
            }

            auto defaultExport = defaultExportByFile.find(canonicalFilePath(includeFilePath(modulePath)));
            if (defaultExport != defaultExportByFile.end())
            {
                defaultOfModule = defaultExport->second;
            }

            // the names are this module's to give, in its namespace: its importers find them there (#1577)
            if (auto modules = importedModules(modulePath); !modules.empty())
            {
                auto exportClause = exportDeclarationAST->exportClause;
                if (!exportClause)
                {
                    openModules(modules);
                }
                else if (exportClause == SyntaxKind::NamespaceExport)
                {
                    nameModules(MLIRHelper::getName(exportClause.as<NamespaceExport>()->name), modules);
                }
                else if (exportClause == SyntaxKind::NamedExports)
                {
                    for (auto element : exportClause.as<NamedExports>()->elements)
                    {
                        auto member = MLIRHelper::getName(element->propertyName ? element->propertyName : element->name);
                        auto name = MLIRHelper::getName(element->name);
                        if (member == "default" && !defaultOfModule.empty())
                        {
                            member = defaultOfModule;
                        }

                        // (as this module's default export it goes by the name it has: defaultExportByFile)
                        bindImport(name == "default" ? member : name, modules, member);
                    }
                }

                return mlir::success();
            }
        }

        auto exportClause = exportDeclarationAST->exportClause;
        if (!exportClause)
        {
            // `export * from "./m"`
            return mlir::success();
        }

        if (exportClause == SyntaxKind::NamespaceExport)
        {
            auto namespaceName = MLIRHelper::getName(exportClause.as<NamespaceExport>()->name, stringAllocator);
            MLIRNamespaceGuard nsGuard(currentNamespace);
            registerNamespace(namespaceName);
            currentNamespace->isModuleImport = true;
            return mlir::success();
        }

        if (exportClause == SyntaxKind::NamedExports)
        {
            for (auto element : exportClause.as<NamedExports>()->elements)
            {
                auto target = MLIRHelper::getName(element->propertyName ? element->propertyName : element->name, stringAllocator);
                auto alias = MLIRHelper::getName(element->name, stringAllocator);
                // `export { default } from "./m"`, `export { default as X } from "./m"`: m's default export
                if (target == "default" && !defaultOfModule.empty())
                {
                    target = StringRef(defaultOfModule).copy(stringAllocator);
                }

                if (alias == target || alias == "default")
                {
                    continue;
                }

                // (a script's or a .d.ts's name, or one of this file)
                if (exportDeclarationAST->moduleSpecifier)
                {
                    bindTopLevelName(alias, target);
                }
                else
                {
                    getImportAliasMap()[alias] = target;
                }
            }
        }

        return mlir::success();
    }

} // namespace mlirgen
} // namespace typescript

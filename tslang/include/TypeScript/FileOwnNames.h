#ifndef TYPESCRIPT_FILEOWNNAMES_H_
#define TYPESCRIPT_FILEOWNNAMES_H_

#include "TypeScript/MLIRLogic/MLIRHelper.h"
#include "TypeScript/VisitorAST.h"

#include "node_factory.h"
#include "parser_types.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringExtras.h"

#include <functional>
#include <string>
#include <vector>

namespace typescript
{

// The names a file declares for itself, where a module it imports declares them too (#1542):
//
//   import { used } from "./lib";      // lib.ts: export const used = 5; export const x = [1, 2];
//   const x = ["mine"];
//
// An imported module's declarations are generated at the importing module's top level, so the two `x` were one symbol.
// Such a name of the file, one it does not export, is given another right after the file is parsed (`x$<number>`),
// everywhere in the file: a local or a parameter of that name is renamed with it, so each use still means what it
// meant. What is not a name of a scope is left: members, labels, the property `x` of `{ x }`, which is made `{ x: x$1 }`.
class FileOwnNames
{
    ts::NodeFactory nf{ts::NodeFactoryFlags::None};

    static bool isWordCharacter(char c)
    {
        return llvm::isAlnum(c) || c == '_' || c == '$' || (c & 0x80);
    }

  public:
    // What a module's text declares at its top level and the modules it names, read without parsing it: a declaration
    // is one at the start of a line.
    static void scanText(llvm::StringRef text, llvm::StringSet<> &names, std::vector<std::string> &imports)
    {
        while (!text.empty())
        {
            auto [line, rest] = text.split('\n');
            text = rest;

            auto isImport = line.starts_with("import") || line.starts_with("export") || line.starts_with("}");
            if (isImport)
            {
                for (llvm::StringRef word : {"from", "import", "require"})
                {
                    for (auto at = line.find(word); at != llvm::StringRef::npos; at = line.find(word, at + 1))
                    {
                        auto after = line.substr(at + word.size()).ltrim(" \t(");
                        if (after.empty() || (after.front() != '"' && after.front() != '\''))
                        {
                            continue;
                        }

                        auto end = after.find(after.front(), 1);
                        if (end != llvm::StringRef::npos)
                        {
                            imports.push_back(after.slice(1, end).str());
                        }
                    }
                }
            }

            auto takeWord = [&]() {
                auto word = line.take_while(isWordCharacter);
                line = line.drop_front(word.size()).ltrim(" \t*");
                return word;
            };

            // `export declare const x`: the words before the name say it is a declaration
            auto isDeclaration = false;
            for (auto word = takeWord(); !word.empty(); word = takeWord())
            {
                if (word == "const" || word == "let" || word == "var" || word == "function" || word == "class" ||
                    word == "interface" || word == "type" || word == "enum" || word == "namespace" || word == "module")
                {
                    isDeclaration = true;
                }
                else if (isDeclaration)
                {
                    names.insert(word);
                    break;
                }
                else if (word != "export" && word != "declare" && word != "default" && word != "async" && word != "abstract")
                {
                    break;
                }
            }
        }
    }

  private:
    static void addBindingNames(ts::Node name, llvm::StringSet<> &names)
    {
        if (name == SyntaxKind::Identifier)
        {
            names.insert(MLIRHelper::getName(name));
            return;
        }

        FilterVisitorAST<ts::BindingElement> visitor(SyntaxKind::BindingElement, [&](auto element) {
            ts::Node elementName = element->name;
            if (elementName == SyntaxKind::Identifier)
            {
                names.insert(MLIRHelper::getName(elementName));
            }
        });
        visitor.visit(name);
    }

    static bool hasModifier(ts::Node node, SyntaxKind kind)
    {
        return llvm::any_of(node->modifiers, [&](auto modifier) { return modifier == kind; });
    }

    // the names `statement` declares (each read through its own node type: their layouts differ)
    static void declaredNames(ts::Statement statement, llvm::StringSet<> &names)
    {
        switch ((SyntaxKind)statement)
        {
        case SyntaxKind::VariableStatement:
            for (auto declaration : statement.as<ts::VariableStatement>()->declarationList->declarations)
            {
                addBindingNames(declaration->name, names);
            }
            break;
        case SyntaxKind::FunctionDeclaration:
            if (auto name = statement.as<ts::FunctionDeclaration>()->name)
            {
                addBindingNames(name, names);
            }
            break;
        case SyntaxKind::ClassDeclaration:
            if (auto name = statement.as<ts::ClassDeclaration>()->name)
            {
                addBindingNames(name, names);
            }
            break;
        case SyntaxKind::InterfaceDeclaration:
            addBindingNames(statement.as<ts::InterfaceDeclaration>()->name, names);
            break;
        case SyntaxKind::TypeAliasDeclaration:
            addBindingNames(statement.as<ts::TypeAliasDeclaration>()->name, names);
            break;
        case SyntaxKind::EnumDeclaration:
            addBindingNames(statement.as<ts::EnumDeclaration>()->name, names);
            break;
        default:
            break;
        }
    }

  public:
    // the names the file declares at its top level that may be given another: not exported, not a symbol of a library
    // (`declare`, a decorator that names one), and not a member's name as well, which is used as `N.x` too
    static llvm::StringSet<> privateNames(ts::SourceFile sourceFile)
    {
        llvm::StringSet<> names;
        llvm::StringSet<> kept;
        kept.insert("main");
        for (auto statement : sourceFile->statements)
        {
            auto isKept = hasModifier(statement, SyntaxKind::ExportKeyword) || hasModifier(statement, SyntaxKind::DeclareKeyword) ||
                          (statement == SyntaxKind::FunctionDeclaration && hasModifier(statement, SyntaxKind::Decorator));
            declaredNames(statement, isKept ? kept : names);

            // (an import's own names, `export { x }`, `export default x`)
            if (statement == SyntaxKind::ImportDeclaration || statement == SyntaxKind::ImportEqualsDeclaration ||
                statement == SyntaxKind::ExportDeclaration || statement == SyntaxKind::ExportAssignment ||
                statement == SyntaxKind::ModuleDeclaration)
            {
                FilterVisitorAST<ts::Identifier> visitor(SyntaxKind::Identifier,
                                                         [&](auto identifier) {
                    if (statement != SyntaxKind::ModuleDeclaration)
                    {
                        kept.insert(MLIRHelper::getName(identifier));
                    }
                });
                visitor.visit(statement);
            }

            if (statement == SyntaxKind::ModuleDeclaration)
            {
                ts::Node name = statement.as<ts::ModuleDeclaration>()->name;
                if (name == SyntaxKind::Identifier)
                {
                    kept.insert(MLIRHelper::getName(name));
                }
            }
        }

        if (names.empty())
        {
            return names;
        }

        VisitorAST members([&](ts::Node node) {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::WithStatement:
                names.clear();
                break;
            case SyntaxKind::ModuleBlock:
                for (auto statement : node.as<ts::ModuleBlock>()->statements)
                {
                    declaredNames(statement, kept);
                    if (statement == SyntaxKind::ModuleDeclaration)
                    {
                        ts::Node name = statement.as<ts::ModuleDeclaration>()->name;
                        if (name == SyntaxKind::Identifier)
                        {
                            kept.insert(MLIRHelper::getName(name));
                        }
                    }
                }
                break;
            case SyntaxKind::EnumMember: {
                ts::Node name = node.as<ts::EnumMember>()->name;
                if (name == SyntaxKind::Identifier)
                {
                    kept.insert(MLIRHelper::getName(name));
                }
                break;
            }
            case SyntaxKind::Parameter:
                // `constructor(private x: number)` declares a member
                if (!node->modifiers.empty())
                {
                    addBindingNames(node.as<ts::ParameterDeclaration>()->name, kept);
                }
                break;
            default:
                break;
            }
        });
        members.visit(sourceFile);

        for (auto &name : kept)
        {
            names.erase(name.getKey());
        }

        return names;
    }

    // `names`, each made `<name><suffix>` everywhere in the file
    void rename(ts::SourceFile sourceFile, const llvm::StringSet<> &names, const std::string &suffix)
    {
        std::vector<ts::Identifier> renamed;
        std::vector<void *> notNames;
        auto suffixW = convertUTF8toWide(suffix);

        auto isOne = [&](ts::Node node) {
            return node && node == SyntaxKind::Identifier && names.contains(MLIRHelper::getName(node));
        };
        auto leave = [&](ts::Node node) {
            if (isOne(node))
            {
                notNames.push_back(node.operator->());
            }
        };
        auto copyOf = [&](ts::Node node) {
            auto copy = nf.createIdentifier(node.as<ts::Identifier>()->escapedText);
            copy->pos = node->pos;
            copy->_end = node->_end;
            copy->parent = node->parent;
            return copy;
        };

        // `{ x }` is `{ x: x$1 }`, as a value and as a pattern
        FilterVisitorAST<ts::ObjectLiteralExpression> literals(SyntaxKind::ObjectLiteralExpression, [&](auto literal) {
            for (auto &property : literal->properties)
            {
                if (property != SyntaxKind::ShorthandPropertyAssignment)
                {
                    continue;
                }

                auto shorthand = property.template as<ts::ShorthandPropertyAssignment>();
                ts::Node name = shorthand->name;
                if (!isOne(name))
                {
                    continue;
                }

                ts::Expression value = copyOf(name);
                if (shorthand->objectAssignmentInitializer)
                {
                    auto assignment = nf.createBinaryExpression(value, nf.createToken(SyntaxKind::EqualsToken),
                                                                shorthand->objectAssignmentInitializer);
                    assignment->pos = property->pos;
                    assignment->_end = property->_end;
                    value = assignment;
                }

                auto made = nf.createPropertyAssignment(shorthand->name, value);
                made->pos = property->pos;
                made->_end = property->_end;
                made->parent = property->parent;
                property = made;
            }
        });
        literals.visit(sourceFile);

        FilterVisitorAST<ts::ObjectBindingPattern> patterns(SyntaxKind::ObjectBindingPattern, [&](auto pattern) {
            for (auto element : pattern->elements)
            {
                ts::Node name = element->name;
                if (!element->propertyName && !element->dotDotDotToken && isOne(name))
                {
                    element->propertyName = copyOf(name);
                }
            }
        });
        patterns.visit(sourceFile);

        VisitorAST visitor([&](ts::Node node) {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Identifier:
                if (isOne(node))
                {
                    renamed.push_back(node.as<ts::Identifier>());
                }
                break;
            case SyntaxKind::PropertyAccessExpression:
                leave(node.as<ts::PropertyAccessExpression>()->name);
                break;
            case SyntaxKind::QualifiedName:
                leave(node.as<ts::QualifiedName>()->right);
                break;
            case SyntaxKind::PropertyAssignment:
                leave(node.as<ts::PropertyAssignment>()->name);
                break;
            case SyntaxKind::PropertyDeclaration:
                leave(node.as<ts::PropertyDeclaration>()->name);
                break;
            case SyntaxKind::PropertySignature:
                leave(node.as<ts::PropertySignature>()->name);
                break;
            case SyntaxKind::MethodDeclaration:
                leave(node.as<ts::MethodDeclaration>()->name);
                break;
            case SyntaxKind::MethodSignature:
                leave(node.as<ts::MethodSignature>()->name);
                break;
            case SyntaxKind::GetAccessor:
                leave(node.as<ts::GetAccessorDeclaration>()->name);
                break;
            case SyntaxKind::SetAccessor:
                leave(node.as<ts::SetAccessorDeclaration>()->name);
                break;
            case SyntaxKind::BindingElement:
                leave(node.as<ts::BindingElement>()->propertyName);
                break;
            case SyntaxKind::NamedTupleMember:
                leave(node.as<ts::NamedTupleMember>()->name);
                break;
            case SyntaxKind::MetaProperty:
                leave(node.as<ts::MetaProperty>()->name);
                break;
            case SyntaxKind::ImportType:
                leave(node.as<ts::ImportTypeNode>()->qualifier);
                break;
            case SyntaxKind::LabeledStatement:
                leave(node.as<ts::LabeledStatement>()->label);
                break;
            case SyntaxKind::BreakStatement:
                leave(node.as<ts::BreakStatement>()->label);
                break;
            case SyntaxKind::ContinueStatement:
                leave(node.as<ts::ContinueStatement>()->label);
                break;
            case SyntaxKind::JsxAttribute:
                leave(node.as<ts::JsxAttribute>()->name);
                break;
            case SyntaxKind::JsxOpeningElement:
                leaveIntrinsic(node.as<ts::JsxOpeningElement>()->tagName, leave);
                break;
            case SyntaxKind::JsxSelfClosingElement:
                leaveIntrinsic(node.as<ts::JsxSelfClosingElement>()->tagName, leave);
                break;
            case SyntaxKind::JsxClosingElement:
                leaveIntrinsic(node.as<ts::JsxClosingElement>()->tagName, leave);
                break;
            default:
                break;
            }
        });
        visitor.visit(sourceFile);

        llvm::sort(notNames);
        for (auto &identifier : renamed)
        {
            if (!std::binary_search(notNames.begin(), notNames.end(), (void *)identifier.operator->()))
            {
                identifier->escapedText += suffixW;
            }
        }
    }

  private:
    // `<x/>` is the element x, not the file's x
    template <typename F> static void leaveIntrinsic(ts::Node tagName, F leave)
    {
        if (tagName == SyntaxKind::Identifier && llvm::isLower(MLIRHelper::getName(tagName)[0]))
        {
            leave(tagName);
        }
    }
};

} // namespace typescript

#endif // TYPESCRIPT_FILEOWNNAMES_H_

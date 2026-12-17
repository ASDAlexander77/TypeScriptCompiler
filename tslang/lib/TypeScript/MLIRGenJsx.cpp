// JSX (.tsx) code generation of MLIRGenImpl (see MLIRGenImpl.h).
//
// An element is a call of the JSX factory, as tsc emits it for "jsx": "react" (the classic runtime;
// TypeScript's transformers/jsx.ts, ported from its Go port jsxtransforms/jsx.go):
//
//   <div id="a" {...p} on={f}>hi {name}<Item n={1}/></div>
//     => h("div", { id: "a", ...p, on: f }, "hi ", name, h(Item, { n: 1 }))
//   <>a</>
//     => h(Fragment, null, "a")
//
// - The factory is the file's `/** @jsx f */` comment, else --jsx-factory ("jsxFactory" in tsconfig.json),
//   else the default library's `h`; a fragment's tag likewise `@jsxFrag`, --jsx-fragment-factory, `Fragment`.
//   (tsc's default is React.createElement / React.Fragment.)
// - A tag that is a lowercase name or has a `-` is a string ("div"), `a:b` is "a:b"; any other name or a
//   dotted name is the value it names (a component).
// - No attributes: null. An attribute with no value is `true`; a string's entities (&amp;) are decoded.
// - Text is trimmed and joined line by line, as HTML would show it, and its entities decoded; text that is
//   only white space with a line break is no child.
//
// Only the call is made here: what it does and how it is typed is the factory's (its declaration types
// the props and children). The automatic runtime ("jsx": "react-jsx", `@jsxRuntime automatic`) is not
// supported. See docs/jsx.md.

#include "MLIRGenImpl.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "mlir"

namespace typescript
{
namespace mlirgen
{

namespace
{
    struct JsxEntity
    {
        const wchar_t *name;
        uint32_t code;
    };

    // the named entities tsc decodes (HTML 4)
    const JsxEntity jsxEntities[] = {
            {L"quot", 0x0022}, {L"amp", 0x0026}, {L"apos", 0x0027}, {L"lt", 0x003C},
            {L"gt", 0x003E}, {L"nbsp", 0x00A0}, {L"iexcl", 0x00A1}, {L"cent", 0x00A2},
            {L"pound", 0x00A3}, {L"curren", 0x00A4}, {L"yen", 0x00A5}, {L"brvbar", 0x00A6},
            {L"sect", 0x00A7}, {L"uml", 0x00A8}, {L"copy", 0x00A9}, {L"ordf", 0x00AA},
            {L"laquo", 0x00AB}, {L"not", 0x00AC}, {L"shy", 0x00AD}, {L"reg", 0x00AE},
            {L"macr", 0x00AF}, {L"deg", 0x00B0}, {L"plusmn", 0x00B1}, {L"sup2", 0x00B2},
            {L"sup3", 0x00B3}, {L"acute", 0x00B4}, {L"micro", 0x00B5}, {L"para", 0x00B6},
            {L"middot", 0x00B7}, {L"cedil", 0x00B8}, {L"sup1", 0x00B9}, {L"ordm", 0x00BA},
            {L"raquo", 0x00BB}, {L"frac14", 0x00BC}, {L"frac12", 0x00BD}, {L"frac34", 0x00BE},
            {L"iquest", 0x00BF}, {L"Agrave", 0x00C0}, {L"Aacute", 0x00C1}, {L"Acirc", 0x00C2},
            {L"Atilde", 0x00C3}, {L"Auml", 0x00C4}, {L"Aring", 0x00C5}, {L"AElig", 0x00C6},
            {L"Ccedil", 0x00C7}, {L"Egrave", 0x00C8}, {L"Eacute", 0x00C9}, {L"Ecirc", 0x00CA},
            {L"Euml", 0x00CB}, {L"Igrave", 0x00CC}, {L"Iacute", 0x00CD}, {L"Icirc", 0x00CE},
            {L"Iuml", 0x00CF}, {L"ETH", 0x00D0}, {L"Ntilde", 0x00D1}, {L"Ograve", 0x00D2},
            {L"Oacute", 0x00D3}, {L"Ocirc", 0x00D4}, {L"Otilde", 0x00D5}, {L"Ouml", 0x00D6},
            {L"times", 0x00D7}, {L"Oslash", 0x00D8}, {L"Ugrave", 0x00D9}, {L"Uacute", 0x00DA},
            {L"Ucirc", 0x00DB}, {L"Uuml", 0x00DC}, {L"Yacute", 0x00DD}, {L"THORN", 0x00DE},
            {L"szlig", 0x00DF}, {L"agrave", 0x00E0}, {L"aacute", 0x00E1}, {L"acirc", 0x00E2},
            {L"atilde", 0x00E3}, {L"auml", 0x00E4}, {L"aring", 0x00E5}, {L"aelig", 0x00E6},
            {L"ccedil", 0x00E7}, {L"egrave", 0x00E8}, {L"eacute", 0x00E9}, {L"ecirc", 0x00EA},
            {L"euml", 0x00EB}, {L"igrave", 0x00EC}, {L"iacute", 0x00ED}, {L"icirc", 0x00EE},
            {L"iuml", 0x00EF}, {L"eth", 0x00F0}, {L"ntilde", 0x00F1}, {L"ograve", 0x00F2},
            {L"oacute", 0x00F3}, {L"ocirc", 0x00F4}, {L"otilde", 0x00F5}, {L"ouml", 0x00F6},
            {L"divide", 0x00F7}, {L"oslash", 0x00F8}, {L"ugrave", 0x00F9}, {L"uacute", 0x00FA},
            {L"ucirc", 0x00FB}, {L"uuml", 0x00FC}, {L"yacute", 0x00FD}, {L"thorn", 0x00FE},
            {L"yuml", 0x00FF}, {L"OElig", 0x0152}, {L"oelig", 0x0153}, {L"Scaron", 0x0160},
            {L"scaron", 0x0161}, {L"Yuml", 0x0178}, {L"fnof", 0x0192}, {L"circ", 0x02C6},
            {L"tilde", 0x02DC}, {L"Alpha", 0x0391}, {L"Beta", 0x0392}, {L"Gamma", 0x0393},
            {L"Delta", 0x0394}, {L"Epsilon", 0x0395}, {L"Zeta", 0x0396}, {L"Eta", 0x0397},
            {L"Theta", 0x0398}, {L"Iota", 0x0399}, {L"Kappa", 0x039A}, {L"Lambda", 0x039B},
            {L"Mu", 0x039C}, {L"Nu", 0x039D}, {L"Xi", 0x039E}, {L"Omicron", 0x039F},
            {L"Pi", 0x03A0}, {L"Rho", 0x03A1}, {L"Sigma", 0x03A3}, {L"Tau", 0x03A4},
            {L"Upsilon", 0x03A5}, {L"Phi", 0x03A6}, {L"Chi", 0x03A7}, {L"Psi", 0x03A8},
            {L"Omega", 0x03A9}, {L"alpha", 0x03B1}, {L"beta", 0x03B2}, {L"gamma", 0x03B3},
            {L"delta", 0x03B4}, {L"epsilon", 0x03B5}, {L"zeta", 0x03B6}, {L"eta", 0x03B7},
            {L"theta", 0x03B8}, {L"iota", 0x03B9}, {L"kappa", 0x03BA}, {L"lambda", 0x03BB},
            {L"mu", 0x03BC}, {L"nu", 0x03BD}, {L"xi", 0x03BE}, {L"omicron", 0x03BF},
            {L"pi", 0x03C0}, {L"rho", 0x03C1}, {L"sigmaf", 0x03C2}, {L"sigma", 0x03C3},
            {L"tau", 0x03C4}, {L"upsilon", 0x03C5}, {L"phi", 0x03C6}, {L"chi", 0x03C7},
            {L"psi", 0x03C8}, {L"omega", 0x03C9}, {L"thetasym", 0x03D1}, {L"upsih", 0x03D2},
            {L"piv", 0x03D6}, {L"ensp", 0x2002}, {L"emsp", 0x2003}, {L"thinsp", 0x2009},
            {L"zwnj", 0x200C}, {L"zwj", 0x200D}, {L"lrm", 0x200E}, {L"rlm", 0x200F},
            {L"ndash", 0x2013}, {L"mdash", 0x2014}, {L"lsquo", 0x2018}, {L"rsquo", 0x2019},
            {L"sbquo", 0x201A}, {L"ldquo", 0x201C}, {L"rdquo", 0x201D}, {L"bdquo", 0x201E},
            {L"dagger", 0x2020}, {L"Dagger", 0x2021}, {L"bull", 0x2022}, {L"hellip", 0x2026},
            {L"permil", 0x2030}, {L"prime", 0x2032}, {L"Prime", 0x2033}, {L"lsaquo", 0x2039},
            {L"rsaquo", 0x203A}, {L"oline", 0x203E}, {L"frasl", 0x2044}, {L"euro", 0x20AC},
            {L"image", 0x2111}, {L"weierp", 0x2118}, {L"real", 0x211C}, {L"trade", 0x2122},
            {L"alefsym", 0x2135}, {L"larr", 0x2190}, {L"uarr", 0x2191}, {L"rarr", 0x2192},
            {L"darr", 0x2193}, {L"harr", 0x2194}, {L"crarr", 0x21B5}, {L"lArr", 0x21D0},
            {L"uArr", 0x21D1}, {L"rArr", 0x21D2}, {L"dArr", 0x21D3}, {L"hArr", 0x21D4},
            {L"forall", 0x2200}, {L"part", 0x2202}, {L"exist", 0x2203}, {L"empty", 0x2205},
            {L"nabla", 0x2207}, {L"isin", 0x2208}, {L"notin", 0x2209}, {L"ni", 0x220B},
            {L"prod", 0x220F}, {L"sum", 0x2211}, {L"minus", 0x2212}, {L"lowast", 0x2217},
            {L"radic", 0x221A}, {L"prop", 0x221D}, {L"infin", 0x221E}, {L"ang", 0x2220},
            {L"and", 0x2227}, {L"or", 0x2228}, {L"cap", 0x2229}, {L"cup", 0x222A},
            {L"int", 0x222B}, {L"there4", 0x2234}, {L"sim", 0x223C}, {L"cong", 0x2245},
            {L"asymp", 0x2248}, {L"ne", 0x2260}, {L"equiv", 0x2261}, {L"le", 0x2264},
            {L"ge", 0x2265}, {L"sub", 0x2282}, {L"sup", 0x2283}, {L"nsub", 0x2284},
            {L"sube", 0x2286}, {L"supe", 0x2287}, {L"oplus", 0x2295}, {L"otimes", 0x2297},
            {L"perp", 0x22A5}, {L"sdot", 0x22C5}, {L"lceil", 0x2308}, {L"rceil", 0x2309},
            {L"lfloor", 0x230A}, {L"rfloor", 0x230B}, {L"lang", 0x2329}, {L"rang", 0x232A},
            {L"loz", 0x25CA}, {L"spades", 0x2660}, {L"clubs", 0x2663}, {L"hearts", 0x2665},
            {L"diams", 0x2666},
    };

    bool jsxIsLineBreak(uint32_t c)
    {
        return c == '\n' || c == '\r' || c == 0x2028 || c == 0x2029;
    }

    bool jsxIsWhiteSpaceSingleLine(uint32_t c)
    {
        switch (c)
        {
        case ' ':
        case '\t':
        case '\v':
        case '\f':
        case 0x0085:
        case 0x00A0:
        case 0x1680:
        case 0x2000:
        case 0x2001:
        case 0x2002:
        case 0x2003:
        case 0x2004:
        case 0x2005:
        case 0x2006:
        case 0x2007:
        case 0x2008:
        case 0x2009:
        case 0x200A:
        case 0x200B:
        case 0x202F:
        case 0x205F:
        case 0x3000:
        case 0xFEFF:
            return true;
        default:
            return false;
        }
    }

    // a code point in the compiler's wide strings: two UTF-16 units where wchar_t is 16 bits (Windows)
    void jsxAppendCodePoint(string &out, uint32_t cp)
    {
        if (sizeof(wchar_t) == 2 && cp > 0xFFFF)
        {
            cp -= 0x10000;
            out += static_cast<wchar_t>(0xD800 + (cp >> 10));
            out += static_cast<wchar_t>(0xDC00 + (cp & 0x3FF));
            return;
        }

        out += static_cast<wchar_t>(cp);
    }

    // `&name;`, `&#123;`, `&#x7B;`: the code point, or none
    std::optional<uint32_t> jsxDecodeEntity(const string &entity)
    {
        if (entity.empty())
        {
            return std::nullopt;
        }

        if (entity[0] == '#')
        {
            auto digits = entity.substr(1);
            auto base = 10;
            if (!digits.empty() && digits[0] == 'x')
            {
                base = 16;
                digits = digits.substr(1);
            }

            if (digits.empty())
            {
                return std::nullopt;
            }

            uint64_t value = 0;
            for (auto c : digits)
            {
                int digit;
                if (c >= '0' && c <= '9')
                {
                    digit = c - '0';
                }
                else if (base == 16 && c >= 'a' && c <= 'f')
                {
                    digit = c - 'a' + 10;
                }
                else if (base == 16 && c >= 'A' && c <= 'F')
                {
                    digit = c - 'A' + 10;
                }
                else
                {
                    return std::nullopt;
                }

                value = value * base + digit;
                if (value > 0x10FFFF)
                {
                    return std::nullopt;
                }
            }

            return static_cast<uint32_t>(value);
        }

        for (auto &known : jsxEntities)
        {
            if (entity == known.name)
            {
                return known.code;
            }
        }

        return std::nullopt;
    }

    // every entity of the text replaced by what it encodes; what is no entity (`&x;`, `& b`) stays as it is
    string jsxDecodeEntities(const string &text)
    {
        string result;
        size_t i = 0;
        while (i < text.size())
        {
            auto amp = text.find('&', i);
            if (amp == string::npos)
            {
                break;
            }

            result.append(text, i, amp - i);
            auto semi = text.find(';', amp);
            if (semi == string::npos)
            {
                i = amp;
                break;
            }

            // an `&` before the `;` starts the entity again: the text before it is no entity
            auto nextAmp = text.rfind('&', semi);
            if (nextAmp != amp)
            {
                result.append(text, amp, nextAmp - amp);
                amp = nextAmp;
            }

            if (auto code = jsxDecodeEntity(text.substr(amp + 1, semi - amp - 1)))
            {
                jsxAppendCodePoint(result, *code);
            }
            else
            {
                result.append(text, amp, semi + 1 - amp);
            }

            i = semi + 1;
        }

        if (i < text.size())
        {
            result.append(text, i, string::npos);
        }

        return result;
    }

    // tsc's fixupWhitespaceAndDecodeEntities: each line trimmed (the first only at its end, the last only at
    // its start), lines with nothing left dropped, the rest decoded and joined by a space. Empty: no child.
    string jsxFixupWhitespaceAndDecodeEntities(const string &text)
    {
        string acc;
        auto initial = true;
        auto addLine = [&](const string &trimmedLine) {
            if (!initial)
            {
                acc += ' ';
            }

            acc += jsxDecodeEntities(trimmedLine);
            initial = false;
        };

        // the first line keeps its leading white space; -1: no non-white character on the line yet
        long firstNonWhitespace = 0;
        long lastNonWhitespace = -1;
        for (size_t i = 0; i < text.size(); i++)
        {
            auto c = static_cast<uint32_t>(text[i]);
            if (jsxIsLineBreak(c))
            {
                if (firstNonWhitespace != -1 && lastNonWhitespace != -1)
                {
                    addLine(text.substr(firstNonWhitespace, lastNonWhitespace - firstNonWhitespace + 1));
                }

                firstNonWhitespace = -1;
            }
            else if (!jsxIsWhiteSpaceSingleLine(c))
            {
                lastNonWhitespace = static_cast<long>(i);
                if (firstNonWhitespace == -1)
                {
                    firstNonWhitespace = static_cast<long>(i);
                }
            }
        }

        // the last line keeps its trailing white space
        if (firstNonWhitespace != -1)
        {
            addLine(text.substr(firstNonWhitespace));
        }

        return acc;
    }

    bool jsxIsIdentifierText(const string &text)
    {
        if (text.empty())
        {
            return false;
        }

        for (size_t i = 0; i < text.size(); i++)
        {
            auto c = text[i];
            auto letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || c > 127;
            if (!letter && !(i > 0 && c >= '0' && c <= '9'))
            {
                return false;
            }
        }

        return true;
    }

    // tsc's isIntrinsicJsxName: `div`, `my-element` are strings, `Item` a value
    bool jsxIsIntrinsicName(const string &name)
    {
        return !name.empty() && ((name[0] >= 'a' && name[0] <= 'z') || name.find('-') != string::npos);
    }

    // `ns:name` of a JsxNamespacedName
    string jsxNamespacedText(Node node)
    {
        auto namespacedName = node.as<JsxNamespacedName>();
        return namespacedName->_namespace->escapedText + S(":") + namespacedName->name->escapedText;
    }

    // the pragma's `factory` argument (`/** @jsx h */`), when the file has the pragma
    std::optional<string> jsxPragma(SourceFile file, const string &name)
    {
        if (!file)
        {
            return std::nullopt;
        }

        auto pragma = file->pragmas.find(name);
        if (pragma == file->pragmas.end() || pragma->second.empty())
        {
            return std::nullopt;
        }

        auto argument = pragma->second.front().find(S("factory"));
        if (argument == pragma->second.front().end())
        {
            return std::nullopt;
        }

        return argument->second._arg.value;
    }
} // namespace

    ValueOrLogicalResult MLIRGenImpl::mlirGenJsx(Expression jsxAST, const GenContext &genContext)
    {
        auto key = static_cast<void *>(jsxAST.instance.get());
        auto found = jsxLowered.find(key);
        if (found == jsxLowered.end())
        {
            auto failed = false;
            std::vector<std::pair<Identifier, string>> libraryNames;
            auto call = lowerJsx(jsxAST, genContext, failed, libraryNames);
            if (failed || !call)
            {
                return mlir::failure();
            }

            found = jsxLowered.insert({key, JsxLowered{jsxAST, call, std::move(libraryNames)}}).first;
        }

        auto lowered = found->second.call;
        auto location = loc(jsxAST);

        // `h` and `Fragment`: the program's own where it declares them, else the default library's (user ruling:
        // the library's `h` is the default factory; under its own name it would take the place of a program's `h`).
        // Asked again on each pass, as a program's `h` may be declared after the element
        auto usesLibrary = false;
        for (auto &[identifier, libraryName] : found->second.libraryNames)
        {
            auto name = libraryName == S("__jsx_h") ? string(S("h")) : string(S("Fragment"));
            identifier->escapedText = name;
            if (!resolveIdentifier(location, wstos(name), genContext) && resolveIdentifier(location, wstos(libraryName), genContext))
            {
                identifier->escapedText = libraryName;
                usesLibrary = true;
            }
        }

        if (usesLibrary && compileOptions.memoryModel == MemoryModelOwn)
        {
            emitError(location) << TSLANG_CODE(20675) << "JSX with the default library's factory is not supported under -mm=own (an element keeps "
                                   "its children): declare a typed factory of your own, `function h(...)`";
            return mlir::failure();
        }

        // the factory's first name is to be found where the element is: a clear error when it is not (`React`
        // named as the factory and not declared, or `h` without the default library)
        auto callee = lowered.as<CallExpression>()->expression;
        while ((SyntaxKind)callee == SyntaxKind::PropertyAccessExpression)
        {
            callee = callee.as<PropertyAccessExpression>()->expression;
        }

        if ((SyntaxKind)callee == SyntaxKind::Identifier)
        {
            auto rootName = MLIRHelper::getName(callee.as<Identifier>());
            if (!resolveIdentifier(location, rootName, genContext))
            {
                emitError(location) << TSLANG_CODE(20676) << "the JSX factory '" << rootName
                                    << "' can't be found: declare it, or name another with `/** @jsx name */`, "
                                       "\"jsxFactory\" or --jsx-factory";
                return mlir::failure();
            }
        }

        return mlirGen(lowered, genContext);
    }

    Expression MLIRGenImpl::lowerJsx(Node jsxNode, const GenContext &genContext, bool &failed,
                                     std::vector<std::pair<Identifier, string>> &libraryNames)
    {
        NodeFactory nf(NodeFactoryFlags::None);

        // where a made node is: the source it stands for, for errors and for names made from a location
        auto at = [](Node made, Node source) {
            setTextRangePosEnd(made, source->pos, source->_end);
            return made;
        };

        // the factory (`h`) and the fragment's tag (`Fragment`) of this file
        auto mode = compileOptions.jsxMode;
        auto automatic = mode == "react-jsx" || mode == "react-jsxdev";
        if (auto runtime = jsxPragma(sourceFile, S("jsxruntime")))
        {
            automatic = *runtime == S("automatic");
        }

        if (automatic)
        {
            emitError(loc(jsxNode)) << TSLANG_CODE(20677) << "the automatic JSX runtime (\"jsx\": \"react-jsx\", `@jsxRuntime automatic`) is not "
                                       "supported: an element is a call of the JSX factory (\"jsx\": \"react\", \"jsxFactory\")";
            failed = true;
            return undefined;
        }

        // the default library's `h` and `Fragment` unless the file names others (user ruling: not tsc's
        // React.createElement and React.Fragment, so a .tsx file runs as it is)
        auto factoryName = !compileOptions.jsxFactory.empty() ? stows(compileOptions.jsxFactory) : string(S("h"));
        if (auto pragma = jsxPragma(sourceFile, S("jsx")))
        {
            factoryName = *pragma;
        }

        auto fragmentName = !compileOptions.jsxFragmentFactory.empty() ? stows(compileOptions.jsxFragmentFactory) : string(S("Fragment"));
        if (auto pragma = jsxPragma(sourceFile, S("jsxfrag")))
        {
            fragmentName = *pragma;
        }

        // `a.b.c` as an expression
        auto entity = [&](const string &name, Node source, const char *what) -> Expression {
            Expression expression;
            size_t start = 0;
            while (true)
            {
                auto dot = name.find('.', start);
                auto part = name.substr(start, dot == string::npos ? string::npos : dot - start);
                if (!jsxIsIdentifierText(part))
                {
                    emitError(loc(source)) << TSLANG_CODE(20678) << "the JSX " << what << " '" << wstos(name) << "' is not a name or a dotted name";
                    failed = true;
                    return undefined;
                }

                auto identifier = at(nf.createIdentifier(part), source);
                // `h` and `Fragment` alone may be the default library's (mlirGenJsx)
                if (!expression && dot == string::npos && (part == S("h") || part == S("Fragment")))
                {
                    libraryNames.push_back({identifier.as<Identifier>(), part == S("h") ? string(S("__jsx_h")) : string(S("__jsx_Fragment"))});
                }

                expression = expression ? at(nf.createPropertyAccessExpression(expression, identifier), source) : identifier;
                if (dot == string::npos)
                {
                    return expression;
                }

                start = dot + 1;
            }
        };

        std::function<Expression(Node)> element;

        // a child: an expression, or none (white space, `{}`, `{/* comment */}`)
        auto child = [&](Node node) -> Expression {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::JsxText: {
                auto text = node.as<JsxText>();
                if (text->containsOnlyTriviaWhiteSpaces)
                {
                    return undefined;
                }

                auto fixed = jsxFixupWhitespaceAndDecodeEntities(text->text);
                if (fixed.empty())
                {
                    return undefined;
                }

                return at(nf.createStringLiteral(fixed), node);
            }
            case SyntaxKind::JsxExpression: {
                auto jsxExpression = node.as<JsxExpression>();
                if (!jsxExpression->expression)
                {
                    return undefined;
                }

                if (jsxExpression->dotDotDotToken)
                {
                    return at(nf.createSpreadElement(jsxExpression->expression), node);
                }

                return jsxExpression->expression;
            }
            default:
                return element(node);
            }
        };

        // an attribute's value: none is `true`, a string has its entities decoded
        auto attributeValue = [&](Node initializer, Node attribute) -> Expression {
            if (!initializer)
            {
                return at(nf.createToken(SyntaxKind::TrueKeyword), attribute);
            }

            switch ((SyntaxKind)initializer)
            {
            case SyntaxKind::StringLiteral:
                return at(nf.createStringLiteral(jsxDecodeEntities(initializer.as<ts::StringLiteral>()->text)), initializer);
            case SyntaxKind::JsxExpression: {
                auto jsxExpression = initializer.as<JsxExpression>();
                return jsxExpression->expression ? Expression(jsxExpression->expression)
                                                 : Expression(at(nf.createToken(SyntaxKind::TrueKeyword), initializer));
            }
            default:
                return element(initializer);
            }
        };

        // `{ a: 1, ...p }`, or `null` with no attributes
        auto props = [&](JsxAttributes attributes, Node elementNode) -> Expression {
            if (!attributes || attributes->properties.size() == 0)
            {
                return at(nf.createToken(SyntaxKind::NullKeyword), elementNode);
            }

            NodeArray<ObjectLiteralElementLike> properties;
            for (auto attribute : attributes->properties)
            {
                if ((SyntaxKind)attribute == SyntaxKind::JsxSpreadAttribute)
                {
                    auto expression = attribute.as<JsxSpreadAttribute>()->expression;
                    // `{...{ a: 1 }}`: its properties, as if they were attributes (not with a `__proto__`)
                    if ((SyntaxKind)expression == SyntaxKind::ObjectLiteralExpression)
                    {
                        auto literal = expression.as<ObjectLiteralExpression>();
                        auto hasProto = false;
                        for (auto property : literal->properties)
                        {
                            if ((SyntaxKind)property == SyntaxKind::PropertyAssignment)
                            {
                                auto name = property.as<PropertyAssignment>()->name;
                                if (((SyntaxKind)name == SyntaxKind::Identifier && name.as<Identifier>()->escapedText == S("__proto__")) ||
                                    ((SyntaxKind)name == SyntaxKind::StringLiteral && name.as<ts::StringLiteral>()->text == S("__proto__")))
                                {
                                    hasProto = true;
                                }
                            }
                        }

                        if (!hasProto)
                        {
                            for (auto property : literal->properties)
                            {
                                properties.push_back(property);
                            }

                            continue;
                        }
                    }

                    properties.push_back(at(nf.createSpreadAssignment(expression), attribute));
                    continue;
                }

                auto jsxAttribute = attribute.as<JsxAttribute>();
                Node name = jsxAttribute->name;
                // `data-x`, `a:b`: a string key; a name stays a name
                Node key;
                if ((SyntaxKind)name == SyntaxKind::JsxNamespacedName)
                {
                    key = at(nf.createStringLiteral(jsxNamespacedText(name)), name);
                }
                else
                {
                    auto text = name.as<Identifier>()->escapedText;
                    key = jsxIsIdentifierText(text) ? at(nf.createIdentifier(text), name) : at(nf.createStringLiteral(text), name);
                }

                auto value = attributeValue(jsxAttribute->initializer, attribute);
                if (failed)
                {
                    return undefined;
                }

                properties.push_back(at(nf.createPropertyAssignment(key, value), attribute));
            }

            return at(nf.createObjectLiteralExpression(properties), attributes);
        };

        // the call: factory(tag, props, ...children)
        auto call = [&](Expression tag, Expression properties, NodeArray<JsxChild> &children, Node source) -> Expression {
            auto callee = entity(factoryName, source, "factory");
            if (failed)
            {
                return undefined;
            }

            NodeArray<Expression> arguments;
            arguments.push_back(tag);
            arguments.push_back(properties);
            for (auto jsxChild : children)
            {
                auto argument = child(jsxChild);
                if (failed)
                {
                    return undefined;
                }

                if (argument)
                {
                    arguments.push_back(argument);
                }
            }

            return at(nf.createCallExpression(callee, undefined, arguments), source);
        };

        // the tag: an intrinsic name or `a:b` is a string, any other name or dotted name the value it names
        auto tagOf = [&](Node tagName) -> Expression {
            switch ((SyntaxKind)tagName)
            {
            case SyntaxKind::Identifier: {
                auto name = tagName.as<Identifier>()->escapedText;
                return jsxIsIntrinsicName(name) ? Expression(at(nf.createStringLiteral(name), tagName)) : Expression(tagName);
            }
            case SyntaxKind::JsxNamespacedName:
                return at(nf.createStringLiteral(jsxNamespacedText(tagName)), tagName);
            default:
                // `this`, `a.b`
                return tagName;
            }
        };

        element = [&](Node node) -> Expression {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::JsxElement: {
                auto jsxElement = node.as<JsxElement>();
                auto opening = jsxElement->openingElement.as<JsxOpeningElement>();
                auto properties = props(opening->attributes, node);
                if (failed)
                {
                    return undefined;
                }

                return call(tagOf(opening->tagName), properties, jsxElement->children, node);
            }
            case SyntaxKind::JsxSelfClosingElement: {
                auto selfClosing = node.as<JsxSelfClosingElement>();
                auto properties = props(selfClosing->attributes, node);
                if (failed)
                {
                    return undefined;
                }

                NodeArray<JsxChild> none;
                return call(tagOf(selfClosing->tagName), properties, none, node);
            }
            case SyntaxKind::JsxFragment: {
                auto fragment = node.as<JsxFragment>();
                auto tag = entity(fragmentName, node, "fragment factory");
                if (failed)
                {
                    return undefined;
                }

                return call(tag, at(nf.createToken(SyntaxKind::NullKeyword), node), fragment->children, node);
            }
            default:
                emitError(loc(node)) << TSLANG_CODE(20679) << "a JSX node of this kind can't be compiled";
                failed = true;
                return undefined;
            }
        };

        return element(jsxNode);
    }

} // namespace mlirgen
} // namespace typescript

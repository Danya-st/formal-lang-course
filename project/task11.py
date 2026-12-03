from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, Token
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import ParseTreeVisitor

from project._generated.GraphQueryLexer import GraphQueryLexer
from project._generated.GraphQueryParser import GraphQueryParser


class _ErrorRecorder(ErrorListener):
    def __init__(self):
        self.messages = []

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.messages.append(msg)


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    """a function that takes a string and returns a parse tree."""
    recorder = _ErrorRecorder()
    lexer = GraphQueryLexer(InputStream(program))
    parser = GraphQueryParser(CommonTokenStream(lexer))
    for unit in (lexer, parser):
        unit.removeErrorListeners()
        unit.addErrorListener(recorder)
    tree = parser.prog()
    return tree, not recorder.messages


class _NodeCounter(ParseTreeVisitor):
    def visitChildren(self, node):
        return 1 + sum(
            node.getChild(i).accept(self) for i in range(node.getChildCount())
        )

    def visitTerminal(self, node):
        return 1

    def visitErrorNode(self, node):
        return 1


def nodes_count(tree: ParserRuleContext) -> int:
    """a function that, given a parse tree, returns the number of nodes it contains."""
    return tree.accept(_NodeCounter())


class _SourceSpan(ParseTreeVisitor):
    def __init__(self):
        self.stream = None
        self.first = None
        self.last = None

    def visitTerminal(self, node):
        tok = node.getSymbol()
        self.stream = tok.getInputStream()
        if tok.tokenIndex >= 0 and tok.type != Token.EOF:
            if self.first is None:
                self.first = tok
            self.last = tok

    visitErrorNode = visitTerminal


def tree_to_program(tree: ParserRuleContext) -> str:
    """a function that reconstructs the original string from a parse tree."""
    span = _SourceSpan()
    tree.accept(span)
    if span.stream is None:
        return ""
    whole = isinstance(tree, GraphQueryParser.ProgContext)
    if span.first is None:
        # Программа без токенов: только EOF и, возможно, пробелы.
        return span.stream.getText(0, span.stream.size - 1) if whole else ""
    start = 0 if whole else span.first.start
    stop = span.stream.size - 1 if whole else span.last.stop
    return span.stream.getText(start, stop)

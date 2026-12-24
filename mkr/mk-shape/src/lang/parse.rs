//! Tokens to the tree. What Python has and this language has not is refused here, with what to write instead.

use std::rc::Rc;

use mk_base::expr::python::string;

use super::ast::*;
use super::classes;
use super::error::{Error, Res, error};
use super::lex::{Bad, Tok, tokens};
use super::value::Value;
use super::words::Word;

type Read<T> = Result<T, Bad>;

/// How deep brackets and blocks may nest.
const DEEPEST: usize = 90;

const KEYWORDS: [&str; 35] = [
    "and", "or", "not", "in", "is", "if", "else", "elif", "for", "while", "lambda", "True", "False", "None", "def", "return", "break", "continue",
    "pass", "del", "raise", "assert", "try", "except", "finally", "import", "from", "as", "class", "with", "yield", "global", "nonlocal", "async",
    "await",
];

/// The statements of one top-level piece (several when `;` parts them), names not bound yet.
pub fn piece(piece: &Rc<Piece>) -> Res<Vec<Stmt>> {
    let bad = |(message, at): Bad| {
        let mut e: Box<Error> = error("SyntaxError", message);
        e.place(piece, at, "");
        e
    };
    let mut p = Parser { toks: tokens(&piece.text, 0).map_err(bad)?, i: 0, deep: 0, piece: piece.clone(), inside: Vec::new() };
    let mut out = Vec::new();
    while p.tok() != &Tok::End {
        p.statement(&mut out).map_err(bad)?;
    }
    Ok(out)
}

struct Parser {
    toks: Vec<(Tok, Span)>,
    i: usize,
    deep: usize,
    piece: Rc<Piece>,
    /// The classes and functions around, the innermost last.
    inside: Vec<Inside>,
}

enum Inside {
    Class {
        base: Option<Expr>,
        fields: Vec<Name>,
        /// The functions not reached as a method is, and how.
        reach: Vec<(Name, &'static str)>,
    },
    Def {
        first: Option<Name>,
        yields: bool,
    },
}
/// Where a function that yields gathers: no name of a file.
const YIELDS: &str = "(yielded)";

fn native(n: &'static super::native::Native, args: Vec<Expr>, at: Span) -> Expr {
    let func = Expr { at, kind: Kind::Const(Value::Native(n)) };
    Expr { at, kind: Kind::Call(Box::new(Call { func, args: args.into(), named: Box::default(), spread: false })) }
}
fn name_of(n: &Name, at: Span) -> Expr {
    Expr { at, kind: Kind::Name(UNBOUND, n.clone()) }
}
fn text_of(n: &str, at: Span) -> Expr {
    Expr { at, kind: Kind::Const(n.into()) }
}
/// `return` in a function that yields ends it: what it gathered is what it gives.
fn end_early(body: &mut [Stmt]) {
    for s in body {
        let at = s.at;
        match &mut s.kind {
            Do::Return(r) => *r = Some(native(&classes::YIELDED, vec![name_of(&YIELDS.into(), at)], at)),
            Do::For(_, a, b) | Do::While(_, a, b) | Do::If(_, a, b) => {
                end_early(a);
                end_early(b);
            }
            Do::Finally(a, b) => {
                end_early(a);
                end_early(b);
            }
            Do::Try(a, catches, b) => {
                end_early(a);
                catches.iter_mut().for_each(|c| end_early(&mut c.body));
                end_early(b);
            }
            _ => {}
        }
    }
}

fn no<T>(message: impl Into<String>, at: Span) -> Read<T> {
    Err((message.into(), at))
}
fn both(a: Span, b: Span) -> Span {
    Span { from: a.from, to: b.to }
}
/// A name whose place is found once the whole piece is read.
const UNBOUND: Var = Var::Global(u32::MAX);

impl Parser {
    fn tok(&self) -> &Tok {
        &self.toks[self.i].0
    }
    fn at(&self) -> Span {
        self.toks[self.i].1
    }
    fn before(&self) -> Span {
        self.toks[self.i.saturating_sub(1)].1
    }
    fn is(&self, op: &str) -> bool {
        matches!(self.tok(), Tok::Op(o) if *o == op)
    }
    /// The word after this one is this.
    fn follows(&self, op: &str) -> bool {
        matches!(self.toks.get(self.i + 1), Some((Tok::Op(o), _)) if *o == op)
    }
    fn eat(&mut self, op: &str) -> bool {
        let yes = self.is(op);
        self.i += yes as usize;
        yes
    }
    fn word(&self, w: &str) -> bool {
        matches!(self.tok(), Tok::Name(n) if &**n == w)
    }
    fn eat_word(&mut self, w: &str) -> bool {
        let yes = self.word(w);
        self.i += yes as usize;
        yes
    }
    fn next_is(&self, op: &str) -> bool {
        matches!(self.toks.get(self.i + 1), Some((Tok::Op(o), _)) if *o == op)
    }
    fn found(&self) -> String {
        match self.tok() {
            Tok::Newline | Tok::End | Tok::Dedent => "the line ends".into(),
            Tok::Indent => "the line is indented".into(),
            _ => format!("there is {}", self.piece.source(self.at())),
        }
    }
    fn want(&mut self, op: &str) -> Read<()> {
        if self.eat(op) { Ok(()) } else { no(format!("{op:?} is wanted here, but {}", self.found()), self.at()) }
    }
    fn name(&mut self) -> Read<(Name, Span)> {
        let at = self.at();
        match self.tok() {
            Tok::Name(n) if !KEYWORDS.contains(&&**n) => {
                let n: Name = (&**n).into();
                self.i += 1;
                Ok((n, at))
            }
            Tok::Name(n) => no(format!("{n} is a word of the language, not a name"), at),
            _ => no(format!("a name is wanted here, but {}", self.found()), at),
        }
    }
    fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> Read<T>) -> Read<T> {
        if self.deep >= DEEPEST {
            return no(format!("nested more than {DEEPEST} deep"), self.at());
        }
        self.deep += 1;
        let r = f(self);
        self.deep -= 1;
        r
    }

    // ---------------------------------------------------------------------------------------- statements
    fn block(&mut self) -> Read<Block> {
        self.want(":")?;
        let mut out = Vec::new();
        if self.tok() != &Tok::Newline {
            self.simple_line(&mut out)?;
            return Ok(out.into());
        }
        self.i += 1;
        if self.tok() != &Tok::Indent {
            return no("an indented block is wanted under this", self.before());
        }
        self.i += 1;
        self.deeper(|p| {
            while p.tok() != &Tok::Dedent && p.tok() != &Tok::End {
                p.statement(&mut out)?;
            }
            Ok(())
        })?;
        self.i += (self.tok() == &Tok::Dedent) as usize;
        Ok(out.into())
    }
    fn simple_line(&mut self, out: &mut Vec<Stmt>) -> Read<()> {
        loop {
            out.push(self.simple()?);
            let more = self.eat(";");
            if self.tok() == &Tok::Newline {
                self.i += 1;
                return Ok(());
            }
            if !more {
                return no(format!("the statement should end here, but {}", self.found()), self.at());
            }
        }
    }

    fn statement(&mut self, out: &mut Vec<Stmt>) -> Read<()> {
        let from = self.at();
        if self.tok() == &Tok::Indent {
            return no("this line is indented, but nothing above it opens a block", from);
        }
        if self.eat("@") {
            return self.decorated(from, out);
        }
        // a field of a class: x: float = 3
        if matches!(self.inside.last(), Some(Inside::Class { .. })) && matches!(self.tok(), Tok::Name(_)) && self.next_is(":") {
            return self.field(out);
        }
        let word = match self.tok() {
            Tok::Name(n) => n.clone(),
            _ => return self.simple_line(out),
        };
        let kind = match &*word {
            "if" => {
                self.i += 1;
                self.branches()?
            }
            "while" => {
                self.i += 1;
                let test = self.test()?;
                let body = self.block()?;
                Do::While(test, body, self.otherwise()?)
            }
            "for" => {
                self.i += 1;
                let target = self.targets()?;
                if !self.eat_word("in") {
                    return no(format!("`in` is wanted here, but {}", self.found()), self.at());
                }
                let over = self.tests()?;
                let body = self.block()?;
                Do::For(Box::new(Loop { target, over, tests: Box::default() }), body, self.otherwise()?)
            }
            "def" => {
                self.i += 1;
                self.def(false)?
            }
            "try" => {
                self.i += 1;
                self.attempt()?
            }
            "class" => {
                self.i += 1;
                self.class(None)?
            }
            "with" => return no("there is no `with`: files and contexts do not exist here (division by zero in arrays is quiet already)", from),
            "async" => return no("there is no `async`", from),
            _ => return self.simple_line(out),
        };
        out.push(Stmt::new(both(from, self.before()), kind));
        Ok(())
    }
    /// What stands under an `@`.
    fn decorated(&mut self, from: Span, out: &mut Vec<Stmt>) -> Read<()> {
        let (mut cached, mut reach, mut data) = (false, None, None);
        loop {
            let at = self.at();
            let word = self.dotted()?;
            match &*word {
                "cached" => cached = true,
                "property" => reach = Some("property"),
                "staticmethod" => reach = Some("staticmethod"),
                "classmethod" => reach = Some("classmethod"),
                "dataclass" | "dataclasses.dataclass" => {
                    let mut same = true;
                    if self.eat("(") {
                        while !self.is(")") {
                            let (n, _) = self.name()?;
                            self.want("=")?;
                            let v = self.test()?;
                            if &*n == "eq" {
                                same = !matches!(v.kind, Kind::Const(Value::Bool(false)));
                            }
                            if !self.eat(",") {
                                break;
                            }
                        }
                        self.want(")")?;
                    }
                    data = Some(same);
                }
                _ => return no("the decorators are @cached, @dataclass, and in a class @property, @staticmethod, @classmethod: call any other function yourself", at),
            }
            while matches!(self.tok(), Tok::Newline) {
                self.i += 1;
            }
            if !self.eat("@") {
                break;
            }
        }
        if data.is_some() {
            if !self.eat_word("class") {
                return no("@dataclass stands on a class", self.at());
            }
            let kind = self.class(data)?;
            out.push(Stmt::new(both(from, self.before()), kind));
            return Ok(());
        }
        if !self.eat_word("def") {
            return no("this decorator stands on a def", self.at());
        }
        let kind = self.def(cached)?;
        if let (Some(how), Do::Def(_, n, _)) = (reach, &kind) {
            let Some(Inside::Class { reach, .. }) = self.inside.last_mut() else { return no(format!("@{how} stands in a class"), from) };
            reach.push((n.clone(), how));
        }
        out.push(Stmt::new(both(from, self.before()), kind));
        Ok(())
    }
    fn field(&mut self, out: &mut Vec<Stmt>) -> Read<()> {
        let (n, at) = self.name()?;
        self.want(":")?;
        let kind = self.test()?;
        // `ClassVar[int]` is a value of the class, not a field
        let own = matches!(&kind.kind, Kind::Item(b) if matches!(&b[0].kind, Kind::Name(_, n) | Kind::Attr(_, _, n) if &**n == "ClassVar"));
        if self.eat("=") {
            let mut v = self.tests()?;
            if let Kind::Call(c) = &mut v.kind {
                if matches!(&c.func.kind, Kind::Name(_, n) | Kind::Attr(_, _, n) if &**n == "field") {
                    c.func.kind = Kind::Const(Value::Native(&classes::FIELD));
                }
            }
            out.push(Stmt::new(both(at, self.before()), Do::Assign(Box::new([Target::Name(UNBOUND, n.clone(), at)]), v)));
        }
        if let (false, Some(Inside::Class { fields, .. })) = (own, self.inside.last_mut()) {
            fields.push(n);
        }
        if self.tok() == &Tok::Newline {
            self.i += 1;
        } else if !self.eat(";") {
            return no(format!("a field ends here, but {}", self.found()), self.at());
        }
        Ok(())
    }
    /// `class C(Base):`, with whether equal fields are enough when it is a `@dataclass`.
    fn class(&mut self, data: Option<bool>) -> Read<Do> {
        let (name, at) = self.name()?;
        let mut base = None;
        let mut tuple = false;
        if self.eat("(") {
            if !self.is(")") {
                let b = self.test()?;
                match &b.kind {
                    Kind::Name(_, n) if &**n == "object" => {}
                    Kind::Name(_, n) | Kind::Attr(_, _, n) if &**n == "NamedTuple" => tuple = true,
                    _ => base = Some(b),
                }
                if self.is(",") {
                    return no("a class stands on one other", self.at());
                }
            }
            self.want(")")?;
        }
        self.inside.push(Inside::Class { base: base.clone(), fields: Vec::new(), reach: Vec::new() });
        let body = self.block();
        let Some(Inside::Class { fields, mut reach, .. }) = self.inside.pop() else { unreachable!("pushed above") };
        let mut body = body?.into_vec();
        // `f = staticmethod(g)`, the decorator as a call
        for s in &mut body {
            let Do::Assign(to, v) = &mut s.kind else { continue };
            let ([Target::Name(_, n, _)], Kind::Call(c)) = (&to[..], &mut v.kind) else { continue };
            let Kind::Name(_, how) = &c.func.kind else { continue };
            let Some(how) = ["staticmethod", "classmethod", "property"].into_iter().find(|h| *h == &**how) else { continue };
            if let ([_], []) = (&c.args[..], &c.named[..]) {
                reach.push((n.clone(), how));
                *v = std::mem::take(&mut c.args).into_vec().remove(0);
            }
        }
        let mut names = Vec::new();
        super::bind::given(&body, &mut names);
        let all = names.iter().map(|n| (Some(text_of(n, at)), name_of(n, at))).collect();
        body.push(Stmt::new(at, Do::Return(Some(Expr { at, kind: Kind::Dict(all) }))));
        let def = Def { class: true, ..self.made(name.clone(), None, Vec::new(), body.into(), at) };
        let list = |v: Vec<Expr>| Expr { at, kind: Kind::Tuple(v.into()) };
        let none = || Expr { at, kind: Kind::Const(Value::None) };
        let made = native(&classes::MAKE, vec![
            text_of(&name, at),
            base.unwrap_or_else(none),
            Expr { at, kind: Kind::Lambda(Rc::new(def)) },
            if data.is_some() || tuple { list(fields.iter().map(|n| text_of(n, at)).collect()) } else { none() },
            list(reach.iter().map(|(n, how)| list(vec![text_of(n, at), text_of(how, at)])).collect()),
            Expr { at, kind: Kind::Const(Value::Bool(tuple || data == Some(true))) },
        ], at);
        Ok(Do::Assign(Box::new([Target::Name(UNBOUND, name, at)]), made))
    }
    /// `super().name` as a call that finds it.
    fn over(&self, n: &Name, at: Span) -> Read<Expr> {
        let method = self.inside.iter().rposition(|i| matches!(i, Inside::Class { .. }));
        let around = method.and_then(|i| Some((&self.inside[i], self.inside.get(i + 1)?)));
        match around {
            Some((Inside::Class { base, .. }, Inside::Def { first: Some(me), .. })) => {
                let base = base.clone().unwrap_or(Expr { at, kind: Kind::Const(Value::None) });
                Ok(native(&classes::SUPER, vec![base, name_of(me, at), text_of(n, at)], at))
            }
            _ => no("super() stands in a method of a class", at),
        }
    }
    fn branches(&mut self) -> Read<Do> {
        let test = self.test()?;
        let body = self.block()?;
        let from = self.at();
        if self.eat_word("elif") {
            let inner = self.deeper(Self::branches)?;
            return Ok(Do::If(test, body, Box::new([Stmt::new(both(from, self.before()), inner)])));
        }
        Ok(Do::If(test, body, self.otherwise()?))
    }
    fn otherwise(&mut self) -> Read<Block> {
        if self.eat_word("else") { self.block() } else { Ok(Box::default()) }
    }
    fn attempt(&mut self) -> Read<Do> {
        let body = self.block()?;
        let mut catches = Vec::new();
        while self.eat_word("except") {
            let mut names = Vec::new();
            if !self.is(":") {
                let round = self.eat("(");
                loop {
                    let mut n = self.name()?.0;
                    while self.eat(".") {
                        n = self.name()?.0; // np.linalg.LinAlgError
                    }
                    names.push(n);
                    if !(round && self.eat(",")) || self.is(")") {
                        break;
                    }
                }
                if round {
                    self.want(")")?;
                }
            }
            let bind = if self.eat_word("as") { Some((UNBOUND, self.name()?.0)) } else { None };
            catches.push(Catch { names: names.into(), bind, body: self.block()? });
        }
        let whole = if catches.is_empty() {
            if !self.word("finally") {
                return no("`except` or `finally` is wanted after this `try`", self.at());
            }
            body
        } else {
            let tried = Do::Try(body, catches.into(), self.otherwise()?);
            if !self.word("finally") {
                return Ok(tried);
            }
            Box::new([Stmt::new(self.before(), tried)])
        };
        self.i += 1;
        Ok(Do::Finally(whole, self.block()?))
    }
    fn def(&mut self, cached: bool) -> Read<Do> {
        let (name, at) = self.name()?;
        self.want("(")?;
        let params = self.params(")")?;
        self.want(")")?;
        if self.eat("->") {
            self.test()?;
        }
        self.inside.push(Inside::Def { first: params.first().map(|p| p.name.clone()), yields: false });
        let body = self.block();
        let yields = matches!(self.inside.pop(), Some(Inside::Def { yields: true, .. }));
        let mut body = body?;
        let doc = match body.first() {
            Some(Stmt { kind: Do::Expr(Expr { kind: Kind::Const(Value::Str(s)), .. }), .. }) => Some((***s).into()),
            _ => None,
        };
        if doc.is_some() {
            body = body.into_iter().skip(1).collect();
        }
        if yields {
            end_early(&mut body);
            let out: Name = YIELDS.into();
            let start = Do::Assign(Box::new([Target::Name(UNBOUND, out.clone(), at)]), Expr { at, kind: Kind::List(Box::default()) });
            let end = Do::Return(Some(native(&classes::YIELDED, vec![name_of(&out, at)], at)));
            body = std::iter::once(start).map(|kind| Stmt::new(at, kind)).chain(body).chain([Stmt::new(at, end)]).collect();
        }
        Ok(Do::Def(UNBOUND, name.clone(), Rc::new(Def { cached, ..self.made(name, doc, params, body, at) })))
    }
    fn made(&self, name: Name, doc: Option<Box<str>>, params: Vec<Param>, body: Block, at: Span) -> Def {
        Def {
            name, doc, plain: params.iter().all(|p| p.takes == Takes::One), params: params.into(), body, cached: false, class: false, locals: Box::default(), cells: Box::default(), captures: Box::default(), piece: self.piece.clone(), at, quick: Default::default(),
        }
    }
    fn params(&mut self, end: &str) -> Read<Vec<Param>> {
        let mut out: Vec<Param> = Vec::new();
        let mut named = false;
        while !self.is(end) {
            let at = self.at();
            let takes = if self.eat("**") {
                Takes::RestNamed
            } else if self.eat("*") {
                if named {
                    return no("a second `*`", at);
                }
                named = true;
                if self.is(",") {
                    self.i += 1;
                    continue;
                }
                Takes::Rest
            } else if self.eat("/") {
                self.eat(",");
                continue;
            } else if named {
                Takes::Named
            } else {
                Takes::One
            };
            let (name, at) = self.name()?;
            if out.iter().any(|p| p.name == name) {
                return no(format!("{name} is twice among the parameters"), at);
            }
            if end == ")" && self.eat(":") {
                self.test()?; // an annotation says nothing here
            }
            let default = if self.eat("=") { Some(self.test()?) } else { None };
            if takes == Takes::One && default.is_none() && out.iter().any(|p| p.takes == Takes::One && p.default.is_some()) {
                return no(format!("{name} has no default, but one before it has"), at);
            }
            out.push(Param { name, takes, default });
            if !self.eat(",") {
                break;
            }
        }
        Ok(out)
    }

    fn simple(&mut self) -> Read<Stmt> {
        let from = self.at();
        let word = if let Tok::Name(n) = self.tok() { n.clone() } else { "".into() };
        let ends = |p: &Self| matches!(p.tok(), Tok::Newline | Tok::End) || p.is(";");
        let kind = match &*word {
            "pass" => {
                self.i += 1;
                Do::Pass
            }
            "break" => {
                self.i += 1;
                Do::Break
            }
            "continue" => {
                self.i += 1;
                Do::Continue
            }
            "return" => {
                self.i += 1;
                Do::Return(if ends(self) { None } else { Some(self.tests()?) })
            }
            "del" => {
                self.i += 1;
                let t = self.targets()?;
                Do::Del(match t { Target::Tuple(t, None, _) => t, t => Box::new([t]) })
            }
            "assert" => {
                self.i += 1;
                let test = self.test()?;
                Do::Assert(test, if self.eat(",") { Some(self.test()?) } else { None })
            }
            "raise" => {
                self.i += 1;
                if ends(self) {
                    Do::Raise(None)
                } else if let Tok::Name(n) = self.tok() && !n.trim_start_matches('_').starts_with(char::is_uppercase) && !self.follows(".") {
                    // `raise err(text)`: an error's kind handed over, or a function that makes one
                    let made = self.test()?;
                    if self.eat_word("from") {
                        self.test()?;
                    }
                    Do::Raise(Some(("".into(), Some(made))))
                } else {
                    let mut name = self.name()?.0;
                    while self.eat(".") {
                        name = self.name()?.0;
                    }
                    let mut message = None;
                    if self.eat("(") {
                        if !self.is(")") {
                            message = Some(self.test()?);
                            self.eat(",");
                        }
                        self.want(")")?;
                    }
                    if self.eat_word("from") {
                        self.test()?;
                    }
                    Do::Raise(Some((name, message)))
                }
            }
            "import" => {
                self.i += 1;
                let module = self.dotted()?;
                let bind = if self.eat_word("as") { self.name()?.0 } else { module.clone() };
                if self.is(",") {
                    return no("one import a line", self.at());
                }
                match &*module {
                    m if let Some(root) = super::native::root(m) => {
                        if &*bind != root && &*bind != m {
                            return no(format!("{m} is always {root} here: it needs no import"), from);
                        }
                        Do::Pass
                    }
                    "os" | "sys" | "time" | "pathlib" | "json" | "re" | "bpy" | "bmesh" | "mathutils" => {
                        return no(format!("there is no {module} here: a shape file is maths and forms, without files, clock or Blender"), from);
                    }
                    _ if module.contains('.') => return no("a shape file is imported by its own name: import mug", from),
                    _ => Do::Import(module, UNBOUND, bind),
                }
            }
            "from" => {
                self.i += 1;
                let module = self.dotted()?;
                let own = matches!(&*module, "copy" | "dataclasses" | "collections" | "types" | "typing" | "functools");
                if !self.eat_word("import") {
                    return no("`import` is wanted here", self.at());
                }
                if self.is("*") {
                    return no("name what you import: a report shows things by their names", self.at());
                }
                let round = self.eat("(");
                let mut names = Vec::new();
                loop {
                    let n = self.name()?.0;
                    let bind = if self.eat_word("as") { self.name()?.0 } else { n.clone() };
                    names.push((n, UNBOUND, bind));
                    if !self.eat(",") || self.is(")") {
                        break;
                    }
                }
                if round {
                    self.want(")")?;
                }
                if own {
                    // they are the language's own by the same names
                    let known = |n: &str| matches!(n, "dataclass" | "field" | "NamedTuple") || &*module == "typing" || super::native::named(n).is_some();
                    match names.iter().find(|n| !known(&n.0) || n.0 != n.2) {
                        Some(n) => return no(format!("there is no {} of {module} here by that name", n.0), from),
                        None => Do::Pass,
                    }
                } else {
                    Do::ImportNames(module, names.into())
                }
            }
            "yield" => {
                self.i += 1;
                let Some(Inside::Def { yields, .. }) = self.inside.last_mut() else { return no("`yield` stands in a function", from) };
                *yields = true;
                let all = self.eat_word("from");
                let v = if ends(self) { Expr { at: from, kind: Kind::Const(Value::None) } } else { self.tests()? };
                let to = if all { &classes::YIELD_FROM } else { &classes::YIELD };
                Do::Expr(native(to, vec![name_of(&YIELDS.into(), from), v], from))
            }
            "global" => return no("there is no `global`: a function gives its result back", from),
            "nonlocal" => {
                self.i += 1;
                let mut names = vec![self.name()?.0];
                while self.eat(",") {
                    names.push(self.name()?.0);
                }
                Do::Outer(names.into())
            }
            "await" => return no("there is no `await`", from),
            _ => self.assignment()?,
        };
        Ok(Stmt::new(both(from, self.before()), kind))
    }
    fn dotted(&mut self) -> Read<Name> {
        let from = self.at();
        while self.eat(".") {}
        self.name()?;
        while self.eat(".") {
            self.name()?;
        }
        Ok(self.piece.source(both(from, self.before())).into())
    }

    fn assignment(&mut self) -> Read<Do> {
        let from = self.at();
        let mut value = self.tests()?;
        let one = |p: &Self, e: Expr| p.target(e);
        const UPDATES: [(&str, Bin); 12] = [
            ("+=", Bin::Add), ("-=", Bin::Sub), ("*=", Bin::Mul), ("/=", Bin::Div), ("//=", Bin::Floor), ("%=", Bin::Mod), ("**=", Bin::Pow),
            ("@=", Bin::Mat), ("&=", Bin::And), ("|=", Bin::Or), ("^=", Bin::Xor), ("<<=", Bin::Shl),
        ];
        if let Tok::Op(op) = self.tok() {
            if let Some((_, bin)) = UPDATES.iter().find(|u| u.0 == *op) {
                self.i += 1;
                let target = one(self, value)?;
                if matches!(target, Target::Tuple(..)) {
                    return no("one thing at a time is changed in place", from);
                }
                return Ok(Do::Update(target, *bin, self.tests()?));
            }
        }
        if self.is(":") && !self.next_is("=") {
            // an annotation: x: float = 3
            self.i += 1;
            self.test()?;
            let target = one(self, value)?;
            if !self.eat("=") {
                return Ok(Do::Pass);
            }
            return Ok(Do::Assign(Box::new([target]), self.tests()?));
        }
        if !self.is("=") {
            return Ok(Do::Expr(value));
        }
        let mut targets = Vec::new();
        while self.eat("=") {
            targets.push(one(self, value)?);
            value = self.tests()?;
        }
        Ok(Do::Assign(targets.into(), value))
    }
    fn target(&self, e: Expr) -> Read<Target> {
        let at = e.at;
        Ok(match e.kind {
            Kind::Name(v, n) => Target::Name(v, n, at),
            Kind::Item(b) => Target::Item(b, at),
            Kind::Attr(of, _, n) => Target::Attr(of, n, at),
            Kind::Tuple(v) | Kind::List(v) => {
                let mut rest = None;
                let mut out = Vec::with_capacity(v.len());
                for (i, e) in v.into_iter().enumerate() {
                    let e = match e.kind {
                        Kind::Star(_) if rest.is_some() => return no("only one name can take the rest", e.at),
                        Kind::Star(inner) => {
                            rest = Some(i);
                            *inner
                        }
                        _ => e,
                    };
                    out.push(self.target(e)?);
                }
                Target::Tuple(out.into(), rest, at)
            }
            Kind::Const(_) => return no("a value cannot be given another (== compares)", at),
            _ => return no("this cannot be given a value", at),
        })
    }
    /// `x, (y, z)` before `in`.
    fn targets(&mut self) -> Read<Target> {
        let from = self.at();
        let mut all = Vec::new();
        let mut comma = false;
        loop {
            let star = self.at();
            let e = if self.eat("*") {
                let e = self.postfix()?;
                Expr { at: both(star, e.at), kind: Kind::Star(Box::new(e)) }
            } else {
                self.postfix()?
            };
            all.push(e);
            if !self.eat(",") {
                break;
            }
            comma = true;
            if self.word("in") {
                break;
            }
        }
        if !comma {
            return self.target(all.remove(0));
        }
        self.target(Expr { at: both(from, self.before()), kind: Kind::Tuple(all.into()) })
    }

    // ---------------------------------------------------------------------------------------- expressions
    /// `a, b, *c`: a tuple without brackets, or the one expression.
    fn tests(&mut self) -> Read<Expr> {
        let from = self.at();
        let first = self.starred()?;
        if !self.is(",") {
            return if let Kind::Star(_) = first.kind { no("a `*` needs a list around it", from) } else { Ok(first) };
        }
        let mut all = vec![first];
        while self.eat(",") {
            if matches!(self.tok(), Tok::Newline | Tok::End) || [")", "]", "}", "=", ":", ";"].iter().any(|o| self.is(o)) {
                break;
            }
            all.push(self.starred()?);
        }
        Ok(Expr { at: both(from, self.before()), kind: Kind::Tuple(all.into()) })
    }
    fn starred(&mut self) -> Read<Expr> {
        let from = self.at();
        if self.eat("*") {
            let e = self.binary(0)?;
            return Ok(Expr { at: both(from, e.at), kind: Kind::Star(Box::new(e)) });
        }
        self.walrus()
    }
    fn walrus(&mut self) -> Read<Expr> {
        let from = self.at();
        if self.next_is(":=") {
            let (n, _) = self.name()?;
            self.i += 1;
            let v = self.test()?;
            return Ok(Expr { at: both(from, v.at), kind: Kind::Walrus(UNBOUND, n, Box::new(v)) });
        }
        self.test()
    }
    fn test(&mut self) -> Read<Expr> {
        self.deeper(|p| {
            let from = p.at();
            if p.eat_word("lambda") {
                let params = p.params(":")?;
                p.want(":")?;
                let v = p.test()?;
                let at = both(from, v.at);
                let body: Block = Box::new([Stmt::new(v.at, Do::Return(Some(v)))]);
                let def = p.made("lambda".into(), None, params, body, at);
                return Ok(Expr { at, kind: Kind::Lambda(Rc::new(def)) });
            }
            let then = p.or()?;
            if !p.eat_word("if") {
                return Ok(then);
            }
            let test = p.or()?;
            if !p.eat_word("else") {
                return no("`else` is wanted after `value if test`", p.at());
            }
            let other = p.test()?;
            Ok(Expr { at: both(from, other.at), kind: Kind::If(Box::new([then, test, other])) })
        })
    }
    fn joined(&mut self, word: &str, inner: fn(&mut Self) -> Read<Expr>) -> Read<Expr> {
        let first = inner(self)?;
        if !self.word(word) {
            return Ok(first);
        }
        let from = first.at;
        let mut all = vec![first];
        while self.eat_word(word) {
            all.push(inner(self)?);
        }
        Ok(Expr { at: both(from, self.before()), kind: Kind::Bool(word == "and", all.into()) })
    }
    fn or(&mut self) -> Read<Expr> {
        self.joined("or", Self::and)
    }
    fn and(&mut self) -> Read<Expr> {
        self.joined("and", Self::not)
    }
    fn not(&mut self) -> Read<Expr> {
        let from = self.at();
        if self.eat_word("not") {
            let e = self.deeper(Self::not)?;
            return Ok(Expr { at: both(from, e.at), kind: Kind::Unary(Un::Not, Box::new(e)) });
        }
        self.compare()
    }
    fn compare(&mut self) -> Read<Expr> {
        let first = self.binary(0)?;
        let mut rest = Vec::new();
        loop {
            let op = match self.tok() {
                Tok::Op("<") => Cmp::Lt,
                Tok::Op("<=") => Cmp::Le,
                Tok::Op(">") => Cmp::Gt,
                Tok::Op(">=") => Cmp::Ge,
                Tok::Op("==") => Cmp::Eq,
                Tok::Op("!=") => Cmp::Ne,
                Tok::Name(n) if &**n == "in" => Cmp::In,
                Tok::Name(n) if &**n == "is" => Cmp::Is,
                Tok::Name(n) if &**n == "not" => {
                    if !matches!(self.toks.get(self.i + 1), Some((Tok::Name(n), _)) if &**n == "in") {
                        return no("`in` is wanted after this `not`", self.at());
                    }
                    self.i += 1;
                    Cmp::NotIn
                }
                _ => break,
            };
            self.i += 1;
            let op = if op == Cmp::Is && self.eat_word("not") { Cmp::IsNot } else { op };
            rest.push((op, self.binary(0)?));
        }
        if rest.is_empty() {
            return Ok(first);
        }
        Ok(Expr { at: both(first.at, self.before()), kind: Kind::Compare(Box::new(first), rest.into()) })
    }
    fn binary(&mut self, level: usize) -> Read<Expr> {
        const LEVELS: [&[(&str, Bin)]; 6] = [
            &[("|", Bin::Or)], &[("^", Bin::Xor)], &[("&", Bin::And)], &[("<<", Bin::Shl), (">>", Bin::Shr)], &[("+", Bin::Add), ("-", Bin::Sub)],
            &[("*", Bin::Mul), ("/", Bin::Div), ("//", Bin::Floor), ("%", Bin::Mod), ("@", Bin::Mat)],
        ];
        let Some(ops) = LEVELS.get(level) else { return self.unary() };
        let mut a = self.binary(level + 1)?;
        while let Tok::Op(o) = self.tok() {
            let Some((_, op)) = ops.iter().find(|x| x.0 == *o) else { break };
            self.i += 1;
            let b = self.binary(level + 1)?;
            a = Expr { at: both(a.at, b.at), kind: Kind::Binary(*op, Box::new([a, b])) };
        }
        Ok(a)
    }
    fn unary(&mut self) -> Read<Expr> {
        let from = self.at();
        let op = match self.tok() {
            Tok::Op("-") => Un::Neg,
            Tok::Op("+") => Un::Pos,
            Tok::Op("~") => Un::Invert,
            _ => return self.power(),
        };
        self.i += 1;
        let e = self.deeper(Self::unary)?;
        let at = both(from, e.at);
        let kind = match (op, e.kind) {
            (Un::Neg, Kind::Const(Value::Int(v))) if v != i64::MIN => Kind::Const(Value::Int(-v)),
            (Un::Neg, Kind::Const(Value::Float(v))) => Kind::Const(Value::Float(-v)),
            (_, kind) => Kind::Unary(op, Box::new(Expr { at: e.at, kind })),
        };
        Ok(Expr { at, kind })
    }
    fn power(&mut self) -> Read<Expr> {
        let a = self.postfix()?;
        if !self.eat("**") {
            return Ok(a);
        }
        let b = self.deeper(Self::unary)?;
        Ok(Expr { at: both(a.at, b.at), kind: Kind::Binary(Bin::Pow, Box::new([a, b])) })
    }
    fn postfix(&mut self) -> Read<Expr> {
        let mut e = self.atom()?;
        loop {
            let from = e.at;
            let kind = if self.eat(".") {
                let (n, _) = self.name()?;
                if matches!(&e.kind, Kind::Call(c) if c.args.is_empty() && matches!(&c.func.kind, Kind::Name(_, n) if &**n == "super")) {
                    e = self.over(&n, both(from, self.before()))?;
                    continue;
                }
                Kind::Attr(Box::new(e), Word::of(&n), n)
            } else if self.eat("(") {
                self.deeper(|p| p.arguments(e))?
            } else if self.eat("[") {
                let key = self.deeper(Self::subscript)?;
                self.want("]")?;
                Kind::Item(Box::new([e, key]))
            } else {
                return Ok(e);
            };
            e = Expr { at: both(from, self.before()), kind };
        }
    }
    fn arguments(&mut self, func: Expr) -> Read<Kind> {
        let (mut args, mut named) = (Vec::new(), Vec::new());
        let mut spread = false;
        while !self.is(")") {
            let from = self.at();
            if self.eat("**") {
                spread = true;
                named.push((None, self.test()?));
            } else if matches!(self.tok(), Tok::Name(_)) && self.next_is("=") {
                let n = self.name()?.0;
                self.i += 1;
                if named.iter().any(|x: &(Option<Name>, Expr)| x.0.as_ref() == Some(&n)) {
                    return no(format!("{n} is given twice"), from);
                }
                named.push((Some(n), self.test()?));
            } else {
                let mut e = self.starred()?;
                if self.word("for") {
                    let (loops, from) = (self.loops()?, e.at);
                    e = Expr { at: both(from, self.before()), kind: gathered(Gathers::Generator, None, e, loops) };
                }
                if !named.is_empty() && !matches!(e.kind, Kind::Star(_)) {
                    return no("this argument has no name, but one before it has", e.at);
                }
                spread |= matches!(e.kind, Kind::Star(_));
                args.push(e);
            }
            if !self.eat(",") {
                break;
            }
        }
        self.want(")")?;
        Ok(Kind::Call(Box::new(Call { func, args: args.into(), named: named.into(), spread })))
    }
    fn subscript(&mut self) -> Read<Expr> {
        let from = self.at();
        let mut all = Vec::new();
        let mut comma = false;
        while !self.is("]") {
            all.push(self.index()?);
            if !self.eat(",") {
                break;
            }
            comma = true;
        }
        if all.is_empty() {
            return no("an index is wanted in these brackets", from);
        }
        if !comma {
            return Ok(all.remove(0));
        }
        Ok(Expr { at: both(from, self.before()), kind: Kind::Tuple(all.into()) })
    }
    fn index(&mut self) -> Read<Expr> {
        let from = self.at();
        let end = |p: &Self| [",", "]", ":"].iter().any(|o| p.is(o));
        let first = if end(self) { None } else { Some(self.starred()?) };
        if !self.is(":") {
            return first.ok_or_else(|| ("an index is wanted here".into(), from));
        }
        let mut parts = [first, None, None];
        for part in &mut parts[1..] {
            if !self.eat(":") {
                break;
            }
            if !end(self) {
                *part = Some(self.test()?);
            }
        }
        Ok(Expr { at: both(from, self.before()), kind: Kind::Slice(Box::new(parts)) })
    }
    fn loops(&mut self) -> Read<Vec<Loop>> {
        let mut out = Vec::new();
        while self.eat_word("for") {
            let target = self.targets()?;
            if !self.eat_word("in") {
                return no(format!("`in` is wanted here, but {}", self.found()), self.at());
            }
            let over = self.or()?;
            let mut tests = Vec::new();
            while self.eat_word("if") {
                tests.push(if self.next_is(":=") { self.walrus()? } else { self.or()? });
            }
            out.push(Loop { target, over, tests: tests.into() });
        }
        Ok(out)
    }

    fn atom(&mut self) -> Read<Expr> {
        let from = self.at();
        let constant = |p: &mut Self, v: Value| {
            p.i += 1;
            Ok(Expr { at: from, kind: Kind::Const(v) })
        };
        match self.tok().clone() {
            Tok::Int(v) => constant(self, Value::Int(v)),
            Tok::Float(v) => constant(self, Value::Float(v)),
            Tok::Str(_) | Tok::Format { .. } => self.strings(),
            Tok::Op("...") => constant(self, Value::Native(&super::native::REST)),
            Tok::Name(n) => match &*n {
                "True" => constant(self, Value::Bool(true)),
                "False" => constant(self, Value::Bool(false)),
                "None" => constant(self, Value::None),
                "yield" => no("`yield` is a line of its own: nothing is sent back into it", from),
                "await" => no("there is no `await`", from),
                _ => {
                    let (n, at) = self.name()?;
                    Ok(Expr { at, kind: Kind::Name(UNBOUND, n) })
                }
            },
            Tok::Op("(") => {
                self.i += 1;
                let kind = self.deeper(|p| {
                    if p.is(")") {
                        return Ok(Kind::Tuple(Box::default()));
                    }
                    let first = p.starred()?;
                    if p.word("for") {
                        let loops = p.loops()?;
                        return Ok(gathered(Gathers::Generator, None, first, loops));
                    }
                    if !p.is(",") {
                        return if let Kind::Star(_) = first.kind { no("a `*` needs a list around it", from) } else { Ok(first.kind) };
                    }
                    Ok(Kind::Tuple(p.rest(first, ")")?))
                })?;
                self.want(")")?;
                Ok(Expr { at: both(from, self.before()), kind })
            }
            Tok::Op("[") => {
                self.i += 1;
                let kind = self.deeper(|p| {
                    if p.is("]") {
                        return Ok(Kind::List(Box::default()));
                    }
                    let first = p.starred()?;
                    if p.word("for") {
                        let loops = p.loops()?;
                        return Ok(gathered(Gathers::List, None, first, loops));
                    }
                    Ok(Kind::List(p.rest(first, "]")?))
                })?;
                self.want("]")?;
                Ok(Expr { at: both(from, self.before()), kind })
            }
            Tok::Op("{") => {
                self.i += 1;
                let kind = self.deeper(Self::braces)?;
                self.want("}")?;
                Ok(Expr { at: both(from, self.before()), kind })
            }
            _ => no(format!("a value is wanted here, but {}", self.found()), from),
        }
    }
    /// The rest of a list whose first is read.
    fn rest(&mut self, first: Expr, end: &str) -> Read<Box<[Expr]>> {
        let mut all = vec![first];
        while self.eat(",") {
            if self.is(end) {
                break;
            }
            all.push(self.starred()?);
        }
        Ok(all.into())
    }
    fn braces(&mut self) -> Read<Kind> {
        let entry = |p: &mut Self| -> Read<(Option<Expr>, Expr)> {
            if p.eat("**") {
                return Ok((None, p.binary(0)?));
            }
            let k = p.test()?;
            p.want(":")?;
            Ok((Some(k), p.test()?))
        };
        if self.is("}") {
            return Ok(Kind::Dict(Box::default()));
        }
        if !self.is("**") {
            let first = self.starred()?;
            if !self.eat(":") {
                if self.word("for") {
                    let loops = self.loops()?;
                    return Ok(gathered(Gathers::Set, None, first, loops));
                }
                return Ok(Kind::Set(self.rest(first, "}")?));
            }
            let value = self.test()?;
            if self.word("for") {
                let loops = self.loops()?;
                return Ok(gathered(Gathers::Dict, Some(first), value, loops));
            }
            let mut all = vec![(Some(first), value)];
            while self.eat(",") && !self.is("}") {
                all.push(entry(self)?);
            }
            return Ok(Kind::Dict(all.into()));
        }
        let mut all = vec![entry(self)?];
        while self.eat(",") && !self.is("}") {
            all.push(entry(self)?);
        }
        Ok(Kind::Dict(all.into()))
    }

    // ---------------------------------------------------------------------------------------- texts
    /// Texts side by side are one.
    fn strings(&mut self) -> Read<Expr> {
        let from = self.at();
        let mut parts: Vec<Part> = Vec::new();
        let mut text = String::new();
        loop {
            match self.tok().clone() {
                Tok::Str(s) => text.push_str(&s),
                Tok::Format { raw, from, to } => self.format(from as usize, to as usize, raw, &mut parts, &mut text)?,
                _ => break,
            }
            self.i += 1;
        }
        let at = both(from, self.before());
        if parts.is_empty() {
            return Ok(Expr { at, kind: Kind::Const(text.into()) });
        }
        if !text.is_empty() {
            parts.push(Part::Text(text.into()));
        }
        Ok(Expr { at, kind: Kind::Join(parts.into()) })
    }
    /// The inside of an f-string, or of a format inside one.
    fn format(&mut self, from: usize, to: usize, raw: bool, parts: &mut Vec<Part>, text: &mut String) -> Read<()> {
        let piece = self.piece.clone();
        let s = &piece.text;
        let span = |a: usize, b: usize| Span { from: a as u32, to: b as u32 };
        let mut i = from;
        let mut plain = from;
        let flush = |a: usize, b: usize, text: &mut String| -> Read<()> {
            text.push_str(&unescape(&s[a..b], raw).map_err(|e| (e, span(a, b)))?);
            Ok(())
        };
        while i < to {
            let two = s.as_bytes()[i..to].get(..2);
            match s.as_bytes()[i] {
                b'{' | b'}' if matches!(two, Some(b"{{" | b"}}")) => {
                    flush(plain, i + 1, text)?;
                    i += 2;
                    plain = i;
                }
                b'}' => return no("a lone } in an f-string: write }}", span(i, i + 1)),
                b'{' => {
                    flush(plain, i, text)?;
                    if !text.is_empty() {
                        parts.push(Part::Text(std::mem::take(text).into()));
                    }
                    let (code, end) = braced(&s[..to], i + 1).ok_or_else(|| ("this { is never closed".to_owned(), span(i, i + 1)))?;
                    let mut inner = Parser { toks: tokens(&s[i + 1..code], i + 1)?, i: 0, deep: self.deep + 1, piece: piece.clone(), inside: Vec::new() };
                    let from = inner.at();
                    let v = inner.tests()?;
                    if inner.eat("=") {
                        parts.push(Part::Text(s[i + 1..code].into()));
                        parts.push(Part::Value(v, Some('r'), None));
                        i = end + 1;
                        plain = i;
                        continue;
                    }
                    if !matches!(inner.tok(), Tok::Newline | Tok::End) {
                        return no("one expression is wanted between { and }", both(from, inner.at()));
                    }
                    let mut at = code;
                    let mut conversion = None;
                    if s.as_bytes()[at] == b'!' {
                        conversion = s[at + 1..].chars().next();
                        if !matches!(conversion, Some('r' | 's' | 'a')) {
                            return no("!r or !s", span(at, at + 2));
                        }
                        at += 2;
                    }
                    let format = if s.as_bytes()[at] == b':' {
                        let (mut p, mut t) = (Vec::new(), String::new());
                        self.format(at + 1, end, raw, &mut p, &mut t)?;
                        let kind = if p.is_empty() {
                            Kind::Const(t.into())
                        } else {
                            if !t.is_empty() {
                                p.push(Part::Text(t.into()));
                            }
                            Kind::Join(p.into())
                        };
                        Some(Box::new(Expr { at: span(at + 1, end), kind }))
                    } else {
                        None
                    };
                    parts.push(Part::Value(v, conversion, format));
                    i = end + 1;
                    plain = i;
                }
                b'\\' => i += 2,
                _ => i += 1,
            }
        }
        flush(plain, to, text)
    }
}

fn gathered(kind: Gathers, key: Option<Expr>, value: Expr, loops: Vec<Loop>) -> Kind {
    Kind::Comp(Box::new(Comp { kind, key, value, loops: loops.into(), first: 0, slots: 0 }))
}

/// Where the code in `{code!r:format}` ends, and where its `}` is.
fn braced(s: &str, from: usize) -> Option<(usize, usize)> {
    let b = s.as_bytes();
    let (mut deep, mut i) = (0, from);
    let mut code = None;
    while i < b.len() {
        match b[i] {
            b'"' | b'\'' if code.is_none() => {
                let q = b[i];
                i += 1;
                while i < b.len() && b[i] != q {
                    i += 1;
                }
            }
            b'(' | b'[' | b'{' => deep += 1,
            b'}' if deep == 0 => return Some((code.unwrap_or(i), i)),
            b')' | b']' | b'}' => deep -= 1,
            b'!' if deep == 0 && code.is_none() && b.get(i + 1) != Some(&b'=') => code = Some(i),
            b':' if deep == 0 && code.is_none() => code = Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// What the escapes of a text mean.
fn unescape(s: &str, raw: bool) -> Result<String, String> {
    if raw || !s.contains('\\') {
        return Ok(s.to_owned());
    }
    let mut quoted = String::from("\"\"\"");
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                quoted.push(c);
                quoted.extend(chars.next());
            }
            '"' => quoted.push_str("\\\""),
            c => quoted.push(c),
        }
    }
    quoted.push_str("\"\"\"");
    string(&quoted, false, 1).map(|x| x.0).map_err(|e| e.0)
}

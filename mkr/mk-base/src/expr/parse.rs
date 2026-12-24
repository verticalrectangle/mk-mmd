//! Reading an expression: Python's grammar for one, and its words for a mistake.

use super::value::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Un {
    Neg,
    Pos,
    Invert,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Floor,
    Mod,
    Pow,
    Mat,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    In,
    NotIn,
    Is,
    IsNot,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    List,
    Set,
    Generator,
    Dict,
}

#[derive(Clone, Debug)]
pub struct Arg {
    pub name: Option<String>,
    pub star: bool,
    pub value: Node,
}

/// `for targets in iter if ... if ...`
#[derive(Clone, Debug)]
pub struct Gen {
    pub target: Node,
    pub iter: Node,
    pub tests: Vec<Node>,
}

/// A piece of an f-string: text, or a value with its conversion and format.
#[derive(Clone, Debug)]
pub enum Piece {
    Text(String),
    Value(Node, Option<char>, String),
}

#[derive(Clone, Debug)]
pub enum Node {
    Const(Value),
    Name(String),
    Attr(Box<Node>, String),
    Index(Box<Node>, Box<Node>),
    Slice(Box<[Option<Node>; 3]>),
    Call(Box<Node>, Vec<Arg>),
    Unary(Un, Box<Node>),
    Binary(Bin, Box<Node>, Box<Node>),
    Compare(Box<Node>, Vec<(Cmp, Node)>),
    And(Vec<Node>),
    Or(Vec<Node>),
    /// condition, value, else
    If(Box<[Node; 3]>),
    List(Vec<Node>),
    Tuple(Vec<Node>),
    Set(Vec<Node>),
    Dict(Vec<(Node, Node)>),
    /// the kind, the element (a dictionary's key), a dictionary's value, the loops
    Comp(Kind, Box<Node>, Option<Box<Node>>, Vec<Gen>),
    Lambda(std::sync::Arc<(Vec<String>, Node)>),
    Star(Box<Node>),
    Join(Vec<Piece>),
}

impl Node {
    /// Hands `f` the nodes right under this one.
    pub fn children<'a>(&'a self, f: &mut dyn FnMut(&'a Node)) {
        match self {
            Node::Const(_) | Node::Name(_) => {}
            Node::Attr(a, _) | Node::Unary(_, a) | Node::Star(a) => f(a),
            Node::Index(a, b) | Node::Binary(_, a, b) => {
                f(a);
                f(b);
            }
            Node::Slice(s) => s.iter().flatten().for_each(f),
            Node::Call(a, args) => {
                f(a);
                args.iter().for_each(|a| f(&a.value));
            }
            Node::Compare(a, rest) => {
                f(a);
                rest.iter().for_each(|(_, n)| f(n));
            }
            Node::And(v) | Node::Or(v) | Node::List(v) | Node::Tuple(v) | Node::Set(v) => v.iter().for_each(f),
            Node::If(v) => v.iter().for_each(f),
            Node::Dict(v) => v.iter().for_each(|(k, v)| {
                f(k);
                f(v);
            }),
            Node::Comp(_, a, b, gens) => {
                f(a);
                b.iter().for_each(|b| f(b));
                for g in gens {
                    f(&g.target);
                    f(&g.iter);
                    g.tests.iter().for_each(&mut *f);
                }
            }
            Node::Lambda(l) => f(&l.1),
            Node::Join(p) => p.iter().for_each(|p| {
                if let Piece::Value(n, ..) = p {
                    f(n)
                }
            }),
        }
    }

    /// Hands `f` this node and every one in it.
    pub fn walk<'a>(&'a self, f: &mut dyn FnMut(&'a Node)) {
        f(self);
        self.children(&mut |c| c.walk(f));
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    Num(Num),
    /// text, and whether it is an f-string
    Str(String, bool),
    Op(&'static str),
    End,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i64),
    Float(f64),
}

/// A mistake and its line.
pub type Bad = (String, usize);
pub type Read<T> = std::result::Result<T, Bad>;

const OPS: [&str; 44] = [
    "**=", "//=", "<<=", ">>=", "...", "**", "//", "<<", ">>", "<=", ">=", "==", "!=", ":=", "->", "+=", "-=", "*=", "/=",
    "%=", "@=", "+", "-", "*", "/", "%", "@", "<", ">", "(", ")", "[", "]", "{", "}", ",", ":", ".", "&", "|", "^", "~", "=", ";",
];
const KEYWORDS: [&str; 17] = [
    "and", "or", "not", "in", "is", "if", "else", "for", "lambda", "True", "False", "None", "await", "async", "yield",
    "from", "import",
];

pub fn parse(text: &str) -> Read<Node> {
    let toks = tokens(text)?;
    let mut p = Parser { toks, i: 0, deep: 0 };
    let n = p.list_of_tests()?;
    if p.tok() != &Tok::End {
        return p.bad();
    }
    Ok(n)
}

fn tokens(text: &str) -> Read<Vec<(Tok, usize)>> {
    let b = text.as_bytes();
    let mut out: Vec<(Tok, usize)> = Vec::new();
    // the brackets open, with their lines
    let mut open: Vec<(u8, usize)> = Vec::new();
    let (mut i, mut line) = (0, 1);
    let syntax = |line| ("invalid syntax".to_owned(), line);
    while i < b.len() {
        let c = b[i];
        match c {
            b' ' | b'\t' | b'\r' | 0xc => i += 1,
            b'#' => i += b[i..].iter().position(|c| *c == b'\n').unwrap_or(b.len() - i),
            b'\n' => {
                if open.is_empty() && !text[i..].trim().is_empty() && !out.is_empty() {
                    return Err(syntax(line + 1));
                }
                line += 1;
                i += 1;
            }
            b'0'..=b'9' => {
                let (n, len) = number(&text[i..], line)?;
                out.push((Tok::Num(n), line));
                i += len;
            }
            b'.' if b.get(i + 1).is_some_and(u8::is_ascii_digit) => {
                let (n, len) = number(&text[i..], line)?;
                out.push((Tok::Num(n), line));
                i += len;
            }
            b'"' | b'\'' => {
                let (s, len) = string(&text[i..], false, line)?;
                line += text[i..i + len].matches('\n').count();
                out.push((Tok::Str(s, false), line));
                i += len;
            }
            _ => {
                let word: usize =
                    text[i..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').map(char::len_utf8).sum();
                if word > 0 {
                    let w = &text[i..i + word];
                    if matches!(b.get(i + word), Some(b'"' | b'\'')) && w.len() <= 2 {
                        let kind = w.to_ascii_lowercase();
                        if ["r", "f", "u", "rf", "fr"].contains(&kind.as_str()) {
                            let (s, len) = string(&text[i + word..], kind.contains('r'), line)?;
                            out.push((Tok::Str(s, kind.contains('f')), line));
                            i += word + len;
                            continue;
                        }
                    }
                    out.push((Tok::Name(w.to_owned()), line));
                    i += word;
                    continue;
                }
                let Some(op) = OPS.iter().find(|o| text[i..].starts_with(**o)) else {
                    let c = text[i..].chars().next().unwrap_or(' ');
                    return Err(if c.is_ascii() {
                        syntax(line)
                    } else {
                        (format!("invalid character '{c}' (U+{:04X})", c as u32), line)
                    });
                };
                match op.as_bytes()[0] {
                    o @ (b'(' | b'[' | b'{') => open.push((o, line)),
                    c @ (b')' | b']' | b'}') => {
                        let want = match c {
                            b')' => b'(',
                            b']' => b'[',
                            _ => b'{',
                        };
                        match open.pop() {
                            None => return Err((format!("unmatched '{op}'"), line)),
                            Some((o, _)) if o != want => {
                                let o = o as char;
                                let msg = format!("closing parenthesis '{op}' does not match opening parenthesis '{o}'");
                                return Err((msg, line));
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
                out.push((Tok::Op(op), line));
                i += op.len();
            }
        }
    }
    if let Some((o, line)) = open.pop() {
        return Err((format!("'{}' was never closed", o as char), line));
    }
    out.push((Tok::End, line));
    Ok(out)
}

/// A number at the start of `s`, and its length there.
pub fn number(s: &str, line: usize) -> Read<(Num, usize)> {
    let b = s.as_bytes();
    let run = |from: usize, radix: u32| {
        let mut n = from;
        while b.get(n).is_some_and(|c| (*c as char).is_digit(radix) || (*c == b'_' && n > from)) {
            n += 1;
        }
        n
    };
    let clean = |s: &str| s.replace('_', "");
    for (mark, radix) in [(b'x', 16), (b'o', 8), (b'b', 2)] {
        if b[0] == b'0' && b.get(1).is_some_and(|c| c.to_ascii_lowercase() == mark) {
            let n = run(2, radix);
            let v = i64::from_str_radix(&clean(&s[2..n]), radix).map_err(|_| ("invalid syntax".to_owned(), line))?;
            return Ok((Num::Int(v), n));
        }
    }
    let mut n = run(0, 10);
    let whole = n;
    if b.get(n) == Some(&b'.') {
        n = run(n + 1, 10);
    }
    if matches!(b.get(n), Some(b'e' | b'E')) {
        let e = n + 1 + matches!(b.get(n + 1), Some(b'+' | b'-')) as usize;
        if b.get(e).is_some_and(u8::is_ascii_digit) {
            n = run(e, 10);
        }
    }
    if s[n..].chars().next().is_some_and(|c| c.is_alphabetic() || c == '_') {
        let word: String = s[n..].chars().take_while(|c| c.is_alphanumeric()).collect();
        if !["if", "else", "in", "is", "and", "or", "not", "for"].contains(&word.as_str()) {
            return Err(("invalid decimal literal".into(), line));
        }
    }
    let text = clean(&s[..n]);
    if n == whole {
        if text.len() > 1 && text.starts_with('0') && text.bytes().any(|c| c != b'0') {
            let msg = "leading zeros in decimal integer literals are not permitted; use an 0o prefix for octal integers";
            return Err((msg.into(), line));
        }
        if let Ok(v) = text.parse() {
            return Ok((Num::Int(v), n));
        }
    }
    let v = text.parse().map_err(|_| ("invalid decimal literal".to_owned(), line))?;
    Ok((Num::Float(v), n))
}

/// A string literal at the start of `s`: its text and its length there.
pub fn string(s: &str, raw: bool, line: usize) -> Read<(String, usize)> {
    let q = &s[..1];
    let triple = s.starts_with(&q.repeat(3));
    let end = if triple { q.repeat(3) } else { q.to_owned() };
    let mut out = String::new();
    let mut i = end.len();
    loop {
        let Some(c) = s[i..].chars().next().filter(|c| triple || *c != '\n') else {
            let what = if triple { "unterminated triple-quoted string literal" } else { "unterminated string literal" };
            return Err((format!("{what} (detected at line {line})"), line));
        };
        if s[i..].starts_with(&end) {
            return Ok((out, i + end.len()));
        }
        i += c.len_utf8();
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some(e) = s[i..].chars().next() else { continue };
        i += e.len_utf8();
        if raw {
            out.push('\\');
            out.push(e);
            continue;
        }
        let hex = |n: usize| s.get(i..i + n).and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32);
        let coded = |n: usize| hex(n).ok_or_else(|| ("(unicode error) 'unicodeescape' codec can't decode bytes".to_owned(), line));
        match e {
            '\n' => {}
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            '0' => out.push('\0'),
            '\\' | '\'' | '"' => out.push(e),
            'x' | 'u' | 'U' => {
                let n = match e {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                out.push(coded(n)?);
                i += n;
            }
            e => {
                out.push('\\');
                out.push(e);
            }
        }
    }
}

struct Parser {
    toks: Vec<(Tok, usize)>,
    i: usize,
    /// How many brackets are open here.
    deep: usize,
}

impl Parser {
    fn tok(&self) -> &Tok {
        &self.toks[self.i].0
    }

    fn line(&self) -> usize {
        self.toks[self.i].1
    }

    fn is(&self, op: &str) -> bool {
        matches!(self.tok(), Tok::Op(o) if *o == op)
    }

    fn word(&self, w: &str) -> bool {
        matches!(self.tok(), Tok::Name(n) if n == w)
    }

    fn take(&mut self, op: &str) -> bool {
        let yes = self.is(op);
        self.i += yes as usize;
        yes
    }

    fn take_word(&mut self, w: &str) -> bool {
        let yes = self.word(w);
        self.i += yes as usize;
        yes
    }

    /// The mistake here: something that starts an expression, inside brackets and after one, is a comma left out.
    fn bad<T>(&self) -> Read<T> {
        let starts = match self.tok() {
            Tok::Name(n) => !KEYWORDS.contains(&n.as_str()) || ["True", "False", "None"].contains(&n.as_str()),
            Tok::Num(_) | Tok::Str(..) => true,
            _ => false,
        };
        let after = self.i > 0
            && match &self.toks[self.i - 1].0 {
                Tok::Name(n) => !KEYWORDS.contains(&n.as_str()),
                Tok::Num(_) | Tok::Str(..) => true,
                Tok::Op(o) => [")", "]", "}"].contains(o),
                Tok::End => false,
            };
        let comma = self.deep > 0 && starts && after;
        let msg = if comma { "invalid syntax. Perhaps you forgot a comma?" } else { "invalid syntax" };
        Err((msg.into(), self.line()))
    }

    fn expect(&mut self, op: &str) -> Read<()> {
        if self.take(op) { Ok(()) } else { self.bad() }
    }

    /// `a, b, c` as a tuple, one expression as itself.
    fn list_of_tests(&mut self) -> Read<Node> {
        let first = self.starred()?;
        if !self.is(",") {
            return if matches!(first, Node::Star(_)) { Err(("can't use starred expression here".into(), self.line())) } else { Ok(first) };
        }
        let mut out = vec![first];
        while self.take(",") {
            if matches!(self.tok(), Tok::End) || [")", "]"].iter().any(|c| self.is(c)) {
                break;
            }
            out.push(self.starred()?);
        }
        Ok(Node::Tuple(out))
    }

    fn starred(&mut self) -> Read<Node> {
        if self.take("*") { Ok(Node::Star(Box::new(self.or_bits()?))) } else { self.test() }
    }

    fn test(&mut self) -> Read<Node> {
        if self.take_word("lambda") {
            let mut names = Vec::new();
            while !self.is(":") {
                match self.tok().clone() {
                    Tok::Name(n) if !KEYWORDS.contains(&n.as_str()) => names.push(n),
                    _ => return self.bad(),
                }
                self.i += 1;
                if !self.take(",") {
                    break;
                }
            }
            self.expect(":")?;
            return Ok(Node::Lambda(std::sync::Arc::new((names, self.test()?))));
        }
        let value = self.or()?;
        if !self.take_word("if") {
            return Ok(value);
        }
        let cond = self.or()?;
        if !self.take_word("else") {
            return Err(("expected 'else' after 'if' expression".into(), self.line()));
        }
        Ok(Node::If(Box::new([cond, value, self.test()?])))
    }

    fn or(&mut self) -> Read<Node> {
        let first = self.and()?;
        if !self.word("or") {
            return Ok(first);
        }
        let mut all = vec![first];
        while self.take_word("or") {
            all.push(self.and()?);
        }
        Ok(Node::Or(all))
    }

    fn and(&mut self) -> Read<Node> {
        let first = self.not()?;
        if !self.word("and") {
            return Ok(first);
        }
        let mut all = vec![first];
        while self.take_word("and") {
            all.push(self.not()?);
        }
        Ok(Node::And(all))
    }

    fn not(&mut self) -> Read<Node> {
        if self.take_word("not") {
            return Ok(Node::Unary(Un::Not, Box::new(self.not()?)));
        }
        let first = self.or_bits()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.tok() {
                Tok::Op("<") => Cmp::Lt,
                Tok::Op("<=") => Cmp::Le,
                Tok::Op(">") => Cmp::Gt,
                Tok::Op(">=") => Cmp::Ge,
                Tok::Op("==") => Cmp::Eq,
                Tok::Op("!=") => Cmp::Ne,
                Tok::Name(n) if n == "in" => Cmp::In,
                Tok::Name(n) if n == "is" => Cmp::Is,
                Tok::Name(n) if n == "not" && matches!(&self.toks[self.i + 1].0, Tok::Name(n) if n == "in") => Cmp::NotIn,
                _ => break,
            };
            self.i += 1 + (op == Cmp::NotIn) as usize;
            let op = if op == Cmp::Is && self.take_word("not") { Cmp::IsNot } else { op };
            rest.push((op, self.or_bits()?));
        }
        Ok(if rest.is_empty() { first } else { Node::Compare(Box::new(first), rest) })
    }

    /// `|`, `^`, `&`, shifts, sums and products: the operators that go from left to right, loosest first.
    fn or_bits(&mut self) -> Read<Node> {
        self.binary(0)
    }

    fn binary(&mut self, level: usize) -> Read<Node> {
        const LEVELS: [&[(&str, Bin)]; 6] = [
            &[("|", Bin::Or)],
            &[("^", Bin::Xor)],
            &[("&", Bin::And)],
            &[("<<", Bin::Shl), (">>", Bin::Shr)],
            &[("+", Bin::Add), ("-", Bin::Sub)],
            &[("*", Bin::Mul), ("/", Bin::Div), ("//", Bin::Floor), ("%", Bin::Mod), ("@", Bin::Mat)],
        ];
        let Some(ops) = LEVELS.get(level) else { return self.unary() };
        let mut left = self.binary(level + 1)?;
        while let Some((_, op)) = ops.iter().find(|(o, _)| self.is(o)) {
            self.i += 1;
            left = Node::Binary(*op, Box::new(left), Box::new(self.binary(level + 1)?));
        }
        Ok(left)
    }

    fn unary(&mut self) -> Read<Node> {
        for (o, op) in [("-", Un::Neg), ("+", Un::Pos), ("~", Un::Invert)] {
            if self.take(o) {
                return Ok(Node::Unary(op, Box::new(self.unary()?)));
            }
        }
        let base = self.primary()?;
        if !self.take("**") {
            return Ok(base);
        }
        Ok(Node::Binary(Bin::Pow, Box::new(base), Box::new(self.unary()?)))
    }

    fn primary(&mut self) -> Read<Node> {
        let mut n = self.atom()?;
        loop {
            if self.take(".") {
                let Tok::Name(name) = self.tok().clone() else { return self.bad() };
                self.i += 1;
                n = Node::Attr(Box::new(n), name);
            } else if self.is("(") {
                n = Node::Call(Box::new(n), self.args()?);
            } else if self.take("[") {
                self.deep += 1;
                let first = self.subscript()?;
                let index = if self.is(",") {
                    let mut all = vec![first];
                    while self.take(",") && !self.is("]") {
                        all.push(self.subscript()?);
                    }
                    Node::Tuple(all)
                } else {
                    first
                };
                self.expect("]")?;
                self.deep -= 1;
                n = Node::Index(Box::new(n), Box::new(index));
            } else {
                return Ok(n);
            }
        }
    }

    fn subscript(&mut self) -> Read<Node> {
        let mut parts = [None, None, None];
        if !self.is(":") {
            let n = self.test()?;
            if !self.is(":") {
                return Ok(n);
            }
            parts[0] = Some(n);
        }
        for part in &mut parts[1..] {
            if !self.take(":") {
                break;
            }
            if ![":", "]", ","].iter().any(|o| self.is(o)) {
                *part = Some(self.test()?);
            }
        }
        Ok(Node::Slice(Box::new(parts)))
    }

    fn args(&mut self) -> Read<Vec<Arg>> {
        self.expect("(")?;
        self.deep += 1;
        let mut out: Vec<Arg> = Vec::new();
        while !self.is(")") {
            let star = self.take("*");
            let mut name = None;
            if let (Tok::Name(n), Tok::Op("=")) = (self.tok(), self.eq_next()) {
                name = Some(n.clone());
                self.i += 2;
            }
            let mut value = self.test()?;
            if self.word("for") {
                value = Node::Comp(Kind::Generator, Box::new(value), None, self.loops()?);
            }
            if name.is_none() && !star && out.iter().any(|a| a.name.is_some()) {
                return Err(("positional argument follows keyword argument".into(), self.line()));
            }
            out.push(Arg { name, star, value });
            if !self.take(",") {
                break;
            }
        }
        self.expect(")")?;
        self.deep -= 1;
        Ok(out)
    }

    fn loops(&mut self) -> Read<Vec<Gen>> {
        let mut out = Vec::new();
        while self.take_word("for") {
            let first = self.target()?;
            let target = if self.is(",") {
                let mut all = vec![first];
                while self.take(",") && !self.word("in") {
                    all.push(self.target()?);
                }
                Node::Tuple(all)
            } else {
                first
            };
            if !self.take_word("in") {
                return self.bad();
            }
            let iter = self.or()?;
            let mut tests = Vec::new();
            while self.take_word("if") {
                tests.push(self.or()?);
            }
            out.push(Gen { target, iter, tests });
        }
        Ok(out)
    }

    /// What a loop binds: a name, or names in brackets.
    fn target(&mut self) -> Read<Node> {
        let close = match self.tok() {
            Tok::Name(n) if !KEYWORDS.contains(&n.as_str()) => {
                let n = Node::Name(n.clone());
                self.i += 1;
                return Ok(n);
            }
            Tok::Op("(") => ")",
            Tok::Op("[") => "]",
            _ => return self.bad(),
        };
        self.i += 1;
        let mut all = Vec::new();
        while !self.is(close) {
            all.push(self.target()?);
            if !self.take(",") {
                break;
            }
        }
        self.expect(close)?;
        Ok(Node::Tuple(all))
    }

    fn atom(&mut self) -> Read<Node> {
        let t = self.tok().clone();
        match t {
            Tok::Num(n) => {
                self.i += 1;
                Ok(Node::Const(match n {
                    Num::Int(i) => Value::Int(i),
                    Num::Float(v) => Value::Float(v),
                }))
            }
            Tok::Str(..) => self.strings(),
            Tok::Name(n) => {
                let v = match n.as_str() {
                    "True" => Value::Bool(true),
                    "False" => Value::Bool(false),
                    "None" => Value::None,
                    k if KEYWORDS.contains(&k) => return self.bad(),
                    _ => {
                        self.i += 1;
                        return Ok(Node::Name(n));
                    }
                };
                self.i += 1;
                Ok(Node::Const(v))
            }
            Tok::Op("(") => {
                self.i += 1;
                self.deep += 1;
                let n = if self.is(")") {
                    Node::Tuple(Vec::new())
                } else {
                    let n = self.list_of_tests()?;
                    if self.word("for") { Node::Comp(Kind::Generator, Box::new(n), None, self.loops()?) } else { n }
                };
                self.expect(")")?;
                self.deep -= 1;
                Ok(n)
            }
            Tok::Op("[") => {
                self.i += 1;
                self.deep += 1;
                let n = self.items("]", Kind::List)?;
                self.expect("]")?;
                self.deep -= 1;
                Ok(match n {
                    Node::Tuple(v) => Node::List(v),
                    n => n,
                })
            }
            Tok::Op("{") => {
                self.i += 1;
                self.deep += 1;
                let n = self.braces()?;
                self.expect("}")?;
                self.deep -= 1;
                Ok(n)
            }
            Tok::Op("...") | Tok::Op(_) | Tok::End => self.bad(),
        }
    }

    /// What is between brackets: its elements as a tuple, or the comprehension.
    fn items(&mut self, close: &str, kind: Kind) -> Read<Node> {
        let mut out = Vec::new();
        while !self.is(close) {
            out.push(self.starred()?);
            if out.len() == 1 && self.word("for") {
                let Some(elt) = out.pop() else { return self.bad() };
                return Ok(Node::Comp(kind, Box::new(elt), None, self.loops()?));
            }
            if !self.take(",") {
                break;
            }
        }
        Ok(Node::Tuple(out))
    }

    fn braces(&mut self) -> Read<Node> {
        if self.is("}") {
            return Ok(Node::Dict(Vec::new()));
        }
        let start = self.i;
        let _ = self.starred()?;
        let dict = self.is(":");
        self.i = start;
        if !dict {
            return Ok(match self.items("}", Kind::Set)? {
                Node::Tuple(v) => Node::Set(v),
                n => n,
            });
        }
        let mut out = Vec::new();
        while !self.is("}") {
            let k = self.test()?;
            self.expect(":")?;
            let v = self.test()?;
            if out.is_empty() && self.word("for") {
                return Ok(Node::Comp(Kind::Dict, Box::new(k), Some(Box::new(v)), self.loops()?));
            }
            out.push((k, v));
            if !self.take(",") {
                break;
            }
        }
        Ok(Node::Dict(out))
    }

    /// String literals side by side are one.
    fn strings(&mut self) -> Read<Node> {
        let mut pieces: Vec<Piece> = Vec::new();
        let mut text = String::new();
        while let Tok::Str(s, format) = self.tok().clone() {
            let line = self.line();
            self.i += 1;
            if !format {
                text.push_str(&s);
                continue;
            }
            let mut rest = s.as_str();
            while let Some(i) = rest.find(['{', '}']) {
                text.push_str(&rest[..i]);
                let c = &rest[i..i + 1];
                rest = &rest[i + 1..];
                if let Some(r) = rest.strip_prefix(c) {
                    text.push_str(c);
                    rest = r;
                    continue;
                }
                if c == "}" {
                    return Err(("f-string: single '}' is not allowed".into(), line));
                }
                let Some(end) = field_end(rest) else { return Err(("f-string: expecting '}'".into(), line)) };
                let field = &rest[..end];
                rest = &rest[end + 1..];
                let cut = field_format(field);
                let (value, format) = (&field[..cut], field[cut..].strip_prefix(':').unwrap_or(""));
                let (value, conv) = match value.rfind('!') {
                    Some(k) if value.len() == k + 2 => (&value[..k], value.chars().last()),
                    _ => (value, None),
                };
                if value.trim().is_empty() {
                    return Err(("f-string: valid expression required before '}'".into(), line));
                }
                if !text.is_empty() {
                    pieces.push(Piece::Text(std::mem::take(&mut text)));
                }
                pieces.push(Piece::Value(parse(value).map_err(|(m, _)| (m, line))?, conv, format.to_owned()));
            }
            text.push_str(rest);
        }
        if pieces.is_empty() {
            return Ok(Node::Const(Value::from(text)));
        }
        if !text.is_empty() {
            pieces.push(Piece::Text(text));
        }
        Ok(Node::Join(pieces))
    }

    /// The token after this one, for `name=`.
    fn eq_next(&self) -> &Tok {
        self.toks.get(self.i + 1).map_or(&Tok::End, |t| &t.0)
    }
}

/// Where a field of an f-string ends: at the `}` outside brackets.
fn field_end(s: &str) -> Option<usize> {
    let mut deep = 0;
    s.char_indices().find_map(|(i, c)| {
        match c {
            '(' | '[' | '{' => deep += 1,
            '}' if deep == 0 => return Some(i),
            ')' | ']' | '}' => deep -= 1,
            _ => {}
        }
        None
    })
}

/// Where a field's format starts: at the `:` outside brackets.
fn field_format(s: &str) -> usize {
    let mut deep = 0;
    s.char_indices()
        .find_map(|(i, c)| {
            match c {
                '(' | '[' | '{' => deep += 1,
                ')' | ']' | '}' => deep -= 1,
                ':' if deep == 0 => return Some(i),
                _ => {}
            }
            None
        })
        .unwrap_or(s.len())
}

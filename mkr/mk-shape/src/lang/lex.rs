//! Source to tokens, and a file to its top-level statements.

use mk_base::expr::python::{Num, number, string};

use super::ast::Span;

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Name(Box<str>),
    Int(i64),
    Float(f64),
    /// A text, or an f-string's source between its quotes with its escapes kept (`raw`: they mean nothing).
    Str(Box<str>),
    Format { raw: bool, from: u32, to: u32 },
    Op(&'static str),
    Newline,
    Indent,
    Dedent,
    End,
}

/// A mistake and where.
pub type Bad = (String, Span);

const OPS: [&str; 45] = [
    "**=", "//=", "<<=", ">>=", "...", "**", "//", "<<", ">>", "<=", ">=", "==", "!=", ":=", "->", "+=", "-=", "*=", "/=", "%=", "@=", "&=", "|=", "^=",
    "+", "-", "*", "/", "%", "@", "<", ">", "(", ")", "[", "]", "{", "}", ",", ":", ".", "&", "|", "^", "~",
];
const MORE_OPS: [&str; 2] = ["=", ";"];

fn span(from: usize, to: usize) -> Span {
    Span { from: from as u32, to: to as u32 }
}

fn is_name(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

/// A string's prefix at the start of `s` (`f`, `r`, `rf`): its length, when a quote follows.
fn prefix(s: &str) -> Option<usize> {
    let n = s.bytes().take(3).position(|b| b == b'"' || b == b'\'')?;
    (n < 3 && s.bytes().take(n).all(|b| matches!(b.to_ascii_lowercase(), b'f' | b'r' | b'u' | b'b'))).then_some(n)
}

/// How long the string literal at the start of `s` is, quotes and all, and the length of a quote.
fn string_end(s: &str) -> Option<(usize, usize)> {
    let q = s.as_bytes()[0];
    let b = s.as_bytes();
    let triple = b.len() > 2 && b[1] == q && b[2] == q;
    let n = if triple { 3 } else { 1 };
    let mut i = n;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 1,
            b'\n' if !triple => return None,
            c if c == q && (!triple || (b.get(i + 1) == Some(&q) && b.get(i + 2) == Some(&q))) => return Some((i + n, n)),
            _ => {}
        }
        i += 1;
    }
    None
}

/// The tokens of one top-level statement (or of an expression in an f-string: `from` its place in the piece).
pub fn tokens(text: &str, from: usize) -> Result<Vec<(Tok, Span)>, Bad> {
    let mut out: Vec<(Tok, Span)> = Vec::with_capacity(text.len() / 3);
    let mut open: Vec<(char, usize)> = Vec::new();
    let mut indents = vec![0usize];
    let mut i = 0;
    let mut fresh = true; // at the start of a line
    let b = text.as_bytes();
    let at = |a: usize, z: usize| span(from + a, from + z);
    while i < b.len() {
        if fresh && open.is_empty() {
            let start = i;
            while i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
                i += 1;
            }
            if i >= b.len() || b[i] == b'\n' || b[i] == b'#' || b[i] == b'\r' {
                // a line of nothing says nothing about the block
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                i += 1;
                continue;
            }
            fresh = false;
            let deep = text[start..i].chars().map(|c| if c == '\t' { 8 } else { 1 }).sum::<usize>();
            let now = *indents.last().expect("never empty");
            if deep > now {
                indents.push(deep);
                out.push((Tok::Indent, at(start, i)));
            }
            while deep < *indents.last().expect("never empty") {
                indents.pop();
                out.push((Tok::Dedent, at(i, i)));
                if deep > *indents.last().expect("never empty") {
                    return Err(("this line's indent fits no block above it".into(), at(start, i.max(start + 1))));
                }
            }
        }
        let c = text[i..].chars().next().expect("inside the text");
        match c {
            '\n' => {
                if open.is_empty() {
                    out.push((Tok::Newline, at(i, i)));
                    fresh = true;
                }
                i += 1;
            }
            ' ' | '\t' | '\r' => i += 1,
            '\\' if matches!(b.get(i + 1), Some(b'\n')) => i += 2,
            '#' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            _ if prefix(&text[i..]).is_some() => {
                let n = prefix(&text[i..]).expect("just seen");
                let word = text[i..i + n].to_ascii_lowercase();
                let raw = word.contains('r');
                let quoted = &text[i + n..];
                let Some((len, q)) = string_end(quoted) else {
                    return Err(("this text is never closed".into(), at(i, i + n + 1)));
                };
                let end = i + n + len;
                if word.contains('f') {
                    out.push((Tok::Format { raw, from: (from + i + n + q) as u32, to: (from + end - q) as u32 }, at(i, end)));
                } else {
                    let (s, _) = string(quoted, raw, 1).map_err(|e| (e.0, at(i, end)))?;
                    out.push((Tok::Str(s.into()), at(i, end)));
                }
                i = end;
            }
            '0'..='9' | '.' if c != '.' || b.get(i + 1).is_some_and(u8::is_ascii_digit) => {
                let (n, len) = number(&text[i..], 1).map_err(|e| (e.0, at(i, i + 1)))?;
                if text[i + len..].starts_with(is_name) {
                    return Err(("a number runs into a name here".into(), at(i, i + len + 1)));
                }
                out.push((match n { Num::Int(v) => Tok::Int(v), Num::Float(v) => Tok::Float(v) }, at(i, i + len)));
                i += len;
            }
            c if is_name(c) => {
                let n = text[i..].find(|c| !is_name(c)).unwrap_or(text.len() - i);
                out.push((Tok::Name(text[i..i + n].into()), at(i, i + n)));
                i += n;
            }
            _ => {
                let Some(op) = OPS.iter().chain(&MORE_OPS).find(|o| text[i..].starts_with(**o)) else {
                    let what = if c == '!' { "write not, or !=".to_owned() } else { format!("the character {c:?} means nothing here") };
                    return Err((what, at(i, i + c.len_utf8())));
                };
                match *op {
                    "(" | "[" | "{" => open.push((c, i)),
                    ")" | "]" | "}" => {
                        let want = match c { ')' => '(', ']' => '[', _ => '{' };
                        match open.pop() {
                            Some((o, _)) if o == want => {}
                            Some((o, p)) => return Err((format!("this {c:?} closes a {o:?} (opened at character {})", p + 1), at(i, i + 1))),
                            None => return Err((format!("nothing was opened for this {c:?}"), at(i, i + 1))),
                        }
                    }
                    _ => {}
                }
                out.push((Tok::Op(op), at(i, i + op.len())));
                i += op.len();
            }
        }
    }
    if let Some((o, p)) = open.pop() {
        return Err((format!("this {o:?} is never closed"), at(p, p + 1)));
    }
    if !fresh {
        out.push((Tok::Newline, at(b.len(), b.len())));
    }
    out.extend(indents[1..].iter().map(|_| (Tok::Dedent, at(b.len(), b.len()))));
    out.push((Tok::End, at(b.len(), b.len())));
    Ok(out)
}

/// A file's top-level statements: where each starts, where it ends, its first line (from 1). A block's lines and its
/// `else`, `elif`, `except` belong to it; blank lines and comments between belong to none.
pub fn pieces(text: &str) -> Vec<(usize, usize, u32)> {
    let b = text.as_bytes();
    let mut out: Vec<(usize, usize, u32)> = Vec::new();
    let (mut i, mut line, mut deep) = (0, 1, 0i32);
    while i < b.len() {
        // at the start of a line outside every bracket and text
        let start = i;
        let first = line;
        let blank = b[i..].iter().find(|c| !matches!(c, b' ' | b'\t' | b'\r')).is_none_or(|c| matches!(c, b'\n' | b'#'));
        // to the end of the logical line
        let mut end = i;
        loop {
            match b.get(i) {
                None => break,
                Some(b'\n') => {
                    line += 1;
                    i += 1;
                    if deep <= 0 {
                        break;
                    }
                }
                Some(b'\\') => {
                    line += (b.get(i + 1) == Some(&b'\n')) as u32;
                    i += 2;
                }
                Some(b'#') => {
                    while i < b.len() && b[i] != b'\n' {
                        i += 1;
                    }
                }
                Some(b'"' | b'\'') => {
                    let n = string_end(&text[i..]).map_or_else(|| b[i..].iter().position(|c| *c == b'\n').unwrap_or(b.len() - i), |e| e.0);
                    line += b[i..i + n].iter().filter(|c| **c == b'\n').count() as u32;
                    i += n;
                    end = i;
                }
                Some(c) => {
                    match c {
                        b'(' | b'[' | b'{' => deep += 1,
                        b')' | b']' | b'}' => deep -= 1,
                        _ => {}
                    }
                    if !c.is_ascii_whitespace() {
                        end = i + 1;
                    }
                    i += 1;
                }
            }
        }
        deep = 0;
        if blank {
            continue;
        }
        let word: String = text[start..end].chars().take_while(|c| is_name(*c)).collect();
        let joins = matches!(b[start], b' ' | b'\t') || matches!(&*word, "else" | "elif" | "except" | "finally")
            || out.last().is_some_and(|p| b[p.0] == b'@' && !text[p.0..p.1].contains('\n'));
        match out.last_mut().filter(|_| joins) {
            Some(last) => last.1 = end,
            None => out.push((start, end, first)),
        }
    }
    out
}

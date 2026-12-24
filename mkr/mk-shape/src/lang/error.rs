//! A mistake in a shape file: what is wrong, where, what the values were, and the nearest right name.

use std::fmt;
use std::rc::Rc;

use super::ast::{Name, Piece, Span};

pub type Res<T> = Result<T, Box<Error>>;

/// A place in a file.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub file: String,
    /// From 1.
    pub line: u32,
    pub col: u32,
    /// The source line, and how many characters of it are meant.
    pub text: String,
    pub width: u32,
    /// The function it is in; empty at the top.
    pub within: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    /// Python's name for its kind: `ValueError`, `NameError`...
    pub kind: Name,
    pub message: String,
    /// Where it happened first, then the calls that led there.
    pub at: Vec<Place>,
    /// The values the failing expression read: (its source, the value).
    pub values: Vec<(String, String)>,
    /// `did you mean ...`
    pub hint: Option<String>,
}

pub fn error(kind: &str, message: impl Into<String>) -> Box<Error> {
    Box::new(Error { kind: Rc::from(kind), message: message.into(), at: Vec::new(), values: Vec::new(), hint: None })
}
pub fn fail<T>(kind: &str, message: impl Into<String>) -> Res<T> {
    Err(error(kind, message))
}
pub fn type_error(message: impl Into<String>) -> Box<Error> {
    error("TypeError", message)
}
pub fn value_error(message: impl Into<String>) -> Box<Error> {
    error("ValueError", message)
}

impl Error {
    pub fn hint(mut self: Box<Self>, hint: impl Into<String>) -> Box<Error> {
        self.hint = Some(hint.into());
        self
    }
    /// Offers the names nearest to a wrong one.
    pub fn nearest<'a>(self: Box<Self>, wrong: &str, names: impl IntoIterator<Item = &'a str>) -> Box<Error> {
        match nearest(wrong, names) {
            Some(n) => self.hint(format!("did you mean {n}?")),
            None => self,
        }
    }
    pub(crate) fn place(&mut self, piece: &Piece, at: Span, within: &str) {
        let (line, col) = piece.place(at);
        let text = piece.text.lines().nth((line - piece.line.get()) as usize).unwrap_or("").to_owned();
        let room = text.chars().count() as u32 + 1;
        let width = (piece.source(at).lines().next().unwrap_or("").chars().count() as u32).clamp(1, room.saturating_sub(col).max(1));
        self.at.push(Place { file: piece.file.to_string(), line, col, text, width, within: within.to_owned() });
    }
}

/// `file:line:col: ValueError: message`, the line with a mark under it, the values, the hint, the calls.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(p) = self.at.first() {
            write!(f, "{}:{}:{}: ", p.file, p.line, p.col)?;
        }
        write!(f, "{}: {}", self.kind, self.message)?;
        if let Some(h) = &self.hint {
            write!(f, " ({h})")?;
        }
        if let Some(p) = self.at.first() {
            let pad: String = p.text.chars().take(p.col as usize - 1).map(|c| if c == '\t' { '\t' } else { ' ' }).collect();
            write!(f, "\n    {}\n    {pad}{}", p.text, "^".repeat(p.width as usize))?;
        }
        for (name, value) in &self.values {
            write!(f, "\n    {name} = {value}")?;
        }
        for (i, p) in self.at.iter().enumerate().skip(1).take(8) {
            write!(f, "\n  {} called at {}:{}:{}", self.at[i - 1].within, p.file, p.line, p.col)?;
        }
        Ok(())
    }
}
impl std::error::Error for Error {}

/// The name nearest to a wrong one, if any is near: few letters changed, missing, added or swapped.
pub fn nearest<'a>(wrong: &str, names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let w: Vec<char> = wrong.to_lowercase().chars().collect();
    let most = (w.len() / 3).clamp(1, 3);
    let mut best: Option<(usize, &str)> = None;
    for n in names {
        let c: Vec<char> = n.to_lowercase().chars().collect();
        if n == wrong || c.len().abs_diff(w.len()) > most {
            continue;
        }
        // Damerau-Levenshtein over three rows
        let mut rows = [vec![0; c.len() + 1], (0..=c.len()).collect::<Vec<usize>>(), vec![0; c.len() + 1]];
        for i in 1..=w.len() {
            rows[2][0] = i;
            for j in 1..=c.len() {
                let same = (w[i - 1] != c[j - 1]) as usize;
                let mut d = (rows[1][j] + 1).min(rows[2][j - 1] + 1).min(rows[1][j - 1] + same);
                if i > 1 && j > 1 && w[i - 1] == c[j - 2] && w[i - 2] == c[j - 1] {
                    d = d.min(rows[0][j - 2] + 1);
                }
                rows[2][j] = d;
            }
            rows.rotate_left(1);
        }
        let d = rows[1][c.len()];
        if d <= most && best.is_none_or(|b| d < b.0) {
            best = Some((d, n));
        }
    }
    best.map(|b| b.1)
}

//! The tree of a shape file: what the parser makes, with every name already bound to its place. The engine runs it as it
//! is; `formula/` compiles a function's tree to a loop and to the graphics card.

use std::cell::Cell;
use std::rc::Rc;

pub use mk_base::expr::python::{Bin, Cmp, Un};

use super::value::Value;
use super::words::Word;

/// A name in the source.
pub type Name = Rc<str>;

/// A stretch of source: bytes from the start of its [`Piece`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub from: u32,
    pub to: u32,
}

/// One top-level statement's text and where it stands now. A statement that is kept over an edit above it only moves: its
/// tree and the functions made of it stay, `line` is set anew.
#[derive(Debug)]
pub struct Piece {
    pub file: Rc<str>,
    pub text: Box<str>,
    /// The line of its first character, from 1.
    pub line: Cell<u32>,
}

impl Piece {
    /// Line and column (from 1) of a span's start.
    pub fn place(&self, at: Span) -> (u32, u32) {
        let before = &self.text[..self.text.floor_char_boundary(at.from as usize)];
        let line = before.matches('\n').count() as u32;
        let col = before.rsplit('\n').next().unwrap_or("").chars().count() as u32;
        (self.line.get() + line, col + 1)
    }
    pub fn source(&self, at: Span) -> &str {
        self.text.get(at.from as usize..at.to as usize).unwrap_or("")
    }
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub at: Span,
    pub kind: Kind,
}

/// Where a name lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Var {
    /// A slot of the function's own frame ([`Def::locals`]). One that an inner function shares holds a [`Value::Cell`].
    Local(u16),
    /// A cell the function brought from where it was made ([`Def::captures`]).
    Captured(u16),
    /// A top-level name of the file ([`super::engine::Globals`]); one the file never gives is the host's, or a mistake.
    Global(u32),
}

#[derive(Clone, Debug)]
pub enum Kind {
    Const(Value),
    Name(Var, Name),
    Unary(Un, Box<Expr>),
    Binary(Bin, Box<[Expr; 2]>),
    /// `and`: true, `or`: false.
    Bool(bool, Box<[Expr]>),
    /// `a < b <= c`
    Compare(Box<Expr>, Box<[(Cmp, Expr)]>),
    /// Then, test, else.
    If(Box<[Expr; 3]>),
    Call(Box<Call>),
    Attr(Box<Expr>, Word, Name),
    Item(Box<[Expr; 2]>),
    Slice(Box<[Option<Expr>; 3]>),
    Tuple(Box<[Expr]>),
    List(Box<[Expr]>),
    Set(Box<[Expr]>),
    /// `None: value` is `**value`.
    Dict(Box<[(Option<Expr>, Expr)]>),
    /// `*value` in a call or a list.
    Star(Box<Expr>),
    Lambda(Rc<Def>),
    Comp(Box<Comp>),
    /// An f-string.
    Join(Box<[Part]>),
    /// `name := value`
    Walrus(Var, Name, Box<Expr>),
    /// The same expression, which only reads and reckons: marked for the engine (`plain`), nothing to anyone else.
    Plain(Box<Expr>, Tries),
}

#[derive(Clone, Debug)]
pub struct Call {
    pub func: Expr,
    pub args: Box<[Expr]>,
    /// `None`: `**value`.
    pub named: Box<[(Option<Name>, Expr)]>,
    /// The arguments hold a `*` or a `**`.
    pub spread: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gathers {
    List,
    Set,
    Dict,
    Generator,
}

/// How often in a row an expression could not be run the short way.
#[derive(Clone, Debug, Default)]
pub struct Tries(std::cell::Cell<u8>);
impl Tries {
    /// Whether to try again: not after three failures, but now and then, for its values may be of another kind by now.
    #[inline]
    pub fn worth(&self) -> bool {
        let n = self.0.get();
        self.0.set(if n == u8::MAX { 4 } else { n + 1 });
        n < 3 || n % 64 == 0
    }
    #[inline]
    pub fn went(&self) {
        self.0.set(0);
    }
}

/// A comprehension; its targets are slots of the frame around it, `slots` in number from `first`.
#[derive(Clone, Debug)]
pub struct Comp {
    pub kind: Gathers,
    /// A dict's key.
    pub key: Option<Expr>,
    pub value: Expr,
    pub loops: Box<[Loop]>,
    pub first: u16,
    pub slots: u16,
}
#[derive(Clone, Debug)]
pub struct Loop {
    pub target: Target,
    pub over: Expr,
    pub tests: Box<[Expr]>,
}

/// A piece of an f-string: text, or a value with its conversion (`!r`) and its format.
#[derive(Clone, Debug)]
pub enum Part {
    Text(Box<str>),
    Value(Expr, Option<char>, Option<Box<Expr>>),
}

/// What an assignment writes to.
#[derive(Clone, Debug)]
pub enum Target {
    Name(Var, Name, Span),
    Item(Box<[Expr; 2]>, Span),
    Attr(Box<Expr>, Name, Span),
    /// `a, *b = ...`: the parts, and which one takes the rest.
    Tuple(Box<[Target]>, Option<usize>, Span),
}

pub type Block = Box<[Stmt]>;

#[derive(Clone, Debug)]
pub struct Stmt {
    pub at: Span,
    pub kind: Do,
    /// Typed code for it and those after it that only compute.
    pub(super) stretch: super::typed::Stretch,
}
impl Stmt {
    pub fn new(at: Span, kind: Do) -> Stmt {
        Stmt { at, kind, stretch: Default::default() }
    }
}

#[derive(Clone, Debug)]
pub enum Do {
    Expr(Expr),
    Assign(Box<[Target]>, Expr),
    /// `a += b`: in place for a list, a set, an array.
    Update(Target, Bin, Expr),
    For(Box<Loop>, Block, Block),
    While(Expr, Block, Block),
    If(Expr, Block, Block),
    Def(Var, Name, Rc<Def>),
    /// `nonlocal a, b`: the names of the function around, from here changed too.
    Outer(Box<[Name]>),
    Return(Option<Expr>),
    Break,
    Continue,
    Pass,
    Del(Box<[Target]>),
    /// The error's name (`ValueError`) and its message.
    Raise(Option<(Name, Option<Expr>)>),
    Assert(Expr, Option<Expr>),
    Try(Block, Box<[Catch]>, Block),
    /// A block, and what is done after it however it ends.
    Finally(Block, Block),
    /// Another shape file as a value, or names out of it.
    Import(Name, Var, Name),
    ImportNames(Name, Box<[(Name, Var, Name)]>),
}

/// `except (A, B) as e:`
#[derive(Clone, Debug)]
pub struct Catch {
    /// Empty: any.
    pub names: Box<[Name]>,
    pub bind: Option<(Var, Name)>,
    pub body: Block,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Takes {
    One,
    /// `*args`
    Rest,
    /// After `*`: by name only.
    Named,
    /// `**kwargs`
    RestNamed,
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: Name,
    pub takes: Takes,
    pub default: Option<Expr>,
}

/// A function's definition: a `def` or a `lambda` (whose body is one `return`). Parameters are the first slots of its
/// frame, in order.
#[derive(Debug)]
pub struct Def {
    pub name: Name,
    pub doc: Option<Box<str>>,
    pub params: Box<[Param]>,
    /// Each of them takes one value, by its place or its name.
    pub plain: bool,
    pub body: Block,
    /// `@cached`: what it gave for the same arguments is kept.
    pub cached: bool,
    /// The body of a `class`: the functions in it do not see its names.
    pub class: bool,
    /// Every slot's name.
    pub locals: Box<[Name]>,
    /// The slots an inner function shares.
    pub cells: Box<[u16]>,
    /// The names of outer functions it reads, and where they are in the frame it is made in.
    pub captures: Box<[(Name, Var)]>,
    pub piece: Rc<Piece>,
    pub at: Span,
    /// Its typed code, once it was called often enough.
    pub(super) quick: super::typed::Quick,
}

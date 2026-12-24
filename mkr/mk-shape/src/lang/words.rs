//! The attributes and methods the language knows, as numbers: no text is compared while a file runs.

macro_rules! words { ($($name:ident $text:literal)*) => {
    /// An attribute's name. [`Word::Other`] is one only a host or a module can have.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[allow(non_camel_case_types)]
    pub enum Word { $($name,)* Other }
    impl Word {
        pub fn of(name: &str) -> Word {
            match name { $($text => Word::$name,)* _ => Word::Other }
        }
    }
} }

words! {
    append "append" extend "extend" insert "insert" pop "pop" remove "remove" index "index" count "count" sort "sort" reverse "reverse"
    clear "clear" copy "copy" get "get" keys "keys" values "values" items "items" update "update" setdefault "setdefault" popitem "popitem"
    add "add" discard "discard" union "union" intersection "intersection" difference "difference"
    symmetric_difference "symmetric_difference" issubset "issubset" issuperset "issuperset" isdisjoint "isdisjoint"
    start "start" stop "stop" step "step" most_common "most_common" elements "elements" subtract "subtract" join "join" split "split" rsplit "rsplit" splitlines "splitlines" strip "strip" lstrip "lstrip" rstrip "rstrip" lower "lower" upper "upper"
    title "title" capitalize "capitalize" startswith "startswith" endswith "endswith" replace "replace" find "find" rfind "rfind"
    partition "partition" rpartition "rpartition" isdigit "isdigit" isalpha "isalpha" isalnum "isalnum" isidentifier "isidentifier" isspace "isspace"
    isupper "isupper" islower "islower" format "format" ljust "ljust" rjust "rjust" center "center" zfill "zfill" removeprefix "removeprefix"
    removesuffix "removesuffix" is_integer "is_integer"
    at_x "x" at_y "y" at_z "z" at_w "w" length "length" normalized "normalized" cross "cross" lerp "lerp" angle "angle"
    shape "shape" ndim "ndim" size "size" dtype "dtype" T "T" reshape "reshape" ravel "ravel" flatten "flatten" astype "astype" tolist "tolist"
    item "item" sum "sum" mean "mean" std "std" var "var" min "min" max "max" argmin "argmin" argmax "argmax" argsort "argsort" any "any" all "all"
    cumsum "cumsum" cumprod "cumprod" prod "prod" ptp "ptp" dot "dot" transpose "transpose" swapaxes "swapaxes" squeeze "squeeze" clip "clip" round "round"
    repeat "repeat" take "take" fill "fill" nonzero "nonzero" searchsorted "searchsorted" diagonal "diagonal" trace "trace" flat "flat" name "name"
    real "real" conj "conj" nbytes "nbytes"
    random "random" uniform "uniform" normal "normal" standard_normal "standard_normal" integers "integers" choice "choice" permutation "permutation"
    shuffle "shuffle" exponential "exponential" standard_exponential "standard_exponential" lognormal "lognormal" poisson "poisson" power "power"
}

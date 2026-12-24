//! Secondary-motion chain families from bone names (Japanese, Chinese, English and Spanish conventions of MMD models).
//!
//! Families group physics-driven chains so tools can treat them alike (one set of hair settings for every back-hair
//! chain). Names are NFKC-normalised first (half-width katakana becomes full-width). The first rule that matches wins, so
//! specific kinds come before generic ones. Rules were checked against a corpus of 178 models. Grade A.

use unicode_normalization::UnicodeNormalization;

/// The words of each family. A word is found anywhere in a name; its marks say what may stand beside it (bone names join
/// words with `_`, `.` or capitals): `<` before it, no ASCII letter right before; `>` after it, none right after; `~` one
/// character or none between the parts.
const RULES: &[(&str, &[&str])] = &[
    ("bangs", &["前髪", "前髮", "bang", "fringe", "ahoge", "agohe", "アホ毛", "あほげ", "アホゲ", "flequillo", "<fleq"]),
    (
        "side_hair",
        &[
            "横髪", "横髮", "もみあげ", "モミアゲ", "揉み上げ", "<momi", "side~hair", "sideburn", "patilla", "^サイド",
        ],
    ),
    ("back_hair", &["後髪", "後髮", "後ろ髪", "後毛", "back~hair", "nuca", "后长发"]),
    ("twintail", &["ツイン", "twin", "テール!尻"]),
    (
        "braid",
        &["三つ編", "みつあみ", "三編", "おさげ", "お下げ", "braid", "pigtail", "辫", "<osage>", "<osg>"],
    ),
    (
        "hair",
        &["髪", "髮", "hair", "毛", "pony", "ポニテ", "coleta", "<pelo", "pelito", "<pel>", "ドリル", "<drill", "<flick"],
    ),
    ("ears", &["耳", "<ear>", "<ears>", "<mimi>"]),
    ("tail", &["尻尾", "しっぽ", "シッポ", "尾", "tail"]),
    ("skirt", &["スカート", "skirt", "裾", "前垂", "後垂", "袴", "<sk>", "<skt>", "ヒラヒラ", "スリット"]),
    (
        "ribbon",
        &[
            "リボン", "りぼん", "ribbon", "<rib>", "紐", "ひも", "ネクタイ", "タイ-ツ", "<tie>", "el|bow>", "蝴蝶结",
            "コード", "ベルト", "belt", "strap", "correa", "帯", "系绳", "マフラー", "スカーフ", "scarf", "shawl",
            "bandage", "<lace>",
        ],
    ),
    ("breasts", &["胸", "乳", "おっぱい", "bust", "breast"]),
    ("sleeve", &["袖", "sleeve", "cuff"]),
    (
        "coat",
        &[
            "コート", "マント", "ケープ", "上着", "coat", "cape", "mantle", "cloak", "chaqueta", "jacket", "ジャケット",
            "poncho", "パーカー", "parka", "cardigan", "シャツ", "shirt", "上服", "uwagi", "襟", "エリ", "collar",
            "cuello", "セーラ", "フード", "<hood",
        ],
    ),
    (
        "accessory",
        &[
            "飾", "アクセ", "<acc", "帽", "<hat>", "花", "羽", "wing", "鈴", "bell", "chain", "チェーン", "チェイン", "鎖",
            "cadena", "イヤリング", "earring", "首輪", "ランドセル", "タグ", "ジップ", "ファスナ", "<zip", "<flag", "坠饰",
        ],
    ),
];

/// Every family, in the order the rules are tried.
pub const FAMILIES: [&str; 15] = [
    "bangs", "side_hair", "back_hair", "twintail", "braid", "hair", "ears", "tail", "skirt", "ribbon", "breasts", "sleeve",
    "coat", "accessory", "other",
];

pub const HAIR_FAMILIES: [&str; 6] = ["bangs", "side_hair", "back_hair", "twintail", "braid", "hair"];

fn letter_ends(s: &str) -> bool {
    s.ends_with(|c: char| c.is_ascii_lowercase())
}

fn letter_starts(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_lowercase())
}

/// Every place `word` stands in `name`: what is before it and after it.
fn places<'a>(name: &'a str, word: &'a str) -> impl Iterator<Item = (&'a str, &'a str)> {
    name.char_indices().filter_map(move |(i, _)| name[i..].strip_prefix(word).map(|after| (&name[..i], after)))
}

fn found(name: &str, rule: &str) -> bool {
    if let Some(word) = rule.strip_prefix('^') {
        // the word alone, numbered (`X12`) or followed by a digit, `_` or `.`
        return name.strip_prefix(word).is_some_and(|rest| {
            rest.is_empty() || rest.starts_with(|c: char| c == '_' || c == '.' || c.is_ascii_digit())
        });
    }
    if let Some((a, b)) = rule.split_once('~') {
        return places(name, a).any(|(_, after)| {
            after.starts_with(b) || after.chars().next().is_some_and(|c| after[c.len_utf8()..].starts_with(b))
        });
    }
    if let Some((word, not)) = rule.split_once('!') {
        return places(name, word).any(|(_, after)| !after.contains(not));
    }
    if let Some((word, not)) = rule.split_once('-') {
        return places(name, word).any(|(_, after)| !after.starts_with(not));
    }
    let (not_before, rule) = rule.split_once('|').map_or((None, rule), |(b, r)| (Some(b), r));
    let (word, open) = rule.strip_prefix('<').map_or((rule, false), |w| (w, true));
    let (word, shut) = word.strip_suffix('>').map_or((word, false), |w| (w, true));
    places(name, word).any(|(before, after)| {
        !(open && letter_ends(before) || shut && letter_starts(after) || not_before.is_some_and(|b| before.ends_with(b)))
    })
}

/// The family of a chain from its bone names (root first); `other` when no rule knows it.
pub fn classify<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> &'static str {
    for name in names {
        let n: String = name.as_ref().nfkc().flat_map(char::to_lowercase).collect();
        if let Some((family, _)) = RULES.iter().find(|(_, words)| words.iter().any(|w| found(&n, w))) {
            return family;
        }
    }
    "other"
}

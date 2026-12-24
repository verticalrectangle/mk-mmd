//! Semantic bone names and the names models use for them.
//!
//! MMD models share a standard skeleton named in Japanese (左腕), which an import may write with the side last (腕.L).
//! Names are matched NFKC-normalised, so full-width digits and letters match half-width ones (人指１ is 人指1).

use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

/// The bones of the middle: semantic name, the PMX names it goes by.
pub const CENTER: &[(&str, &[&str])] = &[
    ("root", &["全ての親"]),
    ("view_center", &["操作中心"]),
    ("center", &["センター"]),
    ("groove", &["グルーブ"]),
    ("waist", &["腰"]),
    ("lower_body", &["下半身"]),
    ("upper_body", &["上半身"]),
    ("upper_body2", &["上半身2"]),
    ("upper_body3", &["上半身3"]),
    ("neck", &["首"]),
    ("head", &["頭"]),
    ("eyes", &["両目"]),
];

/// The bones of a side, as `<stem>.L` and `<stem>.R`: semantic stem, the PMX stems it goes by.
pub const SIDED: &[(&str, &[&str])] = &[
    ("eye", &["目"]),
    ("shoulder_p", &["肩P"]),
    ("shoulder", &["肩"]),
    ("shoulder_c", &["肩C"]),
    ("arm", &["腕"]),
    ("arm_twist", &["腕捩"]),
    ("arm_twist1", &["腕捩1"]),
    ("arm_twist2", &["腕捩2"]),
    ("arm_twist3", &["腕捩3"]),
    ("elbow", &["ひじ", "肘"]),
    ("wrist_twist", &["手捩"]),
    ("wrist_twist1", &["手捩1"]),
    ("wrist_twist2", &["手捩2"]),
    ("wrist_twist3", &["手捩3"]),
    ("wrist", &["手首"]),
    ("thumb0", &["親指0"]),
    ("thumb1", &["親指1"]),
    ("thumb2", &["親指2"]),
    ("thumb_tip", &["親指先"]),
    ("index1", &["人指1", "人差指1"]),
    ("index2", &["人指2", "人差指2"]),
    ("index3", &["人指3", "人差指3"]),
    ("index_tip", &["人指先", "人差指先"]),
    ("middle1", &["中指1"]),
    ("middle2", &["中指2"]),
    ("middle3", &["中指3"]),
    ("middle_tip", &["中指先"]),
    ("ring1", &["薬指1"]),
    ("ring2", &["薬指2"]),
    ("ring3", &["薬指3"]),
    ("ring_tip", &["薬指先"]),
    ("little1", &["小指1"]),
    ("little2", &["小指2"]),
    ("little3", &["小指3"]),
    ("little_tip", &["小指先"]),
    ("leg", &["足"]),
    ("knee", &["ひざ", "膝"]),
    ("ankle", &["足首"]),
    ("toe", &["つま先", "足つま先"]),
    ("leg_ik", &["足IK"]),
    ("toe_ik", &["つま先IK"]),
    ("leg_ik_parent", &["足IK親"]),
    ("leg_d", &["足D"]),
    ("knee_d", &["ひざD"]),
    ("ankle_d", &["足首D"]),
    ("toe_ex", &["足先EX"]),
    ("waist_cancel", &["腰キャンセル"]),
];

/// Each finger's semantic stems, root to tip.
pub const FINGERS: &[(&str, &[&str])] = &[
    ("thumb", &["thumb0", "thumb1", "thumb2", "thumb_tip"]),
    ("index", &["index1", "index2", "index3", "index_tip"]),
    ("middle", &["middle1", "middle2", "middle3", "middle_tip"]),
    ("ring", &["ring1", "ring2", "ring3", "ring_tip"]),
    ("little", &["little1", "little2", "little3", "little_tip"]),
];

/// Semantic expression names and the morphs that make them, the first a model has counting.
pub const MORPHS: &[(&str, &[&str])] = &[
    ("blink", &["まばたき", "瞬き", "blink"]),
    ("wink_l", &["ウィンク", "ウインク", "wink"]),
    ("wink_r", &["ウィンク右", "ウインク右", "wink_r", "wink right"]),
    ("wink2_l", &["ウィンク２", "ウィンク2", "ウインク２"]),
    ("wink2_r", &["ｳｨﾝｸ２右", "ウィンク２右", "ウィンク2右"]),
    ("smile_eyes", &["笑い", "smile"]),
    ("a", &["あ", "a"]),
    ("i", &["い", "i"]),
    ("u", &["う", "u"]),
    ("e", &["え", "e"]),
    ("o", &["お", "o"]),
    ("a2", &["あ２", "あ2"]),
    ("n", &["ん"]),
    ("cheerful", &["にこり", "にっこり", "cheerful"]),
    ("serious", &["真面目", "serious"]),
    ("troubled", &["困る", "troubled"]),
    ("angry", &["怒り", "angry"]),
    ("sad", &["悲しみ", "悲しい", "sad"]),
    ("surprised", &["びっくり", "surprised"]),
    ("brow_up", &["上", "眉上"]),
    ("brow_down", &["下", "眉下"]),
    ("jito", &["じと目", "ジト目"]),
    ("calm", &["なごみ"]),
    ("sleepy", &["ねむい", "眠い", "sleepy"]),
    ("hau", &["はぅ"]),
    ("star_eyes", &["星目"]),
    ("heart_eyes", &["はぁと", "ハート目", "ハート"]),
    ("pupils_small", &["瞳小"]),
    ("mouth_smile", &["口角上げ", "にやり", "∧"]),
    ("mouth_down", &["口角下げ"]),
    ("smug", &["ドヤ顔", "ドヤ", "smug"]),
    ("mouth_wide", &["口横広げ"]),
    ("omega", &["ω", "ω□"]),
    ("tongue", &["ぺろっ", "てへぺろ"]),
    ("blush", &["照れ", "赤面", "頬染め"]),
    ("tears", &["涙"]),
    ("pale", &["青ざめ", "青ざめる"]),
];

/// The bones any standard model is expected to have (the others are reported as missing, not as errors).
pub const REQUIRED: &[&str] = &[
    "center", "lower_body", "upper_body", "neck", "head", "shoulder.L", "arm.L", "elbow.L", "wrist.L", "leg.L",
    "knee.L", "ankle.L", "leg_ik.L", "shoulder.R", "arm.R", "elbow.R", "wrist.R", "leg.R", "knee.R", "ankle.R",
    "leg_ik.R",
];

/// The sides, and the character a PMX name says each with.
pub const SIDES: [(char, char); 2] = [('L', '左'), ('R', '右')];

/// A name as names are compared: NFKC, without spaces around it.
pub fn norm(name: &str) -> String {
    if name.is_ascii() {
        return name.trim().to_owned();
    }
    let s: String = name.nfkc().collect();
    let t = s.trim();
    if t.len() == s.len() { s } else { t.to_owned() }
}

/// The side and the stem of a bone, from its PMX name (左腕, 腰キャンセル左) or, without one, its name in the scene
/// (腕.L).
pub fn split_side(name_j: &str, name: &str) -> (Option<char>, String) {
    let n = norm(name_j);
    if !n.is_empty() {
        for (side, jp) in SIDES {
            let stem = n.strip_prefix(jp).or_else(|| n.strip_suffix(jp)).filter(|s| !s.is_empty());
            if let Some(stem) = stem {
                return (Some(side), stem.to_owned());
            }
        }
        return (None, n);
    }
    let b = norm(name);
    let side = match b.as_bytes() {
        [.., b'.' | b'_', b'L'] => 'L',
        [.., b'.' | b'_', b'R'] => 'R',
        _ => return (None, b),
    };
    (Some(side), b[..b.len() - 2].to_owned())
}

/// Semantic name -> the scene's bone name, in `all_semantic`'s order. `bones` gives each bone's name in the scene and
/// its PMX name (`""` when it has none); of two bones that go by one name the first counts.
pub fn build_map<'a>(bones: impl IntoIterator<Item = (&'a str, &'a str)>) -> Vec<(String, String)> {
    let mut index: HashMap<(Option<char>, String), &str> = HashMap::new();
    for (name, name_j) in bones {
        index.entry(split_side(name_j, name)).or_insert(name);
    }
    let hit = |side: Option<char>, cands: &[&str]| {
        cands.iter().find_map(|c| index.get(&(side, norm(c))).filter(|b| !b.is_empty())).map(|b| b.to_string())
    };
    let mut out = Vec::new();
    for (sem, cands) in CENTER {
        out.extend(hit(None, cands).map(|b| (sem.to_string(), b)));
    }
    for (stem, cands) in SIDED {
        for (side, _) in SIDES {
            out.extend(hit(Some(side), cands).map(|b| (format!("{stem}.{side}"), b)));
        }
    }
    out
}

/// Semantic expression name -> the model's morph, matched NFKC-normalised and whatever the case; of two morphs that
/// normalise alike the later one.
pub fn morph_map<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<(&'static str, &'a str)> {
    let index: HashMap<String, &str> = names.into_iter().map(|n| (norm(n).to_lowercase(), n)).collect();
    MORPHS
        .iter()
        .filter_map(|(sem, cands)| {
            let hit = cands.iter().find_map(|c| index.get(&norm(c).to_lowercase()))?;
            (!hit.is_empty()).then_some((*sem, *hit))
        })
        .collect()
}

/// Every semantic name this map knows, in a stable order.
pub fn all_semantic() -> Vec<String> {
    let sided = SIDED.iter().flat_map(|(stem, _)| SIDES.map(|(side, _)| format!("{stem}.{side}")));
    CENTER.iter().map(|(n, _)| n.to_string()).chain(sided).collect()
}

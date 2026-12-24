//! What each metric measures and which arguments it takes, in words: `mk check --list`, the site's Checks tab.

/// A metric in words: its name, what it measures, each argument and what it means.
pub type Words = (&'static str, &'static str, &'static [(&'static str, &'static str)]);

pub const WORDS: &[Words] = &[
    (
        "framing",
        "Subject inside the frame for every output aspect: each point projected through each output's own camera of \
         the shot in the cut (timeline markers respected) at that output's size. Value: the smallest margin to the \
         safe area over all frames, points and outputs, as a fraction of the frame (negative = outside the safe \
         area). Through a fisheye whose image circle shows inside the frame, the circle's edge bounds it too.",
        &[
            ("points", "bones (head position) or expressions (default head and neck)"),
            ("cast", "cast member whose bones are meant"),
            ("outputs", "output names (default: all in mk.toml)"),
            ("safe", "safe-area margin as a fraction of each side (default 0.05)"),
        ],
    ),
    (
        "occlusion",
        "Is the subject hidden behind something? Rays from the active camera to subject points; hits on the \
         subject's own meshes do not count. Value: the largest share of blocked points on any frame (0..1).",
        &[
            ("points", "expressions giving a point or a list of points (default the cast's head and chest)"),
            ("cast", "cast member: its meshes are the subject (or ignore_models = [armature names])"),
            ("ignore", "object names that never count as blockers (glass, hair cards)"),
        ],
    ),
    (
        "camera_inside",
        "Camera inside a closed mesh a render shows (a wall, a car body, a head): rays in six directions all hit \
         back faces of the same object; hidden objects (colliders) and `ignore` are passed through. Value: the \
         number of such frames.",
        &[
            ("ignore", "object names a camera may sit inside (glow and haze volumes)"),
        ],
    ),
    (
        "form",
        "How blocky a prop or object set is, from its evaluated geometry at one frame (what a render shows: hidden \
         colliders and objects hidden from render do not count). Value: boxiness 0..1, area-weighted over loose \
         parts: 1 - (1 - cuboid)(1 - flat_sharp), where cuboid is how much a part is a box (its surface is flat \
         faces on three orthogonal axes: stacked box primitives, bevelled or not) and flat_sharp the share of its \
         surface in large flat patches (normals within 3 degrees, from 12% of the prop's diameter across) whose rims \
         turn more than 65 degrees (no bevel). `flat` (all large flat area) and `hard_edges` (sharp share of the \
         edge length around large patches) are reported for reading. Smooth, lofted or subdivided forms and rounded \
         plates score ~0; a stack of boxes ~0.9; hero props must stay under 0.25. `worst_parts` names the objects \
         and parts to fix. Architectural boxes: exclude / exempt them.",
        &[
            ("prop", "prop root name (or a list): every object a render shows under it, characters excluded"),
            ("objects", "object names measured as given (besides or instead of prop)"),
            ("exclude", "object names or fnmatch patterns left out entirely (hidden or internal geometry)"),
            (
                "exempt",
                "names or patterns measured and listed but weighed at exempt_weight (walls, gantries, barriers); \
                 objects tagged mk_form_exempt in the scene and `card_extra.form_exempt` of the project's [[prop]] \
                 count too",
            ),
            ("exempt_weight", "weight of exempt parts, 0 (default: ignored) .. 1 (like the rest)"),
            ("frame", "Blender frame to measure at (default: the project's frame0, else the scene as it stands)"),
            ("hard_edge_deg", "dihedral angle above which an edge is hard (default 65)"),
            ("worst", "how many parts, objects and panels the detail lists (default 6)"),
        ],
    ),
    (
        "strum",
        "The strum hand against the strings at every stroke of a strum spec. With a pick: the largest distance (mm) \
         of the pick tip from the nearest string at the strike of a DOWN stroke (the pick meets the lowest string at \
         its strike time), with the timing of the strikes in `detail` (when the tip really crosses the first string \
         against the planned strike time); a picking spec (rhythm \"notes\") is judged at every stroke against the \
         string its note is played on. With the fingers (technique \"fingers\", the spec's or the card's): every \
         rest stroke, by the plucking finger's last phalanx: the gap of its skin nearest the note's string when that \
         skin crosses the string's axis toward the lower strings, and the time it does against the stroke's. The \
         strokes are the project's: `[perform.<cast>] strum` replayed on its timeline.",
        &[
            ("cast", "cast member whose strum is checked (default: the only one)"),
            ("hand", "R (default) | L: the strum hand"),
            ("pick", "the pick object (default <prop>_pick, built with the guitar)"),
            (
                "tip",
                "metres from the pick object's origin to its tip along its x (default: the card's pick.tip, 0.008)",
            ),
            (
                "strokes",
                "down (the default for a strum: the value is the worst down stroke) | all (the default for picking \
                 and for the fingers)",
            ),
        ],
    ),
    (
        "prop_body",
        "How deep a prop's geometry sinks into the character's collision bodies (rig.json: the torso, hips, legs, \
         neck and head by default, not the arms and hands that hold it): the deepest vertex over the frames (mm). \
         The bodies are capsules a little fatter than the skin, so a few millimetres is a prop resting on the body; \
         look before fixing.",
        &[
            ("cast", "cast member (needs its rig.json)"),
            ("prop", "the prop (its evaluated geometry, as a render shows it)"),
            (
                "bones",
                "semantic bone names whose bodies count (default upper_body, upper_body2, lower_body, neck, head, \
                 leg.L, leg.R, knee.L, knee.R)",
            ),
            ("exclude", "object names or patterns of the prop that do not count (a cable, a pick)"),
            ("samples", "vertices tested (default 4000, evenly spread)"),
            ("frame", "frame the prop's geometry is read at"),
        ],
    ),
    (
        "wrist_bend",
        "How far a hand bends away from its forearm while a move holds it at its place: the angle between the \
         forearm (elbow to wrist) and the hand (wrist to the middle finger's knuckle). The moves library keeps it \
         under 60. Value: the largest, in degrees.",
        &[
            ("cast", "cast member (its [[move.<cast>]] and rig)"),
            ("sides", "L R (default both)"),
        ],
    ),
    (
        "hand_mirror",
        "A two-hand move's hands mirror each other across the body: each hand's wrist and middle knuckle against the \
         other's turned over the body's middle, in the frame of the upper body they ride, on the frames such a move \
         holds both hands at their places; a move whose wrists cross (the butterfly) has its right hand the \
         library's CROSS in front of the left, which is taken out. Value: the largest mismatch in mm (the angle \
         between the hands' directions, mirrored, in detail).",
        &[
            ("cast", "cast member (its [[move.<cast>]] and rig)"),
        ],
    ),
    (
        "mic_palm",
        "A fist round a mic or a hammer (the moves library's aimed places) keeps its palm toward the body, never \
         twisted out: the palm's direction (from the fingers and the index to little knuckles) in the frame of the \
         upper body the hand rides, its share toward the middle, while the move holds it. Value: the smallest share \
         (the library keeps it over 0.3).",
        &[
            ("cast", "cast member (its [[move.<cast>]] and rig)"),
            ("sides", "L R (default both)"),
        ],
    ),
    (
        "hand_room",
        "A hand at a place that does not touch the body stays out of it: the smallest distance (mm) from the wrist \
         and the finger knuckles and tips to the character's collision bodies (rig.json: the torso, hips, legs, neck \
         and head, not the arms), while a move holds it at its place; places that touch the body are left out. The \
         bodies are a little fatter than the skin, so a hand a few mm off them rests near it. Value: the smallest.",
        &[
            ("cast", "cast member (its [[move.<cast>]] and rig)"),
            ("sides", "L R (default both)"),
        ],
    ),
    (
        "flicker",
        "Temporal noise between consecutive rendered frames (shadow / sampling / texture flicker): per 8x8 block, \
         |L(t) - (L(t-1) + L(t+1)) / 2| of luma; motion makes this large too, so compare shots with themselves. \
         Value: the worst frame's 99th percentile (0..1).",
        &[
            ("images", "glob of consecutive frames (relative to the project)"),
            ("width", "analysis width (default 320)"),
        ],
    ),
    (
        "palette",
        "Colour discipline of rendered frames: the share of near-black pixels (luma below `black`), and the median \
         CIE76 distance of pixels to the nearest palette colour. Value: near-black share (or the distance with \
         measure = \"distance\"), worst image.",
        &[
            ("images", "glob of frames"),
            ("palette", "name (rose-pine-moon, rose-pine, rose-pine-dawn) or list of hex colours"),
            ("black", "luma threshold for near-black (default 0.035)"),
            ("measure", "black | distance"),
            ("width", "analysis width (default 240)"),
        ],
    ),
    (
        "jitter",
        "Shake of secondary motion: bone points (heads; tails of chain ends) in the frame of a reference bone, \
         median frame-to-frame change of velocity ('jerk') over median speed (mm per frame). Calm hair that follows \
         the body: < 0.5; Bullet hair on a seated character: ~1.4. Use consecutive frames.",
        &[
            (
                "family",
                "chain family or list (hair families: back_hair, bangs, braid, hair, side_hair, twintail, ears, \
                 tail, skirt, ...)",
            ),
            ("bones", "explicit bone names instead of / besides families"),
            ("ref", "reference bone (default head)"),
            ("cast", "cast member (or armature)"),
        ],
    ),
    (
        "contact",
        "Distance between two tracked points per frame: a nib and its ink path, a hand and a wheel rim, feet and \
         pedals. Value: the largest |distance| (or |difference| along one axis) over the frames where `when` holds.",
        &[
            ("a", "expression for point A (`mk q` syntax) or track:NAME.channel"),
            ("b", "expression or track:NAME.channel for point B"),
            ("when", "optional mask: track:NAME.channel or expression (truthy frames count)"),
            ("component", "x | y | z: signed difference along one world axis instead of the distance"),
            ("unit", "m | cm | mm (default mm)"),
        ],
    ),
    (
        "penetration",
        "How deep chain bones (hair, ears, tails, skirts) sink into the model's own collision bodies and the scene's \
         colliders, measured like the mk secondary-motion solver: points along each segment with the chain's radius; \
         rest-pose overlaps and the region near each root are exempt. Value: deepest mm.",
        &[
            ("cast", "cast member (needs its rig.json)"),
            ("families", "chain families (default: hair + ears)"),
            (
                "radius",
                "{family: {scale, max}}: point radius = body radius x scale, at most max (m); or one {scale, max} \
                 for all",
            ),
            ("colliders", "scene collider specs or the name of a [colliders] set"),
            ("model_bodies", "collide with the model's own bodies (default true)"),
            ("use_masks", "honour PMX collision masks everywhere, not only near the root (default false)"),
            ("anchor_free", "metres near each root free of root/mask collisions (default 0.25)"),
        ],
    ),
    (
        "clearance",
        "How close things that fly past a character come to it: the world bounds of each object named (names or \
         fnmatch patterns, e.g. a lyric entry's words `words_l*`), on the frames it has geometry, against the \
         character's own collision bodies (rig.json). Value: the least gap over frames and objects, metres \
         (negative: into a body); detail: which object, on which frame, nearest which body.",
        &[
            ("cast", "cast member (needs its rig.json)"),
            ("objects", "object names or fnmatch patterns (required)"),
        ],
    ),
    (
        "foot_slide",
        "Feet sliding while planted: horizontal speed of ankles/toes on frames where they rest near the floor and \
         barely move vertically. An ankle is judged by what of its foot is down: the point of the sole under the \
         ankle, or the ball of the foot (the toes' joint, where the model has that bone), so a heel lifting about \
         planted toes (a soft free leg, a spin on the toes) is not a slide. Value: the 95th percentile speed in mm \
         per frame over planted frames. Speeds are taken between consecutive frames only, so `frames` may have gaps \
         (the stops of a dance, say).",
        &[
            ("cast", "cast member (or armature)"),
            ("points", "bones (default ankle.L ankle.R toe.L toe.R)"),
            ("floor", "floor height (m, default 0)"),
            ("tolerance", "how far above its rest height a point still counts as planted (m, default 0.015)"),
        ],
    ),
    (
        "ground",
        "Feet under the ground: how deep the skin of a character's feet (what its ankle and toe bones carry) goes \
         under the surface of what it stands on, read straight down at every vertex on every frame: the deepest \
         (mm). The ground is a set's or a prop's geometry as a render shows it (a studio sweep's floor and the cove \
         it curves up into, a stage, a slope), so a step back into a cove counts as what it is. A few millimetres is \
         a sole pressed on the floor.",
        &[
            ("cast", "cast member (or armature)"),
            ("ground", "the set or prop stood on: its root's name, or a list"),
            ("reach", "m: a surface more than this above a foot's vertex is not its ground (default 0.25)"),
        ],
    ),
    (
        "joint_limits",
        "Anatomy: elbows do not fold through themselves or bend backward, knees bend one way and not sideways, \
         wrists, neck and spine stay in ranges professional MMD motions keep to, and the arms turn about themselves \
         no further than a human arm does (the hand about the forearm against the elbow, pronation and supination \
         from the rest's mid-prone roll; the upper arm about itself against the chest, its external bound widening \
         as the arm rises above level). Angles come from the pose (bones rotated relative to their rest pose; MMD \
         models face -Y at rest). Value: the worst excess over a limit in degrees (0 = all inside).",
        &[
            ("cast", "cast member (or armature)"),
            (
                "limits",
                "override {name: [lo, hi]}: elbow_fold, elbow_back, knee_bend, knee_side, wrist, neck_swing, \
                 neck_twist, spine_swing, spine_twist, forearm_twist, arm_twist",
            ),
            ("sides", "L R (default both)"),
        ],
    ),
    (
        "stillness",
        "A body that stands like a statue: the share of frames on which a part turns less than a breath from the \
         frame before, in the world (percent). Hands and a face that move over a chest that does not read as stiff, \
         however good the hands are: a held pose should drift, a standing body shift its weight (perform's \
         `groove`), a lean run past its end and settle. Turning is taken between consecutive frames only, and a walk \
         or a turn of the whole body counts as moving. Value: the percent of frames `bone` is still; detail: the \
         longest still run in frames and where it starts.",
        &[
            ("cast", "cast member (or armature)"),
            ("bone", "the part watched (default upper_body2, else upper_body)"),
            ("under", "degrees a frame under which it counts as still (default 0.05)"),
        ],
    ),
    (
        "arm_sweep",
        "Arms that flap across the body: how far a forearm sweeps from side to side, the angle it points out of the \
         plane that cuts the chest in two halves (out to its own side +, in across the body -), the range over the \
         frames (degrees, the larger arm's). An arm that hangs and swings with a walk goes forward and back with its \
         elbow behind it and hardly sweeps (10 to 15); one whose elbow is held out to the side folds its forearm in \
         across the body and out again with every step (30 and more), which from the front is a stiff sideways sway \
         however right its timing is. For a walk or a stand: a dance's arms sweep on purpose. Value: the larger \
         range; detail: each forearm's least and greatest angle and the frames they are at.",
        &[
            ("cast", "cast member (or armature)"),
        ],
    ),
    (
        "order_flips",
        "How a cut-out look lays its pieces, as mkr laid them in the frames on disk (its order file beside them): \
         per shot and layer, every pair of pieces one of which lies on the other on the screen (their boxes' \
         intersection `cover` of the smaller box) and whose order changes between two frames of the shot while on \
         one side of the change their keys never lie more than `toss_mm` apart (a flip: a coin toss, or a median \
         that walks past another's as the view turns; a piece laid after another grows over it, so a flip shows as \
         parts that come and go; pieces that pass each other by more both ways, a hand before the body, are \
         `crossings`), and every pair that keeps its order with less than `margin_mm` between their keys on some \
         frame (at risk). Value: the pairs that flip.",
        &[
            ("shots", "shot names (default: every shot the frames are in)"),
            (
                "toss_mm",
                "a pair whose order changes is a flip when on one side of the change its keys stay this close \
                 (default 5 mm)",
            ),
            ("margin_mm", "a pair that never flips is at risk on frames its keys are closer than this (default 2 mm)"),
            (
                "cover",
                "a pair is judged on frames its boxes' intersection covers this share of the smaller box (default \
                 0.5)",
            ),
            ("min_px", "leave out pieces smaller than this on a frame (frame pixels, default 40)"),
            (
                "ignore",
                "pairs of pieces whose order changes by design: [[pattern, pattern], ...] (fnmatch on their \
                 materials' names, either way round)",
            ),
            ("pairs", "judge only these pairs of pieces (as `ignore`; default every pair)"),
            ("output", "the output whose frames are read (default the project's first)"),
            ("preset", "the render preset whose frames are read (default final)"),
            ("worst", "how many flips and pairs at risk the detail lists (default 20)"),
        ],
    ),
    (
        "string_play",
        "Every note of a worn guitar-like prop played as planned: the note's string rings from the note's fret (and \
         no other string starts with a note of a line), a fretted note's finger lies on that string just behind its \
         fret, and the pick tip or the plucking fingertip crosses that string on time; a slurred note (a pull-off, a \
         hammer-on) is sounded on time by its fretting finger leaving the string sideways or falling onto it \
         instead. The notes are the project's strum spec and fretting hand replayed. Value: the notes that miss any \
         of it.",
        &[
            ("cast", "cast member who plays (default: the only one)"),
            ("hand", "R (default) | L: the pick hand"),
            ("pick", "the pick object (default <prop>_pick)"),
            ("finger_mm", "across / along slack of a fretting finger (default 3)"),
            ("touch_mm", "the fretting finger's skin from the string's surface (default 2.5)"),
            ("time_ms", "the strike's timing (default 8)"),
            ("pick_mm", "the strike's distance from the string's axis (default 5)"),
        ],
    ),
    (
        "ribbon_clear",
        "How close the scene's [[ribbon]]s come to the characters: on every frame the part of each ribbon that shows \
         (its centre line and the radius round it that holds its surface, pulses included) against the collision \
         bodies of rig.json as the scene poses them. Value: the least gap (m) over frames, ribbons and bodies \
         (negative: into a body); detail: which ribbon, on which frame, nearest which body.",
        &[
            ("ribbons", "ribbon names or fnmatch patterns (default every [[ribbon]] of the project)"),
            ("cast", "cast member or list of them (default every member with a rig.json)"),
        ],
    ),
    (
        "skin_collapse",
        "The skin of the arms and legs against its rest shape: each limb segment (upper_arm, forearm, thigh, shin) \
         of the meshes the armature deforms is cut square to it at 11 places from 30% to 80% of its length, and each \
         cut's mean distance from the segment is compared with the same cut at rest; a twist the rig's weights \
         cannot follow pulls the sleeve in (a flat, jagged candy wrapper). The chains a sim moves (hair, a skirt, a \
         sleeve's chain) and meshes a cloth modifier moves are left out; the joints' own pinch at a deep bend is \
         outside the cuts. Value: the largest change of a cross-section, as a share of its rest size (a loss when it \
         collapses, a gain when it swells; `kind` in detail).",
        &[
            ("cast", "cast member (or armature)"),
            ("sides", "L R (default both)"),
            ("limbs", "segments to measure (default upper_arm forearm thigh shin)"),
            ("span", "[from, to]: the cuts' place as fractions of a segment from its joint (default [0.3, 0.8])"),
        ],
    ),
    (
        "strands_over",
        "Hair over what it must not cover: chain points of a cast member's families in front of a target as the \
         shot's camera sees it, on the frames the member shows, measured on the baked bones (what renders). The \
         target is her face (`over = \"face\"`: the region between her cheeks, brow and chin, found from her eye and \
         head bones) or a worn prop (`over = {prop = NAME}`: the prop card's collision boxes). Value: the frames \
         with a point in front by more than `margin_mm`.",
        &[
            ("cast", "cast member (needs its rig.json)"),
            ("families", "chain families (required)"),
            ("over", "\"face\" or {prop = NAME}"),
            ("shots", "shot names (default: every shot of the frames)"),
            ("margin_mm", "how far in front a point must be to count (default 5 mm)"),
            (
                "region",
                "the face's region in eye distances from between the eyes: {across, up, down} (default 0.75, 0.45, \
                 1.5)",
            ),
            ("output", "whose camera (default the project's first output)"),
        ],
    ),
];

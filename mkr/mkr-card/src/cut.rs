//! A kernel's text made so that its workgroups can be run a part at a time, and the parts they are run in.

/// The name of a part's place in a kernel's text: its first workgroup and how many rows its rows are apart, less one.
const PART: &str = "mk_part";

/// The source of compute kernels with every `global_invocation_id` and `workgroup_id` they take counted as in the whole
/// dispatch when only a `Part` of it is run (an immediate, `Part::place`).
pub fn banded(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 256);
    out.push_str("var<immediate> ");
    out.push_str(PART);
    out.push_str(": vec3<u32>;\n");
    let mut rest = src;
    while let Some(at) = rest.find("@compute") {
        let Some(open) = rest[at..].find('{').map(|i| at + i) else { break };
        let head = &rest[at..open];
        let size = head.split_once("@workgroup_size(").and_then(|(_, s)| s.split_once(')')).map_or("1", |(s, _)| s);
        let mut size = size.split(',').map(str::trim).filter(|s| !s.is_empty());
        let (x, y) = (size.next().unwrap_or("1"), size.next().unwrap_or("1"));
        out.push_str(&rest[..at]);
        let mut head = head.to_owned();
        let mut body = String::new();
        for (builtin, x, y) in [("global_invocation_id", x, y), ("workgroup_id", "1", "1")] {
            let mark = format!("@builtin({builtin})");
            let Some(i) = head.find(&mark).map(|i| i + mark.len()) else { continue };
            let Some(end) = head[i..].find(':').map(|e| i + e) else { continue };
            let name = head[i..end].trim().to_owned();
            head.replace_range(i..end, &format!(" {name}_in_part"));
            body.push_str(&format!(" let {name} = {name}_in_part + vec3<u32>({PART}.x * {x}, ({PART}.y + {name}_in_part.y / {y} * {PART}.z) * {y}, 0u);"));
        }
        out.push_str(&head);
        out.push('{');
        out.push_str(&body);
        rest = &rest[open + 1..];
    }
    out.push_str(rest);
    out
}

/// Some of a dispatch's workgroups: every `apart`th row from `row` on, `cols` of each from `col` on.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    col: u32,
    cols: u32,
    row: u32,
    rows: u32,
    apart: u32,
}

impl Part {
    pub fn count(&self) -> u64 {
        self.cols as u64 * self.rows as u64
    }

    /// The workgroups to run.
    pub fn groups(&self) -> (u32, u32) {
        (self.cols, self.rows)
    }

    /// What the kernel is told (`banded`).
    pub fn place(&self) -> [u32; 3] {
        [self.col, self.row, self.apart - 1]
    }

    /// It in two: every other of its rows, or half of its only row.
    fn halves(self) -> [Part; 2] {
        if self.rows > 1 {
            let first = self.rows.div_ceil(2);
            let apart = 2 * self.apart;
            [Part { rows: first, apart, ..self }, Part { row: self.row + self.apart, rows: self.rows - first, apart, ..self }]
        } else {
            let first = self.cols.div_ceil(2);
            [Part { cols: first, ..self }, Part { col: self.col + first, cols: self.cols - first, ..self }]
        }
    }
}

/// The parts of a dispatch, rows from all over the picture in each rather than one after another: a part costs what the
/// picture costs on the average, and the next can be sized by it.
pub struct Cut {
    left: Vec<Part>,
}

impl Cut {
    pub fn new(x: u32, y: u32) -> Cut {
        Cut { left: vec![Part { col: 0, cols: x, row: 0, rows: y, apart: 1 }] }
    }

    /// The next part, of `most` workgroups or fewer (one at least).
    pub fn next(&mut self, most: u64) -> Option<Part> {
        let mut part = self.left.pop()?;
        while part.count() > most.max(1) {
            let [first, then] = part.halves();
            self.left.push(then);
            part = first;
        }
        Some(part)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_every_workgroup_once() {
        for (x, y) in [(1, 1), (60, 34), (7, 135), (200, 1), (3, 64)] {
            let mut seen = vec![0; (x * y) as usize];
            let mut cut = Cut::new(x, y);
            let mut most = 1;
            while let Some(part) = cut.next(most) {
                assert!(part.count() <= most);
                let ([col, row, apart], (cols, rows)) = (part.place(), part.groups());
                for (c, r) in (0..rows).flat_map(|r| (0..cols).map(move |c| (c, r))) {
                    seen[((r * apart + r + row) * x + col + c) as usize] += 1;
                }
                most = most * 3 + 1;
            }
            assert!(seen.iter().all(|v| *v == 1), "{x} x {y}");
        }
    }

    #[test]
    fn a_kernel_counts_from_its_part() {
        let s = banded("fn a() {}\n@compute @workgroup_size(16, 8)\nfn k(@builtin(global_invocation_id) id: vec3<u32>,\n @builtin(workgroup_id) wg: vec3<u32>) {\n x(id);\n}\n\
                        @compute @workgroup_size(64) fn l(@builtin(local_invocation_index) i: u32) { y(i); }");
        assert!(s.contains("id_in_part: vec3<u32>") && s.contains("let id = id_in_part + vec3<u32>(mk_part.x * 16, (mk_part.y + id_in_part.y / 8 * mk_part.z) * 8, 0u);"));
        assert!(s.contains("let wg = wg_in_part + vec3<u32>(mk_part.x * 1, (mk_part.y + wg_in_part.y / 1 * mk_part.z) * 1, 0u);\n x(id);"));
        assert!(s.ends_with("fn l(@builtin(local_invocation_index) i: u32) { y(i); }"));
    }
}

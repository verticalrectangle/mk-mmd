//! The matching of Python's `difflib.SequenceMatcher` (without its rule for popular items): the longest block two
//! sequences share, then the same to its left and right. Grade A: a match picks which heard word a sung one is.

use std::collections::HashMap;
use std::hash::Hash;

/// `size` equal items from `a` in the first sequence and from `b` in the second.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Block {
    pub a: usize,
    pub b: usize,
    pub size: usize,
}

/// The blocks two sequences share, in order.
pub fn matching_blocks<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<Block> {
    let mut places: HashMap<&T, Vec<usize>> = HashMap::new();
    for (j, x) in b.iter().enumerate() {
        places.entry(x).or_default().push(j);
    }
    // run[j + 1]: length of the match that ends at the current item of `a` and b[j].
    let mut run = vec![0usize; b.len() + 1];
    let mut touched: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    let mut todo = vec![(0, a.len(), 0, b.len())];
    while let Some((alo, ahi, blo, bhi)) = todo.pop() {
        let mut best = Block { a: alo, b: blo, size: 0 };
        for i in alo..ahi {
            let mut now: Vec<(usize, usize)> = Vec::new();
            for &j in places.get(&a[i]).into_iter().flatten().filter(|j| (blo..bhi).contains(*j)) {
                let k = run[j] + 1;
                now.push((j + 1, k));
                if k > best.size {
                    best = Block { a: i + 1 - k, b: j + 1 - k, size: k };
                }
            }
            touched.drain(..).for_each(|j| run[j] = 0);
            for (j, k) in now {
                run[j] = k;
                touched.push(j);
            }
        }
        touched.drain(..).for_each(|j| run[j] = 0);
        if best.size > 0 {
            out.push(best);
            todo.push((alo, best.a, blo, best.b));
            todo.push((best.a + best.size, ahi, best.b + best.size, bhi));
        }
    }
    out.sort_unstable();
    out
}

/// How alike two words are: 1 the same, 0 nothing shared.
pub fn ratio(a: &str, b: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let n = a.len() + b.len();
    if n == 0 {
        return 1.0;
    }
    2.0 * matching_blocks(&a, &b).iter().map(|m| m.size).sum::<usize>() as f64 / n as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_as_python_does() {
        // Python: SequenceMatcher(None, "private thread", "private volatile thread", autojunk=False)
        assert_eq!(ratio("tide", "diet"), 0.25);
        assert_eq!(ratio("diet", "tide"), 0.5);
        let (a, b): (Vec<char>, Vec<char>) = ("abxcd".chars().collect(), "abcd".chars().collect());
        assert_eq!(matching_blocks(&a, &b), [Block { a: 0, b: 0, size: 2 }, Block { a: 3, b: 2, size: 2 }]);
    }
}

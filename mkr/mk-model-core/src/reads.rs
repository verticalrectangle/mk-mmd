//! Which keys of a spec a part's builder read (`spec.Reads`): the part cache hangs on them, and the build names the keys
//! nobody read.

use crate::spec::Spec;
use std::collections::BTreeSet;

/// Key paths, as the tables nest.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    /// Keys whose values were read.
    pub seen: BTreeSet<Vec<String>>,
    /// Keys looked up that the spec does not set: a builder would read them once set.
    pub missed: BTreeSet<Vec<String>>,
    /// Tables that were gone through or copied whole.
    pub listed: BTreeSet<Vec<String>>,
}

impl Reads {
    /// Notes that a dotted key was looked up.
    pub fn look(&mut self, spec: &Spec, key: &str) {
        let of = if spec.get(key).is_some() { &mut self.seen } else { &mut self.missed };
        of.insert(key.split('.').map(str::to_owned).collect());
    }
}

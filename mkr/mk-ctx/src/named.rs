//! Things by name, in the order they were made (Python's dict of the members, the props, the sets).

/// A small ordered map from a name.
#[derive(Clone, Debug)]
pub struct Named<T>(Vec<(String, T)>);

impl<T> Default for Named<T> {
    fn default() -> Self {
        Named(Vec::new())
    }
}

impl<T> Named<T> {
    pub fn get(&self, name: &str) -> Option<&T> {
        self.0.iter().find(|e| e.0 == name).map(|e| &e.1)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut T> {
        self.0.iter_mut().find(|e| e.0 == name).map(|e| &mut e.1)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Put `value` under `name`: in the place of the one that had the name, else last.
    pub fn insert(&mut self, name: impl Into<String>, value: T) -> &mut T {
        let name = name.into();
        let i = match self.0.iter().position(|e| e.0 == name) {
            Some(i) => {
                self.0[i].1 = value;
                i
            }
            None => {
                self.0.push((name, value));
                self.0.len() - 1
            }
        };
        &mut self.0[i].1
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&str, &T)> + ExactSizeIterator {
        self.0.iter().map(|e| (e.0.as_str(), &e.1))
    }

    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (&str, &mut T)> + ExactSizeIterator {
        self.0.iter_mut().map(|e| (e.0.as_str(), &mut e.1))
    }

    pub fn names(&self) -> impl DoubleEndedIterator<Item = &str> + ExactSizeIterator {
        self.iter().map(|e| e.0)
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = &T> + ExactSizeIterator {
        self.iter().map(|e| e.1)
    }

    pub fn values_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut T> + ExactSizeIterator {
        self.0.iter_mut().map(|e| &mut e.1)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The names sorted, as an error lists them: `['a', 'b']`.
    pub fn sorted(&self) -> String {
        mk_base::pyjson::sorted(self.names())
    }
}

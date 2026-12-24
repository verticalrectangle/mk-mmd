//! A mesh that is being stored: its edges, triangles and normals are worked out beside the maker, which goes on to its
//! next object meanwhile.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock};

use mk_geo::finish::Stored;

type Make = Box<dyn FnOnce() -> Stored + Send>;

struct Work {
    made: OnceLock<Stored>,
    how: Mutex<Option<Make>>,
}

impl Work {
    fn get(&self) -> &Stored {
        self.made.get_or_init(|| {
            let how = self.how.lock().expect("no maker of a mesh panics while it holds this").take();
            how.expect("a mesh is made once")()
        })
    }
}

pub(crate) struct Later(Arc<Work>);

impl Later {
    /// Starts `how` on another core; whoever asks before one is free does the work itself. `how` must not wait for the
    /// thread pool: the one that asks holds a thread of it.
    pub fn start(how: impl FnOnce() -> Stored + Send + 'static) -> Later {
        let work = Arc::new(Work { made: OnceLock::new(), how: Mutex::new(Some(Box::new(how))) });
        let there = Arc::downgrade(&work);
        rayon::spawn(move || {
            // nobody wants the mesh of an object that was made again
            if let Some(work) = there.upgrade() {
                // a panic here is told by whoever asks for the mesh
                let _ = catch_unwind(AssertUnwindSafe(|| _ = work.get()));
            }
        });
        Later(work)
    }

    pub fn ready(mesh: Stored) -> Later {
        Later(Arc::new(Work { made: mesh.into(), how: Mutex::new(None) }))
    }

    pub fn get(&self) -> &Stored {
        self.0.get()
    }

    pub fn take(self) -> Stored {
        self.get();
        let mut work = self.0;
        loop {
            match Arc::try_unwrap(work) {
                Ok(work) => return work.made.into_inner().expect("just made"),
                // the other core is letting go of it
                Err(held) => work = held,
            }
            std::thread::yield_now();
        }
    }
}

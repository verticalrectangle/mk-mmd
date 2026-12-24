//! The build's stages after the pose, each `run(&mut Ctx) -> Result<Report>`: [`sim`] moves hair, skirts, cords and straps,
//! [`folds`] shows the folds a joint's angle drives, [`cloth`] simulates garments, [`stepped`] holds the cast on twos,
//! [`marionette`] draws the threads she hangs on, [`yarn`] hangs threads of yarn between the figures.

pub mod cloth;
pub mod folds;
pub mod marionette;
pub mod sim;
pub mod stepped;
pub mod yarn;

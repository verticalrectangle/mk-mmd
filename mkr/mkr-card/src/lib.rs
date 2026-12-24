//! The graphics card used so that nobody loses it. The driver takes the card back, the whole desktop with it, from a
//! submission that runs too long (a second or two), and the desktop draws nothing while one runs. So [`open`] asks for a
//! low place in the card's queue, [`Card`] cuts what takes long into short submissions, by what it measured, and a card lost
//! all the same ends the run in one sentence that says what was being drawn.

mod cut;
mod lost;
mod pace;

use anyhow::{Context, Result};

pub use cut::banded;
pub use lost::{drawing, sentence};
pub use pace::{Card, Frame, How};

/// A device of `adapter` as `desc` says and its queue, behind the desktop and players in the card's queue where the driver has
/// places in it. When the card is lost the process ends (exit code 3) with what it was drawing (`drawing`).
pub fn open(adapter: &wgpu::Adapter, desc: &wgpu::DeviceDescriptor) -> Result<(wgpu::Device, wgpu::Queue)> {
    let (device, queue) = match behind(adapter, desc) {
        Some(got) => got,
        None => wait_for(adapter.request_device(desc)).context("the graphics card cannot be opened")?,
    };
    device.set_device_lost_callback(|reason, why| {
        if reason != wgpu::DeviceLostReason::Destroyed {
            eprintln!("mk: {}", lost::sentence(&why));
            std::process::exit(3);
        }
    });
    Ok((device, queue))
}

/// The device opened with a queue of low priority (VK_KHR_global_priority, which asks for no rights to go lower); None where
/// the driver has none.
fn behind(adapter: &wgpu::Adapter, desc: &wgpu::DeviceDescriptor) -> Option<(wgpu::Device, wgpu::Queue)> {
    use wgpu::hal::api::Vulkan;
    /// VkDeviceQueueGlobalPriorityCreateInfo.
    #[repr(C)]
    struct Priority {
        s_type: i32,
        next: *const std::ffi::c_void,
        global_priority: i32,
    }
    const LOW: i32 = 128;
    const NAMES: [&std::ffi::CStr; 2] = [c"VK_KHR_global_priority", c"VK_EXT_global_priority"];
    // SAFETY: the adapter is only read
    let hal = unsafe { adapter.as_hal::<Vulkan>() }?;
    let name = NAMES.into_iter().find(|n| hal.physical_device_capabilities().supports_extension(n))?;
    let mut priority = Priority { s_type: 1_000_174_000, next: std::ptr::null(), global_priority: LOW };
    let at = &raw mut priority;
    // SAFETY: an extension the driver has, and one link more to each queue's request; `priority` outlives the call
    let opened = unsafe {
        hal.open_with_callback(desc.required_features, &desc.required_limits, &desc.memory_hints, Some(Box::new(move |args| {
            args.extensions.push(name);
            for q in args.queue_create_infos.iter_mut() {
                (*at).next = q.p_next;
                q.p_next = at.cast();
            }
        })))
    }.ok()?;
    drop(hal);
    // SAFETY: opened just above, on this adapter, with the features and limits of `desc`
    unsafe { adapter.create_device_from_hal::<Vulkan>(opened, desc) }.ok()
}

/// A future of wgpu's own, which is ready at once off the web.
fn wait_for<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_driver_with_places_in_its_queue_gives_the_low_one() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = wait_for(instance.request_adapter(&Default::default())) else { return };
        // SAFETY: the adapter is only read
        let places = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }
            .is_some_and(|a| a.physical_device_capabilities().supports_extension(c"VK_KHR_global_priority"));
        let got = behind(&adapter, &Default::default());
        eprintln!("places in the queue: {places}");
        assert_eq!(got.is_some(), places);
        if let Some((device, queue)) = got {
            queue.submit([]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
    }
}

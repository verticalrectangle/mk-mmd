//! The device, its compute kernels and the buffers they work on.

use anyhow::{Context, Result};
use wgpu::util::DeviceExt;

/// The shared prelude of every kernel (shaders/common.wgsl).
const COMMON: &str = include_str!("shaders/common.wgsl");

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
    /// Whether GPU timestamps can be written between passes (MKR_POST_PROFILE).
    pub timestamps: bool,
    /// Whether kernels may use 64-bit floats (a film's grain spread is worked out in them on the GPU).
    pub f64: bool,
    /// The passes' parameters made uniform buffers (`uniform`), by their bytes.
    uniforms: std::sync::Mutex<Uniforms>,
}

/// Uniform buffers by their bytes, each with when it was last asked (the clock): a pass's parameters never change once
/// written (UNIFORM alone, no copy into it), so the same parameters again, frame after frame, take the same buffer
/// instead of a new one made and filled.
#[derive(Default)]
struct Uniforms {
    clock: u64,
    by_bytes: std::collections::HashMap<Vec<u8>, (wgpu::Buffer, u64)>,
}

/// Uniform buffers kept (some bytes each); past it those not asked for the last half as many asks are let go of.
const UNIFORMS: usize = 16384;

impl Gpu {
    /// The most capable adapter (a discrete GPU first), with its own limits for buffer sizes (a 4K picture of vec4
    /// floats is past WebGPU's defaults), once this process holds the GPU lock (one job at a time: mkr_gpulock).
    pub fn new() -> Result<Gpu> {
        mkr_gpulock::hold().context("taking the GPU lock")?;
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        // the indirect dispatches are written by mkr-post's own kernels (a pass gated on what the GPU found), always
        // within the limits: no validating pass before each (unless the environment asks for it)
        if std::env::var_os("WGPU_VALIDATION_INDIRECT_CALL").is_none() {
            desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        }
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no GPU adapter")?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mkr-post"),
            required_features: Gpu::features(&adapter),
            required_limits: Gpu::limits(&adapter),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .context("no GPU device")?;
        Ok(Gpu::from_device(device, queue, adapter.get_info()))
    }

    /// What mkr-post's kernels need of a device on `adapter` past WebGPU's defaults: the adapter's own buffer sizes,
    /// 16 storage buffers a kernel, a whole line of a frame in a workgroup's memory (a pixel sort, fx/pixelsort.rs).
    /// A caller that makes the device itself (Gpu::from_device) asks for these.
    pub fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        let have = adapter.limits();
        wgpu::Limits {
            max_storage_buffer_binding_size: have.max_storage_buffer_binding_size,
            max_buffer_size: have.max_buffer_size,
            max_storage_buffers_per_shader_stage: have.max_storage_buffers_per_shader_stage.min(16),
            max_compute_workgroup_storage_size: have.max_compute_workgroup_storage_size,
            ..wgpu::Limits::default()
        }
    }

    /// The features mkr-post uses where `adapter` has them: GPU timestamps between passes (MKR_POST_PROFILE) and
    /// 64-bit floats in kernels (a film's grain spread).
    pub fn features(adapter: &wgpu::Adapter) -> wgpu::Features {
        let stamps = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let mut features = wgpu::Features::empty();
        if adapter.features().contains(stamps) {
            features |= stamps;
        }
        features | (adapter.features() & wgpu::Features::SHADER_F64)
    }

    /// mkr-post on a device and queue its caller made (with Gpu::limits and Gpu::features) and keeps: a renderer that
    /// hands its frames over on the device it drew them with. The caller holds the GPU lock; what the kernels may use
    /// is read from the device's features.
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue, adapter: wgpu::AdapterInfo) -> Gpu {
        crate::fx::forget_staged();
        let f = device.features();
        let stamps = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        Gpu {
            device, queue, adapter, timestamps: f.contains(stamps), f64: f.contains(wgpu::Features::SHADER_F64),
            uniforms: Default::default(),
        }
    }

    /// A compute pipeline for entry point `entry` of the kernel source `src` (the prelude prepended), its bind group
    /// layout the one the shader declares.
    pub fn kernel(&self, name: &str, src: &str, entry: &str) -> wgpu::ComputePipeline {
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(format!("{COMMON}\n{src}").into()),
        });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    /// A storage buffer of `bytes`, written by the queue and copied from.
    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer holding `data` (a copy's source too: an entry's `rect` keeps the picture it was given).
    pub fn storage_init(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        })
    }

    /// A uniform buffer holding `data` (one pass's parameters): the one made for the same bytes before, while it is
    /// kept (Uniforms).
    pub fn uniform(&self, data: &[u8]) -> wgpu::Buffer {
        let mut u = self.uniforms.lock().unwrap();
        u.clock += 1;
        let clock = u.clock;
        if let Some((b, used)) = u.by_bytes.get_mut(data) {
            *used = clock;
            return b.clone();
        }
        let b = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: data,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        if u.by_bytes.len() >= UNIFORMS {
            let recent = clock.saturating_sub(UNIFORMS as u64 / 2);
            u.by_bytes.retain(|_, (_, used)| *used > recent);
        }
        u.by_bytes.insert(data.to_vec(), (b.clone(), clock));
        b
    }

    /// A buffer of `n` indirect dispatches (three u32 each: x, y, z workgroups) a kernel writes for passes after it.
    pub fn dispatches(&self, label: &str, n: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (12 * n).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// One dispatch of `pipeline` over `groups` with the buffers `bind` (binding number, buffer) in its group 0.
    pub fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind: &[(u32, &wgpu::Buffer)],
        groups: (u32, u32),
    ) {
        self.dispatch(encoder, pipeline, bind, Dispatch::Groups(groups.0, groups.1));
    }

    /// One dispatch of `pipeline` as `how` says with the buffers `bind` (binding number, buffer) in its group 0.
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind: &[(u32, &wgpu::Buffer)],
        how: Dispatch,
    ) {
        let entries: Vec<wgpu::BindGroupEntry> = bind
            .iter()
            .map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, &group, &[]);
        match how {
            Dispatch::Groups(x, y) => cpass.dispatch_workgroups(x, y, 1),
            Dispatch::Indirect(args, at) => cpass.dispatch_workgroups_indirect(args, 12 * at),
        }
    }
}

/// How many workgroups a pass runs: so many, or the `at`th dispatch (three u32: x, y, z) of a buffer a kernel before it
/// wrote (a pass that runs only when the GPU found it needed, its own count or none: Gpu::dispatches).
#[derive(Clone, Copy)]
pub enum Dispatch<'a> {
    Groups(u32, u32),
    Indirect(&'a wgpu::Buffer, u64),
}

/// Workgroups of 16 x 16 covering a w x h picture.
pub fn tiles(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(16), h.div_ceil(16))
}

use super::{
    utils::{BufferBarrierScratch, BufferBarriers, UniqueIndexExt as _, UniqueIndexScratch},
    CreateIndirectValidationPipelineError,
};
use crate::{
    command::{get_src_stride_of_indirect_args, RenderPassErrorInner},
    device::{queue::TempResource, Device, DeviceError},
    hal_label,
    lock::{rank, Mutex},
    pipeline::{CreatePipelineError, CreateShaderModuleError},
    resource::{RawResourceAccess as _, StagingBuffer, Trackable},
    snatch::SnatchGuard,
    track::TrackerIndex,
    FastHashMap,
};
use alloc::{boxed::Box, string::ToString, sync::Arc, vec, vec::Vec};
use core::{mem::size_of, num::NonZeroU64, ptr::NonNull};
use scopeguard::{guard, ScopeGuard};
use smallvec::SmallVec;
use wgt::Limits;

const STAGING_CHUNK_SIZE: u64 = 64 << 10;

const MAX_FREE_STAGING_ENTRIES: usize = 8;

/// Note: This needs to be under:
///
/// default max_compute_workgroups_per_dimension * size_of::<wgt::DrawIndirectArgs>() * `workgroup_size` used by the shader
///
/// = (2^16 - 1) * 2^4 * 2^6
///
/// It is currently set to:
///
/// = (2^16 - 1) * 2^4
///
/// This is enough space for:
///
/// - 65535 [`wgt::DrawIndirectArgs`] / [`MetadataEntry`]
/// - 52428 [`wgt::DrawIndexedIndirectArgs`]
const BUFFER_SIZE: wgt::BufferSize = wgt::BufferSize::new(1_048_560).unwrap();

/// Holds all device-level resources that are needed to validate indirect draws.
///
/// This machinery requires the following limits:
///
/// - max_bind_groups: 3,
/// - max_dynamic_storage_buffers_per_pipeline_layout: 1,
/// - max_storage_buffers_per_shader_stage: 3,
/// - max_immediate_size: 8,
///
/// These are all indirectly satisfied by `DownlevelFlags::INDIRECT_EXECUTION`, which is also
/// required for this module's functionality to work.
#[derive(Debug)]
pub(crate) struct Draw {
    module: Box<dyn hal::DynShaderModule>,
    metadata_bind_group_layout: Box<dyn hal::DynBindGroupLayout>,
    src_bind_group_layout: Box<dyn hal::DynBindGroupLayout>,
    dst_bind_group_layout: Box<dyn hal::DynBindGroupLayout>,
    pipeline_layout: Box<dyn hal::DynPipelineLayout>,
    pipeline: Box<dyn hal::DynComputePipeline>,

    free_indirect_entries: Mutex<Vec<BufferPoolEntry>>,
    free_metadata_entries: Mutex<Vec<BufferPoolEntry>>,
    free_staging_entries: Mutex<Vec<StagingEntry>>,
}

impl Draw {
    pub(super) fn new(
        device: &dyn hal::DynDevice,
        required_features: &wgt::Features,
        instance_flags: wgt::InstanceFlags,
        backend: wgt::Backend,
        limits: &Limits,
    ) -> Result<Self, CreateIndirectValidationPipelineError> {
        // Indirect draw validation doesn't support buffer sizes higher than u32
        // since its offsets in the shader and dynamic offsets are u32.
        //
        // See also: `u64_offset_to_u32_offset`.
        assert!(limits.max_buffer_size <= u32::MAX as u64);

        let module = create_validation_module(device, instance_flags)?;
        let module = guard(module, |module| unsafe {
            device.destroy_shader_module(module)
        });

        let metadata_bind_group_layout = create_bind_group_layout(
            device,
            true,
            false,
            BUFFER_SIZE,
            hal_label(
                Some("(wgpu internal) Indirect draw validation metadata bind group layout"),
                instance_flags,
            ),
        )?;
        let metadata_bind_group_layout = guard(metadata_bind_group_layout, |bgl| unsafe {
            device.destroy_bind_group_layout(bgl)
        });

        let src_bind_group_layout = create_bind_group_layout(
            device,
            true,
            true,
            wgt::BufferSize::new(4 * 4).unwrap(),
            hal_label(
                Some("(wgpu internal) Indirect draw validation source bind group layout"),
                instance_flags,
            ),
        )?;
        let src_bind_group_layout = guard(src_bind_group_layout, |bgl| unsafe {
            device.destroy_bind_group_layout(bgl)
        });

        let dst_bind_group_layout = create_bind_group_layout(
            device,
            false,
            false,
            BUFFER_SIZE,
            hal_label(
                Some("(wgpu internal) Indirect draw validation destination bind group layout"),
                instance_flags,
            ),
        )?;
        let dst_bind_group_layout = guard(dst_bind_group_layout, |bgl| unsafe {
            device.destroy_bind_group_layout(bgl)
        });

        let pipeline_layout_desc = hal::PipelineLayoutDescriptor {
            label: hal_label(
                Some("(wgpu internal) Indirect draw validation pipeline layout"),
                instance_flags,
            ),
            flags: hal::PipelineLayoutFlags::empty(),
            bind_group_layouts: &[
                Some(metadata_bind_group_layout.as_ref()),
                Some(src_bind_group_layout.as_ref()),
                Some(dst_bind_group_layout.as_ref()),
            ],
            immediate_size: 8,
        };
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&pipeline_layout_desc)
                .map_err(DeviceError::from_hal)?
        };
        let pipeline_layout = guard(pipeline_layout, |pipeline_layout| unsafe {
            device.destroy_pipeline_layout(pipeline_layout)
        });

        let supports_indirect_first_instance =
            required_features.contains(wgt::Features::INDIRECT_FIRST_INSTANCE);
        let write_d3d12_special_constants = backend == wgt::Backend::Dx12;
        let pipeline = create_validation_pipeline(
            device,
            module.as_ref(),
            pipeline_layout.as_ref(),
            supports_indirect_first_instance,
            write_d3d12_special_constants,
            instance_flags,
        )?;
        let pipeline = guard(pipeline, |pipeline| unsafe {
            device.destroy_compute_pipeline(pipeline)
        });

        // Error returns after we start consuming guards could bypass resource cleanup.
        #[deny(clippy::question_mark_used)]
        Ok(Self {
            module: ScopeGuard::into_inner(module),
            metadata_bind_group_layout: ScopeGuard::into_inner(metadata_bind_group_layout),
            src_bind_group_layout: ScopeGuard::into_inner(src_bind_group_layout),
            dst_bind_group_layout: ScopeGuard::into_inner(dst_bind_group_layout),
            pipeline_layout: ScopeGuard::into_inner(pipeline_layout),
            pipeline: ScopeGuard::into_inner(pipeline),

            free_indirect_entries: Mutex::new(rank::BUFFER_POOL, Vec::new()),
            free_metadata_entries: Mutex::new(rank::BUFFER_POOL, Vec::new()),
            free_staging_entries: Mutex::new(rank::BUFFER_POOL, Vec::new()),
        })
    }

    /// `Ok(None)` will only be returned if `buffer_size` is `0`.
    pub(super) fn create_src_bind_group(
        &self,
        device: &dyn hal::DynDevice,
        limits: &Limits,
        buffer_size: u64,
        buffer: &dyn hal::DynBuffer,
        instance_flags: wgt::InstanceFlags,
    ) -> Result<Option<Box<dyn hal::DynBindGroup>>, DeviceError> {
        let binding_size = calculate_src_buffer_binding_size(buffer_size, limits);
        let Some(binding_size) = NonZeroU64::new(binding_size) else {
            return Ok(None);
        };
        let hal_desc = hal::BindGroupDescriptor {
            label: hal_label(
                Some("(wgpu internal) Indirect draw validation source bind group"),
                instance_flags,
            ),
            layout: self.src_bind_group_layout.as_ref(),
            entries: &[hal::BindGroupEntry {
                binding: 0,
                resource_index: 0,
                count: 1,
            }],
            // SAFETY: We calculated the binding size to fit within the buffer.
            buffers: &[hal::BufferBinding::new_unchecked(buffer, 0, binding_size)],
            samplers: &[],
            textures: &[],
            acceleration_structures: &[],
            external_textures: &[],
        };
        unsafe {
            device
                .create_bind_group(&hal_desc)
                .map(Some)
                .map_err(DeviceError::from_hal)
        }
    }

    fn acquire_dst_entry(
        &self,
        device: &dyn hal::DynDevice,
        instance_flags: wgt::InstanceFlags,
    ) -> Result<BufferPoolEntry, hal::DeviceError> {
        if let Some(buffer) = self.free_indirect_entries.lock().pop() {
            return Ok(buffer);
        }
        let usage = wgt::BufferUses::INDIRECT | wgt::BufferUses::STORAGE_READ_WRITE;
        create_buffer_and_bind_group(
            device,
            usage,
            self.dst_bind_group_layout.as_ref(),
            hal_label(
                Some("(wgpu internal) Indirect draw validation destination buffer"),
                instance_flags,
            ),
            hal_label(
                Some("(wgpu internal) Indirect draw validation destination bind group layout"),
                instance_flags,
            ),
        )
    }

    fn release_dst_entries(&self, entries: impl Iterator<Item = BufferPoolEntry>) {
        self.free_indirect_entries.lock().extend(entries);
    }

    fn acquire_metadata_entry(
        &self,
        device: &dyn hal::DynDevice,
        instance_flags: wgt::InstanceFlags,
    ) -> Result<BufferPoolEntry, hal::DeviceError> {
        if let Some(buffer) = self.free_metadata_entries.lock().pop() {
            return Ok(buffer);
        }
        let usage = wgt::BufferUses::COPY_DST | wgt::BufferUses::STORAGE_READ_ONLY;
        create_buffer_and_bind_group(
            device,
            usage,
            self.metadata_bind_group_layout.as_ref(),
            hal_label(
                Some("(wgpu internal) Indirect draw validation metadata buffer"),
                instance_flags,
            ),
            hal_label(
                Some("(wgpu internal) Indirect draw validation metadata bind group layout"),
                instance_flags,
            ),
        )
    }

    fn release_metadata_entries(&self, entries: impl Iterator<Item = BufferPoolEntry>) {
        self.free_metadata_entries.lock().extend(entries);
    }

    fn acquire_staging_entry(&self, device: &Device) -> Result<StagingEntry, DeviceError> {
        if let Some(entry) = self.free_staging_entries.lock().pop() {
            return Ok(entry);
        }
        let raw_device = device.raw();
        let desc = hal::BufferDescriptor {
            label: hal_label(
                Some("(wgpu internal) Indirect draw validation staging"),
                device.instance_flags,
            ),
            size: STAGING_CHUNK_SIZE,
            usage: wgt::BufferUses::MAP_WRITE | wgt::BufferUses::COPY_SRC,
            memory_flags: hal::MemoryFlags::empty(),
        };
        let (raw, _) =
            unsafe { raw_device.create_buffer(&desc) }.map_err(|e| device.handle_hal_error(e))?;
        let mapping = match unsafe { raw_device.map_buffer(raw.as_ref(), 0..STAGING_CHUNK_SIZE) } {
            Ok(mapping) => mapping,
            Err(e) => {
                unsafe { raw_device.destroy_buffer(raw) };
                return Err(device.handle_hal_error(e));
            }
        };
        Ok(StagingEntry {
            raw,
            ptr: mapping.ptr,
            is_coherent: mapping.is_coherent,
        })
    }

    fn release_staging_entries(
        &self,
        device: &dyn hal::DynDevice,
        entries: impl Iterator<Item = StagingEntry>,
    ) {
        let mut free = self.free_staging_entries.lock();
        let mut to_destroy = SmallVec::<[StagingEntry; 4]>::new();
        for entry in entries {
            if free.len() < MAX_FREE_STAGING_ENTRIES {
                free.push(entry);
            } else {
                to_destroy.push(entry);
            }
        }
        drop(free);
        for entry in to_destroy {
            entry.dispose(device);
        }
    }

    /// Injects a compute pass that will validate all indirect draws in the current render pass.
    pub(crate) fn inject_validation_pass(
        &self,
        device: &Arc<Device>,
        snatch_guard: &SnatchGuard,
        resources: &mut DrawResources,
        temp_resources: &mut Vec<TempResource>,
        encoder: &mut dyn hal::DynCommandEncoder,
        batcher: DrawBatcher,
    ) -> Result<(), RenderPassErrorInner> {
        let mut batches = batcher.batches;

        if batches.is_empty() {
            return Ok(());
        }

        // GL cannot use a buffer while it stays mapped, so fall back to one-off staging buffers
        // there and for oversized single batches that exceed one pooled chunk.
        let use_staging_pool = device.backend() != wgt::Backend::Gl;
        const MAX_ONE_OFF_STAGING_BUFFER_SIZE: usize = 1 << 26;

        let mut one_off_staging_buffers = Vec::new();
        let mut one_off_current_size = 0usize;
        let mut current_metadata_entry = None;

        for batch in batches.values_mut() {
            let (metadata_resource_index, metadata_buffer_offset, staging_location) = {
                let data = batch.metadata();
                let data_size = data.len() as u64;
                let (metadata_resource_index, metadata_buffer_offset) = resources
                    .get_metadata_subrange(self, data_size, &mut current_metadata_entry)?;

                let staging_location = if use_staging_pool && data_size <= STAGING_CHUNK_SIZE {
                    let (staging_index, staging_offset) =
                        resources.get_staging_subrange(self, data_size)?;
                    let used = &resources.staging_entries[staging_index];
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            used.entry.ptr.as_ptr().add(staging_offset as usize),
                            data.len(),
                        );
                    }
                    BatchStagingLocation::Pooled {
                        index: staging_index,
                        offset: staging_offset,
                    }
                } else {
                    let offset =
                        if one_off_current_size + data.len() > MAX_ONE_OFF_STAGING_BUFFER_SIZE {
                            let staging_buffer = StagingBuffer::new(
                                device,
                                NonZeroU64::new(one_off_current_size as u64).unwrap(),
                            )?;
                            one_off_staging_buffers.push(staging_buffer);
                            one_off_current_size = data.len();
                            0
                        } else {
                            let offset = one_off_current_size;
                            one_off_current_size += data.len();
                            offset as u64
                        };
                    BatchStagingLocation::OneOff {
                        index: one_off_staging_buffers.len(),
                        offset,
                    }
                };
                (
                    metadata_resource_index,
                    metadata_buffer_offset,
                    staging_location,
                )
            };

            batch.metadata_resource_index = metadata_resource_index;
            batch.metadata_buffer_offset = metadata_buffer_offset;
            batch.staging_location = staging_location;
        }
        if one_off_current_size != 0 {
            let staging_buffer = StagingBuffer::new(
                device,
                NonZeroU64::new(one_off_current_size as u64).unwrap(),
            )?;
            one_off_staging_buffers.push(staging_buffer);
        }

        let one_off_staging_buffers: Vec<_> = if one_off_staging_buffers.is_empty() {
            Vec::new()
        } else {
            for batch in batches.values() {
                if let BatchStagingLocation::OneOff { index, offset } = batch.staging_location {
                    let data = batch.metadata();
                    let staging_buffer = &mut one_off_staging_buffers[index];
                    unsafe {
                        staging_buffer.write_with_offset(data, 0, offset as isize, data.len())
                    };
                }
            }
            one_off_staging_buffers
                .into_iter()
                .map(|buffer| buffer.flush())
                .collect()
        };

        for used in resources.staging_entries.iter() {
            if used.dirty && !used.entry.is_coherent {
                let range = 0..used.cursor;
                unsafe {
                    device.raw().flush_mapped_ranges(
                        used.entry.raw.as_ref(),
                        core::slice::from_ref(&range),
                    );
                }
            }
        }

        let buffer_barrier_scratch = &mut BufferBarrierScratch::new();
        let unique_index_scratch = &mut UniqueIndexScratch::new();

        BufferBarriers::new(buffer_barrier_scratch)
            .extend(
                resources
                    .staging_entries
                    .iter()
                    .filter(|used| used.dirty && !used.barrier_recorded)
                    .map(|used| hal::BufferBarrier {
                        buffer: used.entry.raw.as_ref(),
                        usage: hal::StateTransition {
                            from: wgt::BufferUses::MAP_WRITE,
                            to: wgt::BufferUses::COPY_SRC,
                        },
                    }),
            )
            .extend(
                batches
                    .values()
                    .filter_map(|batch| match batch.staging_location {
                        BatchStagingLocation::OneOff { index, .. } => Some(index),
                        BatchStagingLocation::Pooled { .. } => None,
                    })
                    .unique(unique_index_scratch)
                    .map(|index| hal::BufferBarrier {
                        buffer: one_off_staging_buffers[index].raw(),
                        usage: hal::StateTransition {
                            from: wgt::BufferUses::MAP_WRITE,
                            to: wgt::BufferUses::COPY_SRC,
                        },
                    }),
            )
            .extend(
                batches
                    .values()
                    .map(|batch| batch.metadata_resource_index)
                    .unique(unique_index_scratch)
                    .map(|index| hal::BufferBarrier {
                        buffer: resources.get_metadata_buffer(index),
                        usage: hal::StateTransition {
                            from: wgt::BufferUses::STORAGE_READ_ONLY,
                            to: wgt::BufferUses::COPY_DST,
                        },
                    }),
            )
            .encode(encoder);

        for used in resources.staging_entries.iter_mut() {
            if core::mem::take(&mut used.dirty) {
                used.barrier_recorded = true;
            }
        }

        for batch in batches.values() {
            let data = batch.metadata();
            let data_size = NonZeroU64::new(data.len() as u64).unwrap();

            let (staging_raw, src_offset) = match batch.staging_location {
                BatchStagingLocation::Pooled { index, offset } => {
                    (resources.staging_entries[index].entry.raw.as_ref(), offset)
                }
                BatchStagingLocation::OneOff { index, offset } => {
                    (one_off_staging_buffers[index].raw(), offset)
                }
            };

            let metadata_buffer = resources.get_metadata_buffer(batch.metadata_resource_index);

            unsafe {
                encoder.copy_buffer_to_buffer(
                    staging_raw,
                    metadata_buffer,
                    &[hal::BufferCopy {
                        src_offset,
                        dst_offset: batch.metadata_buffer_offset,
                        size: data_size,
                    }],
                );
            }
        }

        for staging_buffer in one_off_staging_buffers {
            temp_resources.push(TempResource::StagingBuffer(staging_buffer));
        }

        BufferBarriers::new(buffer_barrier_scratch)
            .extend(
                batches
                    .values()
                    .map(|batch| batch.metadata_resource_index)
                    .unique(unique_index_scratch)
                    .map(|index| hal::BufferBarrier {
                        buffer: resources.get_metadata_buffer(index),
                        usage: hal::StateTransition {
                            from: wgt::BufferUses::COPY_DST,
                            to: wgt::BufferUses::STORAGE_READ_ONLY,
                        },
                    }),
            )
            .extend(
                batches
                    .values()
                    .map(|batch| batch.dst_resource_index)
                    .unique(unique_index_scratch)
                    .map(|index| hal::BufferBarrier {
                        buffer: resources.get_dst_buffer(index),
                        usage: hal::StateTransition {
                            from: wgt::BufferUses::INDIRECT,
                            to: wgt::BufferUses::STORAGE_READ_WRITE,
                        },
                    }),
            )
            .encode(encoder);

        let desc = hal::ComputePassDescriptor {
            label: hal_label(
                Some("(wgpu internal) Indirect draw validation pass"),
                device.instance_flags,
            ),
            timestamp_writes: None,
        };
        unsafe {
            encoder.begin_compute_pass(&desc);
        }
        unsafe {
            encoder.set_compute_pipeline(self.pipeline.as_ref());
        }

        let pipeline_layout = self.pipeline_layout.as_ref();
        let mut bound_metadata_index = None;
        let mut bound_dst_index = None;
        for batch in batches.values() {
            let metadata_start =
                (batch.metadata_buffer_offset / size_of::<MetadataEntry>() as u64) as u32;
            let metadata_count = batch.entries.len() as u32;
            unsafe {
                encoder.set_immediates(pipeline_layout, 0, &[metadata_start, metadata_count]);
            }

            if bound_metadata_index != Some(batch.metadata_resource_index) {
                bound_metadata_index = Some(batch.metadata_resource_index);
                let metadata_bind_group =
                    resources.get_metadata_bind_group(batch.metadata_resource_index);
                unsafe {
                    encoder.set_bind_group(pipeline_layout, 0, metadata_bind_group, &[]);
                }
            }

            // Make sure the indirect buffer is still valid.
            batch.src_buffer.try_raw(snatch_guard)?;

            let src_bind_group = batch
                .src_buffer
                .indirect_validation_bind_groups
                .get(snatch_guard)
                .unwrap()
                .draw
                .as_ref();
            unsafe {
                encoder.set_bind_group(
                    pipeline_layout,
                    1,
                    src_bind_group,
                    &[u64_offset_to_u32_offset(batch.src_dynamic_offset)],
                );
            }

            if bound_dst_index != Some(batch.dst_resource_index) {
                bound_dst_index = Some(batch.dst_resource_index);
                let dst_bind_group = resources.get_dst_bind_group(batch.dst_resource_index);
                unsafe {
                    encoder.set_bind_group(pipeline_layout, 2, dst_bind_group, &[]);
                }
            }

            unsafe {
                encoder.dispatch_workgroups([(batch.entries.len() as u32).div_ceil(64), 1, 1]);
            }
        }

        unsafe {
            encoder.end_compute_pass();
        }

        BufferBarriers::new(buffer_barrier_scratch)
            .extend(
                batches
                    .values()
                    .map(|batch| batch.dst_resource_index)
                    .unique(unique_index_scratch)
                    .map(|index| hal::BufferBarrier {
                        buffer: resources.get_dst_buffer(index),
                        usage: hal::StateTransition {
                            from: wgt::BufferUses::STORAGE_READ_WRITE,
                            to: wgt::BufferUses::INDIRECT,
                        },
                    }),
            )
            .encode(encoder);

        Ok(())
    }

    pub(super) fn dispose(self, device: &dyn hal::DynDevice) {
        let Draw {
            module,
            metadata_bind_group_layout,
            src_bind_group_layout,
            dst_bind_group_layout,
            pipeline_layout,
            pipeline,

            free_indirect_entries,
            free_metadata_entries,
            free_staging_entries,
        } = self;

        for entry in free_indirect_entries.into_inner().drain(..) {
            unsafe {
                device.destroy_bind_group(entry.bind_group);
                device.destroy_buffer(entry.buffer);
            }
        }

        for entry in free_metadata_entries.into_inner().drain(..) {
            unsafe {
                device.destroy_bind_group(entry.bind_group);
                device.destroy_buffer(entry.buffer);
            }
        }

        for entry in free_staging_entries.into_inner().drain(..) {
            entry.dispose(device);
        }

        unsafe {
            device.destroy_compute_pipeline(pipeline);
            device.destroy_pipeline_layout(pipeline_layout);
            device.destroy_bind_group_layout(metadata_bind_group_layout);
            device.destroy_bind_group_layout(src_bind_group_layout);
            device.destroy_bind_group_layout(dst_bind_group_layout);
            device.destroy_shader_module(module);
        }
    }
}

fn create_validation_module(
    device: &dyn hal::DynDevice,
    instance_flags: wgt::InstanceFlags,
) -> Result<Box<dyn hal::DynShaderModule>, CreateIndirectValidationPipelineError> {
    let src = include_str!("./validate_draw.wgsl");

    #[cfg(feature = "wgsl")]
    let module = naga::front::wgsl::parse_str(src).map_err(|inner| {
        CreateShaderModuleError::Parsing(naga::error::ShaderError {
            source: src.to_string(),
            label: None,
            inner: Box::new(inner),
        })
    })?;
    #[cfg(not(feature = "wgsl"))]
    #[allow(clippy::diverging_sub_expression)]
    let module = panic!("Indirect validation requires the wgsl feature flag to be enabled!");

    let info = crate::device::create_validator(
        wgt::Features::IMMEDIATES,
        wgt::DownlevelFlags::empty(),
        naga::valid::ValidationFlags::all(),
    )
    .validate(&module)
    .map_err(|inner| {
        CreateShaderModuleError::Validation(naga::error::ShaderError {
            source: src.to_string(),
            label: None,
            inner,
        })
    })?;
    let hal_shader = hal::ShaderInput::Naga(hal::NagaShader {
        module: alloc::borrow::Cow::Owned(module),
        info,
        debug_source: None,
    });
    let hal_desc = hal::ShaderModuleDescriptor {
        label: hal_label(
            Some("(wgpu internal) Indirect draw validation shader module"),
            instance_flags,
        ),
        runtime_checks: wgt::ShaderRuntimeChecks::unchecked(),
    };
    let module = unsafe { device.create_shader_module(&hal_desc, hal_shader) }.map_err(
        |error| match error {
            hal::ShaderError::Device(error) => {
                CreateShaderModuleError::Device(DeviceError::from_hal(error))
            }
            hal::ShaderError::Compilation(ref msg) => {
                log::error!("Shader error: {msg}");
                CreateShaderModuleError::Generation
            }
        },
    )?;

    Ok(module)
}

fn create_validation_pipeline(
    device: &dyn hal::DynDevice,
    module: &dyn hal::DynShaderModule,
    pipeline_layout: &dyn hal::DynPipelineLayout,
    supports_indirect_first_instance: bool,
    write_d3d12_special_constants: bool,
    instance_flags: wgt::InstanceFlags,
) -> Result<Box<dyn hal::DynComputePipeline>, CreateIndirectValidationPipelineError> {
    let pipeline_desc = hal::ComputePipelineDescriptor {
        label: hal_label(
            Some("(wgpu internal) Indirect draw validation pipeline"),
            instance_flags,
        ),
        layout: pipeline_layout,
        stage: hal::ProgrammableStage {
            module,
            entry_point: "main",
            constants: &hashbrown::HashMap::from([
                (
                    "supports_indirect_first_instance".to_string(),
                    f64::from(supports_indirect_first_instance),
                ),
                (
                    "write_d3d12_special_constants".to_string(),
                    f64::from(write_d3d12_special_constants),
                ),
            ]),
            zero_initialize_workgroup_memory: false,
        },
        cache: None,
    };
    let pipeline = unsafe { device.create_compute_pipeline(&pipeline_desc) }
        .map_err(CreatePipelineError::from_hal_without_device_loss)?;

    Ok(pipeline)
}

fn create_bind_group_layout(
    device: &dyn hal::DynDevice,
    read_only: bool,
    has_dynamic_offset: bool,
    min_binding_size: wgt::BufferSize,
    label: Option<&'static str>,
) -> Result<Box<dyn hal::DynBindGroupLayout>, CreateIndirectValidationPipelineError> {
    let bind_group_layout_desc = hal::BindGroupLayoutDescriptor {
        label,
        flags: hal::BindGroupLayoutFlags::empty(),
        entries: &[wgt::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgt::ShaderStages::COMPUTE,
            ty: wgt::BindingType::Buffer {
                ty: wgt::BufferBindingType::Storage { read_only },
                has_dynamic_offset,
                min_binding_size: Some(min_binding_size),
            },
            count: None,
        }],
    };
    let bind_group_layout = unsafe {
        device
            .create_bind_group_layout(&bind_group_layout_desc)
            .map_err(DeviceError::from_hal)?
    };

    Ok(bind_group_layout)
}

/// Returns the alignment of the dynamic offsets into the source buffer.
///
/// The shader reads the source buffer as an array of `u32`, so the alignment is at least 4.
fn src_dynamic_offset_alignment(limits: &Limits) -> u64 {
    u64::from(limits.min_storage_buffer_offset_alignment).max(4)
}

/// Returns the largest binding size that when combined with dynamic offsets can address the whole buffer.
fn calculate_src_buffer_binding_size(buffer_size: u64, limits: &Limits) -> u64 {
    let max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size;
    let min_storage_buffer_offset_alignment = src_dynamic_offset_alignment(limits);

    if buffer_size <= max_storage_buffer_binding_size {
        buffer_size
    } else {
        let buffer_rem = buffer_size % min_storage_buffer_offset_alignment;
        let binding_rem = max_storage_buffer_binding_size % min_storage_buffer_offset_alignment;

        // Can the buffer remainder fit in the binding remainder?
        // If so, align max binding size and add buffer remainder
        if buffer_rem <= binding_rem {
            max_storage_buffer_binding_size - binding_rem + buffer_rem
        }
        // If not, align max binding size, shorten it by a chunk and add buffer remainder
        else {
            max_storage_buffer_binding_size - binding_rem - min_storage_buffer_offset_alignment
                + buffer_rem
        }
    }
}

/// Splits the given `offset` into a dynamic offset & offset.
fn calculate_src_offsets(
    buffer_size: u64,
    limits: &Limits,
    offset: u64,
    data_size: u64,
) -> (u64, u64) {
    const MAX_DATA_SIZE: u64 = 20; // indexed indirect draw params are 20B
    let binding_size = calculate_src_buffer_binding_size(buffer_size, limits);
    let min_storage_buffer_offset_alignment = src_dynamic_offset_alignment(limits);

    assert!([16, MAX_DATA_SIZE].contains(&data_size));
    assert!(buffer_size >= data_size);
    assert!(offset <= buffer_size - data_size);
    assert!(binding_size <= buffer_size);

    // Invariants that the outputs of this function must satisfy:
    // - out_dynamic_offset + out_offset = offset
    // - out_dynamic_offset % min_storage_buffer_offset_alignment = 0
    // - out_dynamic_offset + binding_size <= buffer_size
    // - out_offset + data_size <= binding_size

    // Align the max offset in the binding and treat it as the stride between
    // dynamic offsets.
    //
    // `dynamic_offset_stride` could just be `min_storage_buffer_offset_alignment`
    // but we want to make it as large as possible since setting dynamic
    // offsets requires extra calls to setBindGroup and then to dispatch,
    // calls which we want to minimize.
    //
    // Use `MAX_DATA_SIZE` instead of the actual `data_size` so that the
    // resulting stride is the same for both indexed and non-indexed draw calls,
    // reducing the likelihood of `out_dynamic_offset` being different.
    let dynamic_offset_stride = binding_size.saturating_sub(MAX_DATA_SIZE)
        / min_storage_buffer_offset_alignment
        * min_storage_buffer_offset_alignment;
    if dynamic_offset_stride == 0 {
        return (0, offset);
    }

    let max_dynamic_offset = buffer_size - binding_size;
    let out_dynamic_offset =
        max_dynamic_offset.min(offset / dynamic_offset_stride * dynamic_offset_stride);
    let out_offset = offset - out_dynamic_offset;

    (out_dynamic_offset, out_offset)
}

#[derive(Debug)]
struct StagingEntry {
    raw: Box<dyn hal::DynBuffer>,
    ptr: NonNull<u8>,
    is_coherent: bool,
}

unsafe impl Send for StagingEntry {}
unsafe impl Sync for StagingEntry {}

impl StagingEntry {
    fn dispose(self, device: &dyn hal::DynDevice) {
        unsafe {
            device.unmap_buffer(self.raw.as_ref());
            device.destroy_buffer(self.raw);
        }
    }
}

#[derive(Debug)]
struct StagingEntryInUse {
    entry: StagingEntry,
    cursor: u64,
    barrier_recorded: bool,
    dirty: bool,
}

#[derive(Debug)]
struct BufferPoolEntry {
    buffer: Box<dyn hal::DynBuffer>,
    bind_group: Box<dyn hal::DynBindGroup>,
}

fn create_buffer_and_bind_group(
    device: &dyn hal::DynDevice,
    usage: wgt::BufferUses,
    bind_group_layout: &dyn hal::DynBindGroupLayout,
    buffer_label: Option<&'static str>,
    bind_group_label: Option<&'static str>,
) -> Result<BufferPoolEntry, hal::DeviceError> {
    let buffer_desc = hal::BufferDescriptor {
        label: buffer_label,
        size: BUFFER_SIZE.get(),
        usage,
        memory_flags: hal::MemoryFlags::empty(),
    };
    let (buffer, _) = unsafe { device.create_buffer(&buffer_desc) }?;
    let bind_group_desc = hal::BindGroupDescriptor {
        label: bind_group_label,
        layout: bind_group_layout,
        entries: &[hal::BindGroupEntry {
            binding: 0,
            resource_index: 0,
            count: 1,
        }],
        // SAFETY: We just created the buffer with this size.
        buffers: &[hal::BufferBinding::new_unchecked(
            buffer.as_ref(),
            0,
            BUFFER_SIZE,
        )],
        samplers: &[],
        textures: &[],
        acceleration_structures: &[],
        external_textures: &[],
    };
    let bind_group = unsafe { device.create_bind_group(&bind_group_desc) }?;
    Ok(BufferPoolEntry { buffer, bind_group })
}

#[derive(Clone)]
struct CurrentEntry {
    index: usize,
    offset: u64,
}

/// Holds all command buffer-level resources that are needed to validate indirect draws.
pub(crate) struct DrawResources {
    device: Arc<Device>,
    dst_entries: Vec<BufferPoolEntry>,
    metadata_entries: Vec<BufferPoolEntry>,
    staging_entries: Vec<StagingEntryInUse>,
    current_staging_entry: Option<usize>,
}

impl Drop for DrawResources {
    fn drop(&mut self) {
        if let Some(ref indirect_validation) = self.device.indirect_validation {
            let indirect_draw_validation = &indirect_validation.draw;
            indirect_draw_validation.release_dst_entries(self.dst_entries.drain(..));
            indirect_draw_validation.release_metadata_entries(self.metadata_entries.drain(..));
            indirect_draw_validation.release_staging_entries(
                self.device.raw(),
                self.staging_entries.drain(..).map(|used| used.entry),
            );
        }
    }
}

impl DrawResources {
    pub(crate) fn new(device: Arc<Device>) -> Self {
        DrawResources {
            device,
            dst_entries: Vec::new(),
            metadata_entries: Vec::new(),
            staging_entries: Vec::new(),
            current_staging_entry: None,
        }
    }

    pub(crate) fn get_dst_buffer(&self, index: usize) -> &dyn hal::DynBuffer {
        self.dst_entries.get(index).unwrap().buffer.as_ref()
    }

    fn get_dst_bind_group(&self, index: usize) -> &dyn hal::DynBindGroup {
        self.dst_entries.get(index).unwrap().bind_group.as_ref()
    }

    fn get_metadata_buffer(&self, index: usize) -> &dyn hal::DynBuffer {
        self.metadata_entries.get(index).unwrap().buffer.as_ref()
    }

    fn get_metadata_bind_group(&self, index: usize) -> &dyn hal::DynBindGroup {
        self.metadata_entries
            .get(index)
            .unwrap()
            .bind_group
            .as_ref()
    }

    fn get_dst_subrange(
        &mut self,
        size: u64,
        current_entry: &mut Option<CurrentEntry>,
    ) -> Result<(usize, u64), DeviceError> {
        let indirect_draw_validation = &self.device.indirect_validation.as_ref().unwrap().draw;
        let ensure_entry = |index: usize| {
            if self.dst_entries.len() <= index {
                let entry = indirect_draw_validation
                    .acquire_dst_entry(self.device.raw(), self.device.instance_flags)?;
                self.dst_entries.push(entry);
            }
            Ok(())
        };
        let entry_data = Self::get_subrange_impl(ensure_entry, current_entry, size)?;
        Ok((entry_data.index, entry_data.offset))
    }

    fn get_metadata_subrange(
        &mut self,
        draw: &Draw,
        size: u64,
        current_entry: &mut Option<CurrentEntry>,
    ) -> Result<(usize, u64), DeviceError> {
        let ensure_entry = |index: usize| {
            if self.metadata_entries.len() <= index {
                let entry =
                    draw.acquire_metadata_entry(self.device.raw(), self.device.instance_flags)?;
                self.metadata_entries.push(entry);
            }
            Ok(())
        };
        let entry_data = Self::get_subrange_impl(ensure_entry, current_entry, size)?;
        Ok((entry_data.index, entry_data.offset))
    }

    fn get_staging_subrange(
        &mut self,
        draw: &Draw,
        size: u64,
    ) -> Result<(usize, u64), DeviceError> {
        debug_assert!(size <= STAGING_CHUNK_SIZE);
        debug_assert!(size.is_multiple_of(wgt::COPY_BUFFER_ALIGNMENT));
        if let Some(index) = self.current_staging_entry {
            let used = &mut self.staging_entries[index];
            if used.cursor + size <= STAGING_CHUNK_SIZE {
                let offset = used.cursor;
                used.cursor += size;
                used.dirty = true;
                return Ok((index, offset));
            }
        }

        let entry = draw.acquire_staging_entry(&self.device)?;
        let index = self.staging_entries.len();
        self.staging_entries.push(StagingEntryInUse {
            entry,
            cursor: size,
            barrier_recorded: false,
            dirty: true,
        });
        self.current_staging_entry = Some(index);
        Ok((index, 0))
    }

    fn get_subrange_impl(
        ensure_entry: impl FnOnce(usize) -> Result<(), hal::DeviceError>,
        current_entry: &mut Option<CurrentEntry>,
        size: u64,
    ) -> Result<CurrentEntry, DeviceError> {
        let index = if let Some(current_entry) = current_entry.as_mut() {
            if current_entry.offset + size <= BUFFER_SIZE.get() {
                let entry_data = current_entry.clone();
                current_entry.offset += size;
                return Ok(entry_data);
            } else {
                current_entry.index + 1
            }
        } else {
            0
        };

        ensure_entry(index).map_err(DeviceError::from_hal)?;

        let entry_data = CurrentEntry { index, offset: 0 };

        *current_entry = Some(CurrentEntry {
            index,
            offset: size,
        });

        Ok(entry_data)
    }
}

/// This must match the `MetadataEntry` struct used by the shader.
#[repr(C)]
struct MetadataEntry {
    src_offset: u32,
    dst_offset: u32,
    vertex_or_index_limit: u32,
    instance_limit: u32,
}

impl MetadataEntry {
    fn new(
        indexed: bool,
        src_offset: u64,
        dst_offset: u64,
        vertex_or_index_limit: u64,
        instance_limit: u64,
    ) -> Self {
        const U32_MAX_AS_U64: u64 = u32::MAX as u64;

        let src_offset = u64_offset_to_u32_offset(src_offset);
        let src_offset = src_offset / 4; // translate byte offset to offset in u32's

        // `src_offset` needs at most 30 bits,
        // pack `indexed` in bit 31 of `src_offset`
        let src_offset = src_offset | ((indexed as u32) << 31);

        // max value for limits since first_X and X_count indirect draw arguments are u32
        let max_limit = U32_MAX_AS_U64 + U32_MAX_AS_U64; // 1 11111111 11111111 11111111 11111110

        let vertex_or_index_limit = vertex_or_index_limit.min(max_limit);
        let vertex_or_index_limit_bit_32 = (vertex_or_index_limit >> 32) as u32; // extract bit 32
        let vertex_or_index_limit = vertex_or_index_limit as u32; // truncate the limit to a u32

        let instance_limit = instance_limit.min(max_limit);
        let instance_limit_bit_32 = (instance_limit >> 32) as u32; // extract bit 32
        let instance_limit = instance_limit as u32; // truncate the limit to a u32

        let dst_offset = u64_offset_to_u32_offset(dst_offset);
        let dst_offset = dst_offset / 4; // translate byte offset to offset in u32's

        // `dst_offset` needs at most 30 bits,
        // pack `vertex_or_index_limit_bit_32` in bit 30 of `dst_offset` and
        // pack `instance_limit_bit_32` in bit 31 of `dst_offset`
        let dst_offset =
            dst_offset | (vertex_or_index_limit_bit_32 << 30) | (instance_limit_bit_32 << 31);

        Self {
            src_offset,
            dst_offset,
            vertex_or_index_limit,
            instance_limit,
        }
    }
}

#[derive(Copy, Clone)]
enum BatchStagingLocation {
    Pooled { index: usize, offset: u64 },
    OneOff { index: usize, offset: u64 },
}

struct DrawIndirectValidationBatch {
    src_buffer: Arc<crate::resource::Buffer>,
    src_dynamic_offset: u64,
    dst_resource_index: usize,
    entries: Vec<MetadataEntry>,

    staging_location: BatchStagingLocation,
    metadata_resource_index: usize,
    metadata_buffer_offset: u64,
}

impl DrawIndirectValidationBatch {
    /// Data to be written to the metadata buffer.
    fn metadata(&self) -> &[u8] {
        unsafe {
            core::slice::from_raw_parts(
                self.entries.as_ptr().cast::<u8>(),
                self.entries.len() * size_of::<MetadataEntry>(),
            )
        }
    }
}

/// Accumulates all needed data needed to validate indirect draws.
pub(crate) struct DrawBatcher {
    batches: FastHashMap<(TrackerIndex, u64, usize), DrawIndirectValidationBatch>,
    current_dst_entry: Option<CurrentEntry>,
}

impl DrawBatcher {
    pub(crate) fn new() -> Self {
        Self {
            batches: FastHashMap::default(),
            current_dst_entry: None,
        }
    }

    /// Add an indirect draw to be validated.
    ///
    /// Returns the index of the indirect buffer in `indirect_draw_validation_resources`
    /// and the offset to be used for the draw.
    pub(crate) fn add<'a>(
        &mut self,
        indirect_draw_validation_resources: &'a mut DrawResources,
        device: &Device,
        src_buffer: &Arc<crate::resource::Buffer>,
        offset: u64,
        family: crate::command::DrawCommandFamily,
        vertex_or_index_limit: u64,
        instance_limit: u64,
    ) -> Result<(usize, u64), DeviceError> {
        let stride = crate::command::get_dst_stride_of_indirect_args(device.backend(), family);

        let (dst_resource_index, dst_offset) = indirect_draw_validation_resources
            .get_dst_subrange(stride, &mut self.current_dst_entry)?;

        let buffer_size = src_buffer.size;
        let data_size = get_src_stride_of_indirect_args(family);
        let (src_dynamic_offset, src_offset) = calculate_src_offsets(
            buffer_size,
            &device.adapter.raw.capabilities.limits,
            offset,
            data_size,
        );

        let src_buffer_tracker_index = src_buffer.tracker_index();

        let entry = MetadataEntry::new(
            family == crate::command::DrawCommandFamily::DrawIndexed,
            src_offset,
            dst_offset,
            vertex_or_index_limit,
            instance_limit,
        );

        match self.batches.entry((
            src_buffer_tracker_index,
            src_dynamic_offset,
            dst_resource_index,
        )) {
            hashbrown::hash_map::Entry::Occupied(mut occupied_entry) => {
                occupied_entry.get_mut().entries.push(entry)
            }
            hashbrown::hash_map::Entry::Vacant(vacant_entry) => {
                vacant_entry.insert(DrawIndirectValidationBatch {
                    src_buffer: src_buffer.clone(),
                    src_dynamic_offset,
                    dst_resource_index,
                    entries: vec![entry],

                    // these will be initialized once we accumulated all entries for the batch
                    staging_location: BatchStagingLocation::Pooled {
                        index: 0,
                        offset: 0,
                    },
                    metadata_resource_index: 0,
                    metadata_buffer_offset: 0,
                });
            }
        }

        Ok((dst_resource_index, dst_offset))
    }
}

/// Indirect draw validation doesn't support u64 offsets.
///
/// This fn should never panic due to the assert in [`Draw::new`].
fn u64_offset_to_u32_offset(offset: u64) -> u32 {
    offset.try_into().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use core::ptr::slice_from_raw_parts;
    use hal::Instance as _;

    use crate::{
        indirect_validation::BindGroups,
        init_tracker::BufferInitTracker,
        instance::Instance,
        lock::RwLock,
        resource::{Buffer, BufferMapState, BufferState, ResourceState, TrackingData},
        snatch::Snatchable,
        weak_vec::WeakVec,
    };

    fn create_test_device_and_draw() -> (Arc<Device>, Arc<crate::device::queue::Queue>, Draw) {
        let hal_instance = unsafe {
            <hal::api::Noop as hal::Api>::Instance::init(&hal::InstanceDescriptor {
                name: "test",
                flags: wgt::InstanceFlags::default(),
                memory_budget_thresholds: wgt::MemoryBudgetThresholds::default(),
                backend_options: wgt::BackendOptions {
                    noop: wgt::NoopBackendOptions {
                        enable: true,
                        features: Some(wgt::Features::empty()),
                        limits: Some(Limits {
                            max_storage_buffers_per_shader_stage: 1,
                            ..Limits::downlevel_defaults()
                        }),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                telemetry: None,
                display: None,
            })
        }
        .unwrap();
        let instance =
            Instance::from_hal_instance::<hal::api::Noop>(String::from("test"), hal_instance);
        let adapter = instance
            .request_adapter(&wgt::RequestAdapterOptions::default(), wgt::Backends::NOOP)
            .unwrap();
        let (device, queue) = adapter
            .request_device(&wgt::DeviceDescriptor {
                required_limits: Limits {
                    max_storage_buffers_per_shader_stage: 1,
                    ..Limits::downlevel_defaults()
                },
                ..Default::default()
            })
            .unwrap();

        let draw = Draw {
            module: Box::new(hal::noop::Resource),
            metadata_bind_group_layout: Box::new(hal::noop::Resource),
            src_bind_group_layout: Box::new(hal::noop::Resource),
            dst_bind_group_layout: Box::new(hal::noop::Resource),
            pipeline_layout: Box::new(hal::noop::Resource),
            pipeline: Box::new(hal::noop::Resource),
            free_indirect_entries: Mutex::new(rank::BUFFER_POOL, Vec::new()),
            free_metadata_entries: Mutex::new(rank::BUFFER_POOL, Vec::new()),
            free_staging_entries: Mutex::new(rank::BUFFER_POOL, Vec::new()),
        };

        (device, queue, draw)
    }

    fn create_test_indirect_buffer(device: &Arc<Device>, size: u64) -> Arc<Buffer> {
        let (raw, _) = unsafe {
            device.raw().create_buffer(&hal::BufferDescriptor {
                label: None,
                size,
                usage: wgt::BufferUses::INDIRECT | wgt::BufferUses::STORAGE_READ_ONLY,
                memory_flags: hal::MemoryFlags::empty(),
            })
        }
        .unwrap();
        Arc::new(Buffer {
            state: ResourceState::Valid(BufferState {
                raw: Snatchable::new(raw),
            }),
            device: device.clone(),
            usage: wgt::BufferUsages::INDIRECT,
            size,
            initialization_status: RwLock::new(
                rank::BUFFER_INITIALIZATION_STATUS,
                BufferInitTracker::new(size),
            ),
            map_state: Arc::new(RwLock::new(rank::BUFFER_MAP_STATE, BufferMapState::Idle)),
            label: String::new(),
            tracking_data: TrackingData::new(device.tracker_indices.buffers.clone()),
            bind_groups: Mutex::new(rank::BUFFER_BIND_GROUPS, WeakVec::new()),
            timestamp_normalization_bind_group: Snatchable::empty(),
            indirect_validation_bind_groups: Snatchable::new(BindGroups {
                dispatch: Box::new(hal::noop::Resource),
                draw: Box::new(hal::noop::Resource),
            }),
        })
    }

    fn make_batcher(
        draw: &Draw,
        device: &Arc<Device>,
        resources: &mut DrawResources,
        src_buffer: &Arc<Buffer>,
        batches_spec: &[(u64, usize, u32)],
    ) -> DrawBatcher {
        let mut batcher = DrawBatcher::new();
        for &(src_dynamic_offset, dst_resource_index, entry_count) in batches_spec {
            while resources.dst_entries.len() <= dst_resource_index {
                let entry = draw
                    .acquire_dst_entry(device.raw(), device.instance_flags)
                    .unwrap();
                resources.dst_entries.push(entry);
            }
            let entries = (0..entry_count)
                .map(|i| MetadataEntry {
                    src_offset: i,
                    dst_offset: i * 4,
                    vertex_or_index_limit: 100 + i,
                    instance_limit: 10 + i,
                })
                .collect();
            batcher.batches.insert(
                (
                    src_buffer.tracker_index(),
                    src_dynamic_offset,
                    dst_resource_index,
                ),
                DrawIndirectValidationBatch {
                    src_buffer: src_buffer.clone(),
                    src_dynamic_offset,
                    dst_resource_index,
                    entries,
                    staging_location: BatchStagingLocation::Pooled {
                        index: 0,
                        offset: 0,
                    },
                    metadata_resource_index: 0,
                    metadata_buffer_offset: 0,
                },
            );
        }
        batcher
    }

    fn read_metadata_words(
        device: &Device,
        resources: &DrawResources,
        index: usize,
        byte_offset: u64,
        byte_len: u64,
    ) -> Vec<u32> {
        let buffer = resources.get_metadata_buffer(index);
        let mapping = unsafe {
            device
                .raw()
                .map_buffer(buffer, byte_offset..byte_offset + byte_len)
        }
        .unwrap();
        let bytes = unsafe { &*slice_from_raw_parts(mapping.ptr.as_ptr(), byte_len as usize) };
        let words = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        unsafe { device.raw().unmap_buffer(buffer) };
        words
    }

    fn release_all_resources(device: &Device, draw: &Draw, resources: &mut DrawResources) {
        draw.release_dst_entries(resources.dst_entries.drain(..));
        draw.release_metadata_entries(resources.metadata_entries.drain(..));
        draw.release_staging_entries(
            device.raw(),
            resources.staging_entries.drain(..).map(|used| used.entry),
        );
        resources.current_staging_entry = None;
    }

    #[test]
    fn pooled_staging_reused_across_submissions_and_multipass() {
        let (device, queue, draw) = create_test_device_and_draw();
        let src_buffer = create_test_indirect_buffer(&device, 4096);

        let mut encoder = device
            .command_allocator
            .acquire_encoder(device.raw(), queue.raw())
            .unwrap();

        let mut resources = DrawResources::new(device.clone());
        let mut temp_resources = Vec::new();
        {
            let snatch_guard = device.snatchable_lock.read();

            unsafe { encoder.begin_encoding(None) }.unwrap();
            let batcher1 = make_batcher(&draw, &device, &mut resources, &src_buffer, &[(0, 0, 2)]);
            draw.inject_validation_pass(
                &device,
                &snatch_guard,
                &mut resources,
                &mut temp_resources,
                encoder.as_mut(),
                batcher1,
            )
            .unwrap();
            let cmd1 = unsafe { encoder.end_encoding() }.unwrap();

            unsafe { encoder.begin_encoding(None) }.unwrap();
            let batcher2 =
                make_batcher(&draw, &device, &mut resources, &src_buffer, &[(256, 0, 3)]);
            draw.inject_validation_pass(
                &device,
                &snatch_guard,
                &mut resources,
                &mut temp_resources,
                encoder.as_mut(),
                batcher2,
            )
            .unwrap();
            let cmd2 = unsafe { encoder.end_encoding() }.unwrap();

            assert!(
                temp_resources.is_empty(),
                "pooled staging path must not allocate TempResource::StagingBuffer"
            );
            assert_eq!(resources.staging_entries.len(), 1);
            assert_eq!(
                resources.staging_entries[0].cursor,
                5 * size_of::<MetadataEntry>() as u64
            );
            assert!(resources.staging_entries[0].barrier_recorded);

            unsafe {
                queue
                    .raw()
                    .submit(&[cmd1.as_ref()], &[], (device.fence.as_ref(), 1))
            }
            .unwrap();
            assert_eq!(
                read_metadata_words(&device, &resources, 0, 0, 2 * 16),
                vec![0, 0, 100, 10, 1, 4, 101, 11]
            );

            unsafe {
                queue
                    .raw()
                    .submit(&[cmd2.as_ref()], &[], (device.fence.as_ref(), 2))
            }
            .unwrap();
            assert_eq!(
                read_metadata_words(&device, &resources, 0, 0, 3 * 16),
                vec![0, 0, 100, 10, 1, 4, 101, 11, 2, 8, 102, 12]
            );

            unsafe { encoder.reset_all(vec![cmd1, cmd2]) };
        }

        release_all_resources(&device, &draw, &mut resources);
        assert_eq!(draw.free_staging_entries.lock().len(), 1);

        let mut resources2 = DrawResources::new(device.clone());
        {
            let snatch_guard = device.snatchable_lock.read();
            unsafe { encoder.begin_encoding(None) }.unwrap();
            let batcher = make_batcher(&draw, &device, &mut resources2, &src_buffer, &[(0, 0, 1)]);
            draw.inject_validation_pass(
                &device,
                &snatch_guard,
                &mut resources2,
                &mut temp_resources,
                encoder.as_mut(),
                batcher,
            )
            .unwrap();
            let cmd = unsafe { encoder.end_encoding() }.unwrap();

            assert!(temp_resources.is_empty());
            assert_eq!(draw.free_staging_entries.lock().len(), 0);
            assert_eq!(resources2.staging_entries.len(), 1);
            assert!(!resources2.staging_entries[0].dirty);
            assert!(resources2.staging_entries[0].barrier_recorded);

            unsafe {
                queue
                    .raw()
                    .submit(&[cmd.as_ref()], &[], (device.fence.as_ref(), 3))
            }
            .unwrap();
            assert_eq!(
                read_metadata_words(&device, &resources2, 0, 0, 16),
                vec![0, 0, 100, 10]
            );

            unsafe { encoder.reset_all(vec![cmd]) };
        }

        release_all_resources(&device, &draw, &mut resources2);
        assert_eq!(draw.free_staging_entries.lock().len(), 1);

        device.command_allocator.release_encoder(encoder);
        draw.dispose(device.raw());
    }

    #[test]
    fn staging_chunk_rollover_oversized_fallback_and_pool_cap() {
        let (device, queue, draw) = create_test_device_and_draw();
        let src_buffer = create_test_indirect_buffer(&device, 4096);

        let mut encoder = device
            .command_allocator
            .acquire_encoder(device.raw(), queue.raw())
            .unwrap();
        let mut resources = DrawResources::new(device.clone());
        let mut temp_resources = Vec::new();

        {
            let snatch_guard = device.snatchable_lock.read();

            unsafe { encoder.begin_encoding(None) }.unwrap();
            let batcher = make_batcher(
                &draw,
                &device,
                &mut resources,
                &src_buffer,
                &[(0, 0, 3000), (256, 0, 3000)],
            );
            draw.inject_validation_pass(
                &device,
                &snatch_guard,
                &mut resources,
                &mut temp_resources,
                encoder.as_mut(),
                batcher,
            )
            .unwrap();
            let cmd1 = unsafe { encoder.end_encoding() }.unwrap();
            assert!(temp_resources.is_empty());
            assert_eq!(resources.staging_entries.len(), 2);

            unsafe { encoder.begin_encoding(None) }.unwrap();
            let batcher_large =
                make_batcher(&draw, &device, &mut resources, &src_buffer, &[(0, 0, 4097)]);
            draw.inject_validation_pass(
                &device,
                &snatch_guard,
                &mut resources,
                &mut temp_resources,
                encoder.as_mut(),
                batcher_large,
            )
            .unwrap();
            let cmd2 = unsafe { encoder.end_encoding() }.unwrap();
            assert_eq!(temp_resources.len(), 1);
            assert!(matches!(temp_resources[0], TempResource::StagingBuffer(_)));
            assert_eq!(resources.staging_entries.len(), 2);

            unsafe { encoder.reset_all(vec![cmd1, cmd2]) };
        }
        temp_resources.clear();
        release_all_resources(&device, &draw, &mut resources);

        let mut extra = Vec::new();
        for _ in 0..(MAX_FREE_STAGING_ENTRIES + 4) {
            extra.push(draw.acquire_staging_entry(&device).unwrap());
        }
        draw.release_staging_entries(device.raw(), extra.into_iter());
        assert_eq!(
            draw.free_staging_entries.lock().len(),
            MAX_FREE_STAGING_ENTRIES
        );

        device.command_allocator.release_encoder(encoder);
        draw.dispose(device.raw());
    }

    #[test]
    fn calculate_src_offsets_test() {
        const MBUS: u64 = 256 << 20; // default max_buffer_size
        const MBIS: u64 = 128 << 20; // default max_storage_buffer_binding_size

        #[rustfmt::skip]
        let cases: &[(u64, u64, u32, u64, u64, u64, u64)] = &[
            // (buffer_size, max_binding_size, offset_alignment, data_size, offset, out_dynamic_offset, out_offset)

            // data at start of buffer
            (MBUS, MBIS, 32,  16, 0, 0, 0),
            // data at end of buffer
            (MBUS, MBIS, 32,  16, MBUS - 16, MBIS, MBIS - 16),
            // data at end of buffer, where buffer_size % alignment != 0
            (MBUS + 4, MBUS, 32, 16, MBUS + 4 - 16, 32, MBUS - 32 + 4 - 16),
            // data before/straddling/after middle of the buffer with
            // max binding size limit being half of the buffer size
            // alignment = 32
            (512, 256, 32,  16, 240, 224, 16), // before middle
            (512, 256, 32,  16, 248, 224, 24), // straddling middle
            (512, 256, 32,  16, 256, 224, 32), // after middle
            // alignment = 64
            (512, 256, 64,  16, 240, 192, 48), // before middle
            (512, 256, 64,  16, 248, 192, 56), // straddling middle
            (512, 256, 64,  16, 256, 192, 64), // after middle
            // alignment = 128
            (512, 256, 128, 16, 240, 128, 112), // before middle
            (512, 256, 128, 16, 248, 128, 120), // straddling middle
            (512, 256, 128, 16, 256, 256, 0), // after middle
            // as above but with data_size = 20
            // alignment = 32
            (512, 256, 32,  20, 236, 224, 12), // before middle
            (512, 256, 32,  20, 244, 224, 20), // straddling middle
            (512, 256, 32,  20, 252, 224, 28), // after middle
            // alignment = 64
            (512, 256, 64,  20, 236, 192, 44), // before middle
            (512, 256, 64,  20, 244, 192, 52), // straddling middle
            (512, 256, 64,  20, 252, 192, 60), // after middle
            // alignment = 128
            (512, 256, 128, 20, 236, 128, 108), // before middle
            (512, 256, 128, 20, 244, 128, 116), // straddling middle
            (512, 256, 128, 20, 252, 128, 124), // after middle
            // alignment < 4 is raised to 4
            (514, 256, 1,   16, 496, 260, 236),
        ];

        for &(
            buffer_size,
            max_storage_buffer_binding_size,
            min_storage_buffer_offset_alignment,
            data_size,
            offset,
            expected_out_dynamic_offset,
            expected_out_offset,
        ) in cases
        {
            let limits = Limits {
                max_storage_buffer_binding_size,
                min_storage_buffer_offset_alignment,
                ..Limits::default()
            };
            let (out_dynamic_offset, out_offset) =
                calculate_src_offsets(buffer_size, &limits, offset, data_size);
            let binding_size = calculate_src_buffer_binding_size(buffer_size, &limits);
            // check invariants
            assert_eq!(out_dynamic_offset + out_offset, offset);
            assert_eq!(
                out_dynamic_offset % min_storage_buffer_offset_alignment as u64,
                0
            );
            assert!(out_dynamic_offset + binding_size <= buffer_size);
            assert!(out_offset + data_size <= binding_size);
            assert_eq!(out_offset % 4, 0);
            // check output matches
            assert_eq!(
                (out_dynamic_offset, out_offset),
                (expected_out_dynamic_offset, expected_out_offset),
                "buffer_size={buffer_size} \
                 max_binding_size={max_storage_buffer_binding_size} \
                 offset_alignment={min_storage_buffer_offset_alignment} \
                 data_size={data_size} \
                 offset={offset}"
            );
        }
    }
}

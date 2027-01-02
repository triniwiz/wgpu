use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(MULTISAMPLE_RESOLVE);
}

/// Resolves a multisampled pass with and without depth, stored samples, and a color texture that
/// shaders can read. GLES has different code for each of these.
#[apply(gpu_test!)]
static MULTISAMPLE_RESOLVE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(multisample_resolve);

async fn multisample_resolve(ctx: TestingContext) {
    for with_depth in [false, true] {
        for store in [wgpu::StoreOp::Store, wgpu::StoreOp::Discard] {
            for readable in [false, true] {
                resolve(&ctx, with_depth, store, readable).await;
            }
        }
    }
}

async fn resolve(ctx: &TestingContext, with_depth: bool, store: wgpu::StoreOp, readable: bool) {
    // Draws green in front of red, in the order that needs a depth buffer to come out right.
    let shader = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "struct Out { @builtin(position) position: vec4f, @location(0) color: vec4f }
                @vertex fn vs_main(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Out {
                    let p = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                    let behind = f32(instance);
                    return Out(
                        vec4f(p[index], 0.25 + behind * 0.5, 1.0),
                        vec4f(behind, 1.0 - behind, 0.0, 1.0),
                    );
                }
                @fragment fn fs_main(in: Out) -> @location(0) vec4f { return in.color; }"
                    .into(),
            ),
        });
    let texture = |format, sample_count, usage| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            texture_binding_view_dimension: None,
            usage,
            view_formats: &[],
        })
    };
    let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let color_format = wgpu::TextureFormat::Rgba8Unorm;
    let depth_format = wgpu::TextureFormat::Depth24Plus;
    let color_usage = if readable {
        attachment | wgpu::TextureUsages::TEXTURE_BINDING
    } else {
        attachment
    };
    let color = texture(color_format, 4, color_usage).create_view(&Default::default());
    let depth = texture(depth_format, 4, attachment).create_view(&Default::default());
    let output = texture(color_format, 1, attachment | wgpu::TextureUsages::COPY_SRC);
    let output_view = output.create_view(&Default::default());

    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: with_depth.then(|| wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 4,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(color_format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &color,
            depth_slice: None,
            resolve_target: Some(&output_view),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                store,
            },
        })],
        depth_stencil_attachment: with_depth.then(|| wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipeline);
    pass.draw(0..3, 0..if with_depth { 2 } else { 1 });
    drop(pass);

    let readback = ReadbackBuffers::new(&ctx.device, &output);
    readback.copy_from(&ctx.device, &mut encoder, &output);
    ctx.queue.submit([encoder.finish()]);
    readback
        .assert_buffer_contents(ctx, &[0, 255, 0, 255].repeat(16))
        .await;
}

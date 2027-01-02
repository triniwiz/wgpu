+++
category = "bug-fixes"
area = "gles"
+++

Fix multisampled passes that draw nothing on GLES: those with a depth texture when `GL_EXT_multisampled_render_to_texture` is supported, and those drawing into a texture that shaders can read.

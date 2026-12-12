//! Models: meshes with a transform, and how to draw them.

use cpu_rasteriser::prelude::*;

use crate::prelude::*;

/// A renderable object: meshes, each with its material, and where the object is in the world.
///
/// [`load_obj`] builds a `Model<ObjVertex>` from a file.
///
/// The meshes are in model space. Drawing doesn't apply [`transform`](Model::transform): pass its
/// [`model_matrix`](ModelTransform::model_matrix) to the vertex shader in the vertex uniforms, as
/// in [`Model::draw_to_render_pass`].
///
/// # Examples
///
/// Two meshes that share a material, and one without:
///
/// ```
/// use std::sync::Arc;
///
/// use cpu_rasteriser::prelude::*;
/// use engine::prelude::*;
///
/// let red = Arc::new(Material::new("red".to_owned()));
/// let model = Model::new(
///     vec![
///         Mesh::cube(Colour::WHITE, Some(red.clone())),
///         Mesh::sphere(0.5, 8, 16, Colour::WHITE, Some(red)),
///         Mesh::cube(Colour::WHITE, None),
///     ],
///     ModelTransform::new(Vec3::new(0.0, 1.0, 0.0), EulerAngles::ZERO, Vec3::ONE),
/// );
///
/// assert_eq!(model.meshes.len(), 3);
/// ```
#[derive(Debug, Clone)]
pub struct Model<V: Clone> {
    /// The model's meshes, in model space.
    pub meshes: Vec<Mesh<V>>,
    /// The model's position, rotation, and scale in the world.
    pub transform: ModelTransform,
}
impl<V: Clone> Model<V> {
    /// Creates a model with the given meshes and transform.
    ///
    /// # Examples
    ///
    /// See [`Model`].
    pub fn new(meshes: Vec<Mesh<V>>, transform: ModelTransform) -> Self {
        Self { meshes, transform }
    }

    /// Returns one [`DrawCall`] per mesh, as a triangle list, with fragment uniforms made by
    /// `make_uniforms` from the mesh.
    ///
    /// Use this to submit the draw calls yourself, for example to pass different vertex uniforms
    /// per mesh; otherwise [`draw_to_render_pass`](Model::draw_to_render_pass) and
    /// [`draw_to_render_pass_simd`](Model::draw_to_render_pass_simd) submit them for you.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use cpu_rasteriser::prelude::*;
    /// use engine::prelude::*;
    ///
    /// let red = Arc::new(Material::new("red".to_owned()));
    /// let model = Model::new(
    ///     vec![Mesh::cube(Colour::WHITE, Some(red)), Mesh::cube(Colour::WHITE, None)],
    ///     ModelTransform::new(Vec3::ZERO, EulerAngles::ZERO, Vec3::ONE),
    /// );
    ///
    /// // Meshes without a material are drawn grey.
    /// let draw_calls = model.draw_calls(|mesh| match &mesh.material {
    ///     Some(material) => material.diffuse,
    ///     None => Colour::new(0.5, 0.5, 0.5, 1.0),
    /// });
    /// assert_eq!(draw_calls.count(), 2);
    /// ```
    pub fn draw_calls<U, F>(&self, make_uniforms: F) -> impl Iterator<Item = DrawCall<'_, V, U>>
    where
        F: Fn(&Mesh<V>) -> U,
    {
        self.meshes.iter().map(move |mesh| {
            DrawCall::new(
                &mesh.vertices,
                &mesh.indices,
                PrimitiveMode::TRIANGLES,
                make_uniforms(mesh),
            )
        })
    }

    /// Queues the model's meshes in a render pass, drawn with a scalar [`Pipeline`].
    ///
    /// Each mesh is drawn with a clone of `vertex_uniforms` and fragment uniforms made by
    /// `make_fragment_uniforms` from the mesh, typically from its material. See
    /// [`RenderPass::draw`].
    ///
    /// # Panics
    ///
    /// Panics if the pipeline tests or writes depth and the render pass has no depth buffer, as
    /// [`RenderPass::draw`] does.
    ///
    /// # Examples
    ///
    /// Draw each mesh in its material's diffuse colour, with the model matrix as the vertex
    /// uniforms:
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::sync::Arc;
    ///
    /// use cpu_rasteriser::prelude::*;
    /// use engine::prelude::*;
    ///
    /// struct TransformShader;
    /// impl VertexShader for TransformShader {
    ///     type Vertex = ObjVertex;
    ///     type Uniforms = Mat4;
    ///     type Varyings = f32;
    ///
    ///     fn shade(&self, vertex: ObjVertex, model_matrix: &Mat4) -> (Vec4, f32) {
    ///         (*model_matrix * vertex.position.to_point4(), 0.0)
    ///     }
    /// }
    ///
    /// struct FlatShader;
    /// impl FragmentShader<f32> for FlatShader {
    ///     type Uniforms = Colour;
    ///
    ///     fn shade(&self, _: f32, colour: &Colour) -> Colour {
    ///         *colour
    ///     }
    /// }
    ///
    /// // A cube stretched to cover the whole view.
    /// let red = Material::new("red".to_owned())
    ///     .with_ambient(Colour::BLACK)
    ///     .with_diffuse(Colour::RED)
    ///     .with_specular(Colour::BLACK)
    ///     .with_shininess(1.0);
    /// let model = Model::new(
    ///     vec![Mesh::cube(Colour::WHITE, Some(Arc::new(red)))],
    ///     ModelTransform::new(Vec3::ZERO, EulerAngles::ZERO, Vec3::new(4.0, 4.0, 1.0)),
    /// );
    /// let pipeline = Pipeline::new(TransformShader, FlatShader);
    ///
    /// let extent = Extent::new(4, 4);
    /// let mut target = RenderTarget::new(extent);
    /// let mut renderer = Renderer::new()?;
    /// let mut pass = renderer.begin_render_pass(
    ///     &mut target,
    ///     RenderPassDescriptor {
    ///         viewport: Viewport::full(&extent),
    ///         colour_load_op: LoadOp::Clear(Colour::BLACK),
    ///         depth_load_op: None,
    ///     },
    /// );
    /// model.draw_to_render_pass(&mut pass, &pipeline, model.transform.model_matrix(), |mesh| {
    ///     mesh.material.as_ref().expect("the cube has a material").diffuse
    /// });
    /// pass.finish();
    ///
    /// assert!(target.pixels().iter().all(|&pixel| pixel == Colour::RED));
    /// # Ok(())
    /// # }
    /// ```
    pub fn draw_to_render_pass<'pass, D, VS, FS, F>(
        &'pass self,
        render_pass: &mut RenderPass<'_, 'pass, D>,
        pipeline: &'pass Pipeline<VS, FS>,
        vertex_uniforms: VS::Uniforms,
        make_fragment_uniforms: F,
    ) where
        D: DepthAttachment,
        VS: VertexShader<Vertex = V>,
        FS: FragmentShader<VS::Varyings>,
        VS::Uniforms: Clone,
        F: Fn(&Mesh<V>) -> FS::Uniforms,
    {
        for draw_call in self.draw_calls(make_fragment_uniforms) {
            render_pass.draw(pipeline, draw_call, vertex_uniforms.clone());
        }
    }

    /// Queues the model's meshes in a render pass, drawn with a [`SimdPipeline`].
    ///
    /// Each mesh is drawn with a clone of `vertex_uniforms` and fragment uniforms made by
    /// `make_fragment_uniforms` from the mesh, typically from its material. See
    /// [`RenderPass::draw_simd`]. The fragment shader implements [`FragmentShaderSimd`], where
    /// [`draw_to_render_pass`](Model::draw_to_render_pass) takes a scalar one.
    ///
    /// # Panics
    ///
    /// Panics if the pipeline tests or writes depth and the render pass has no depth buffer, as
    /// [`RenderPass::draw_simd`] does.
    ///
    /// # Examples
    ///
    /// Draw each mesh in its material's diffuse colour, with the model matrix as the vertex
    /// uniforms:
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::sync::Arc;
    ///
    /// use cpu_rasteriser::prelude::*;
    /// use engine::prelude::*;
    ///
    /// #[derive(Interpolate, SimdInterpolate)]
    /// struct Varyings {
    ///     unused: f32,
    /// }
    ///
    /// struct TransformShader;
    /// impl VertexShader for TransformShader {
    ///     type Vertex = ObjVertex;
    ///     type Uniforms = Mat4;
    ///     type Varyings = Varyings;
    ///
    ///     fn shade(&self, vertex: ObjVertex, model_matrix: &Mat4) -> (Vec4, Varyings) {
    ///         (*model_matrix * vertex.position.to_point4(), Varyings { unused: 0.0 })
    ///     }
    /// }
    ///
    /// struct FlatShader;
    /// impl FragmentShaderSimd<Varyings> for FlatShader {
    ///     type Uniforms = Colour;
    ///
    ///     fn shade_simd(&self, _: VaryingsSimd, colour: &Colour) -> ColourSimd {
    ///         ColourSimd::splat(*colour)
    ///     }
    /// }
    ///
    /// // A cube stretched to cover the whole view.
    /// let red = Material::new("red".to_owned())
    ///     .with_ambient(Colour::BLACK)
    ///     .with_diffuse(Colour::RED)
    ///     .with_specular(Colour::BLACK)
    ///     .with_shininess(1.0);
    /// let model = Model::new(
    ///     vec![Mesh::cube(Colour::WHITE, Some(Arc::new(red)))],
    ///     ModelTransform::new(Vec3::ZERO, EulerAngles::ZERO, Vec3::new(4.0, 4.0, 1.0)),
    /// );
    /// let pipeline = SimdPipeline::new(TransformShader, FlatShader);
    ///
    /// let extent = Extent::new(4, 4);
    /// let mut target = RenderTarget::new(extent);
    /// let mut renderer = Renderer::new()?;
    /// let mut pass = renderer.begin_render_pass(
    ///     &mut target,
    ///     RenderPassDescriptor {
    ///         viewport: Viewport::full(&extent),
    ///         colour_load_op: LoadOp::Clear(Colour::BLACK),
    ///         depth_load_op: None,
    ///     },
    /// );
    /// let model_matrix = model.transform.model_matrix();
    /// model.draw_to_render_pass_simd(&mut pass, &pipeline, model_matrix, |mesh| {
    ///     mesh.material.as_ref().expect("the cube has a material").diffuse
    /// });
    /// pass.finish();
    ///
    /// assert!(target.pixels().iter().all(|&pixel| pixel == Colour::RED));
    /// # Ok(())
    /// # }
    /// ```
    pub fn draw_to_render_pass_simd<'pass, D, VS, FS, F>(
        &'pass self,
        render_pass: &mut RenderPass<'_, 'pass, D>,
        pipeline: &'pass SimdPipeline<VS, FS>,
        vertex_uniforms: VS::Uniforms,
        make_fragment_uniforms: F,
    ) where
        D: DepthAttachment,
        VS: VertexShader<Vertex = V>,
        VS::Varyings: SimdInterpolate,
        FS: FragmentShaderSimd<VS::Varyings> + Send + Sync + 'static,
        VS::Uniforms: Clone,
        F: Fn(&Mesh<V>) -> FS::Uniforms,
    {
        for draw_call in self.draw_calls(make_fragment_uniforms) {
            render_pass.draw_simd(pipeline, draw_call, vertex_uniforms.clone());
        }
    }
}
/// Normals for models of [`ObjVertex`].
impl Model<ObjVertex> {
    /// Calculates the vertex normals of every mesh, with [`Mesh::calculate_vertex_normals`].
    ///
    /// # Panics
    ///
    /// Panics if a mesh has an index out of range for its vertices, or a last triangle with
    /// fewer than three indices.
    ///
    /// # Examples
    ///
    /// Give a model built from primitives normals for lighting:
    ///
    /// ```
    /// use cpu_rasteriser::prelude::*;
    /// use engine::prelude::*;
    ///
    /// let mut model = Model::new(
    ///     vec![Mesh::cube(Colour::WHITE, None)],
    ///     ModelTransform::new(Vec3::ZERO, EulerAngles::ZERO, Vec3::ONE),
    /// );
    ///
    /// model.calculate_vertex_normals();
    /// assert!(model.meshes[0].vertices.iter().all(|v| (v.normal.length() - 1.0).abs() < 1e-5));
    /// ```
    pub fn calculate_vertex_normals(&mut self) {
        for mesh in &mut self.meshes {
            mesh.calculate_vertex_normals();
        }
    }
}

/// Where a model is in the world: its position, rotation, and scale.
///
/// The model matrix scales first, then rotates, then translates. The rotation is
/// [`EulerAngles`] about the world axes.
///
/// # Examples
///
/// ```
/// use cpu_rasteriser::prelude::*;
/// use engine::prelude::*;
///
/// // Doubled in size, turned a quarter turn about y, then moved 10 units along x.
/// let transform = ModelTransform::new(
///     Vec3::new(10.0, 0.0, 0.0),
///     EulerAngles {
///         y: Angle::from_degrees(90.0),
///         ..EulerAngles::ZERO
///     },
///     Vec3::new(2.0, 2.0, 2.0),
/// );
///
/// let world = transform.model_matrix() * Vec3::new(1.0, 0.0, 0.0).to_point4();
/// assert!((world.xyz() - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-5);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelTransform {
    /// The translation, in world units.
    pub position: Vec3,
    /// The rotation about the world's x, y, and z axes.
    pub rotation: EulerAngles,
    /// The scale factor along each of the model's axes.
    pub scale: Vec3,
}
impl ModelTransform {
    /// Creates a transform from a position, a rotation, and a scale.
    ///
    /// `ModelTransform::new(Vec3::ZERO, EulerAngles::ZERO, Vec3::ONE)` is the identity.
    ///
    /// # Examples
    ///
    /// See [`ModelTransform`].
    pub fn new(position: Vec3, rotation: EulerAngles, scale: Vec3) -> Self {
        Self {
            position,
            rotation,
            scale,
        }
    }

    /// Returns the model matrix, which takes model space to world space: translation × rotation
    /// × scale.
    ///
    /// # Examples
    ///
    /// See [`ModelTransform`].
    pub fn model_matrix(&self) -> Mat4 {
        let translation_matrix = Mat4::translation_vec(self.position);
        let rotation_matrix = Mat4::rotate_euler(self.rotation);
        let scale_matrix = Mat4::scaling_vec(self.scale);

        translation_matrix * rotation_matrix * scale_matrix
    }
}

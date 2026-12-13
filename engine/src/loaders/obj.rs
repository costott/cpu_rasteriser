//! Loading Wavefront OBJ models.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use cpu_rasteriser::prelude::*;

use crate::loaders::mtl::load_mtl;
use crate::loaders::values::{ValuesError, parse_floats};
use crate::prelude::*;

/// Loads a model from a Wavefront OBJ file, with the material libraries it names.
///
/// The file is read as statements, one per line, of whitespace-separated values:
///
/// - `v x y z`, `vt u v`, and `vn x y z` define positions, texture coordinates, and normals.
///   Values after the ones listed are ignored.
/// - `f` defines a face from three or more vertices, each written `v/vt/vn`: indices, counting
///   from 1, into the attributes defined so far. Faces with more than three vertices are split
///   into a fan of triangles from the first vertex, which is correct for convex faces.
/// - `o` and `g` start a new mesh.
/// - `mtllib path...` loads one or more material libraries with [`load_mtl`]. Each path is a
///   single value, relative to the OBJ file's directory. Where a material name is defined more
///   than once, the first definition is used, taking the libraries in the order they are named.
/// - `usemtl name` starts a new mesh, and gives the faces that follow the named material, from a
///   library named by an earlier `mtllib`, until the next `usemtl`, whatever `o` and `g`
///   statements come between.
/// - Lines whose first value is `#` are comments.
///
/// Other statements, including smoothing groups (`s`) and lines (`l`), are skipped with a
/// warning on standard error. A `usemtl` naming a material no library defines warns too, and
/// the faces that follow it have no material.
///
/// Each mesh stores a vertex once per distinct `v/vt/vn` combination, and every vertex is
/// white. Meshes given the same material share it, and a material no face uses isn't part of
/// the model. The model's transform is the identity.
///
/// # Errors
///
/// Returns, for the first problem in the file:
///
/// - [`ObjError::Io`] if the file can't be read, or isn't valid UTF-8.
/// - [`ObjError::MissingValues`] if a `v` or `vn` statement has fewer than three values, a `vt`
///   fewer than two, an `f` fewer than three vertices, or an `mtllib` or `usemtl` no name.
/// - [`ObjError::InvalidNumber`] if a `v`, `vt`, or `vn` value isn't a number.
/// - [`ObjError::InvalidFaceVertex`] if a face vertex doesn't start with three `/`-separated
///   non-negative integers. Negative (relative) indices and the short forms `v`, `v/vt`, and
///   `v//vn` aren't supported.
/// - [`ObjError::IndexOutOfBounds`] if a face index is 0 or greater than the number of
///   attributes of its kind defined before the face.
/// - [`ObjError::MaterialLibrary`] if [`load_mtl`] fails for a library an `mtllib` statement
///   names. The error holds the library's path.
///
/// # Examples
///
/// The cube in the workspace's `assets` directory has one face per material:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use engine::prelude::*;
///
/// let model = load_obj("../assets/cube/cube.obj")?;
///
/// assert_eq!(model.meshes.len(), 6);
/// let first = &model.meshes[0];
/// assert_eq!(first.material.as_ref().expect("the face has a material").name, "Red");
/// // A square face, as two triangles.
/// assert_eq!((first.vertices.len(), first.indices.len()), (4, 6));
/// # Ok(())
/// # }
/// ```
///
/// A missing file is an [`ObjError::Io`]:
///
/// ```
/// use engine::prelude::*;
///
/// let error = load_obj("missing.obj").unwrap_err();
/// assert!(matches!(error, ObjError::Io { .. }));
/// ```
pub fn load_obj(file_path: impl AsRef<std::path::Path>) -> Result<Model<ObjVertex>, ObjError> {
    let obj_data = std::fs::read_to_string(&file_path).map_err(|source| ObjError::Io {
        path: file_path.as_ref().to_path_buf(),
        source,
    })?;

    let mut positions: Vec<Vec3> = Vec::new();
    let mut texcoords: Vec<Vec2> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut materials: HashMap<String, Arc<Material>> = HashMap::new();

    let mut obj_meshes: Vec<ObjMesh> = Vec::new();
    let mut current_mesh = ObjMesh::empty();

    for (line_index, line) in obj_data.lines().enumerate() {
        let line_number = line_index + 1;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }

        let values_error = |error| ObjError::from_values(error, line_number, parts[0]);
        let missing_values = || ObjError::MissingValues {
            line: line_number,
            keyword: parts[0].to_owned(),
        };

        match parts[0] {
            "#" => {
                // Comment line, ignore
            }
            "v" => {
                let [x, y, z] = parse_floats(&parts).map_err(values_error)?;
                positions.push(Vec3::new(x, y, z));
            }
            "vn" => {
                let [x, y, z] = parse_floats(&parts).map_err(values_error)?;
                normals.push(Vec3::new(x, y, z));
            }
            "vt" => {
                let [u, v] = parse_floats(&parts).map_err(values_error)?;
                texcoords.push(Vec2::new(u, v));
            }
            "f" => {
                if parts.len() < 4 {
                    return Err(missing_values());
                }

                let mut face_indices = Vec::new();

                for part in &parts[1..] {
                    let invalid_face_vertex = || ObjError::InvalidFaceVertex {
                        line: line_number,
                        value: (*part).to_owned(),
                    };

                    let mut indices = part.split('/').map(|index| index.parse::<u32>());
                    let mut next_index = || {
                        indices
                            .next()
                            .and_then(Result::ok)
                            .ok_or_else(invalid_face_vertex)
                    };
                    let position_index = next_index()?;
                    let texcoord_index = next_index()?;
                    let normal_index = next_index()?;

                    let vertex_key = (position_index, texcoord_index, normal_index);

                    let vertex_index = if let Some(&index) =
                        current_mesh.vertex_map.get(&vertex_key)
                    {
                        index
                    } else {
                        let out_of_bounds = |attribute, index| ObjError::IndexOutOfBounds {
                            line: line_number,
                            attribute,
                            index,
                        };

                        let position = one_based(&positions, position_index)
                            .ok_or_else(|| out_of_bounds(ObjAttribute::Position, position_index))?;
                        let normal = one_based(&normals, normal_index)
                            .ok_or_else(|| out_of_bounds(ObjAttribute::Normal, normal_index))?;
                        let texcoord = one_based(&texcoords, texcoord_index).ok_or_else(|| {
                            out_of_bounds(ObjAttribute::TextureCoordinate, texcoord_index)
                        })?;

                        let vertex = ObjVertex::new(*position, Colour::WHITE, *normal, *texcoord);
                        current_mesh.vertices.push(vertex);

                        let new_index = (current_mesh.vertices.len() - 1) as u32;
                        current_mesh.vertex_map.insert(vertex_key, new_index);

                        new_index
                    };
                    face_indices.push(vertex_index);
                }

                // Triangulate the face using a triangle fan
                for i in 1..(face_indices.len() - 1) {
                    current_mesh.indices.push(face_indices[0]);
                    current_mesh.indices.push(face_indices[i]);
                    current_mesh.indices.push(face_indices[i + 1]);
                }
            }
            "o" | "g" => {
                // Object / Group
                finish_current_mesh(&mut current_mesh, &mut obj_meshes);
            }
            "mtllib" => {
                if parts.len() < 2 {
                    return Err(missing_values());
                }
                for &library in &parts[1..] {
                    let library_path = match file_path.as_ref().parent() {
                        Some(parent) => parent.join(library),
                        None => PathBuf::from(library),
                    };
                    let library =
                        load_mtl(&library_path).map_err(|source| ObjError::MaterialLibrary {
                            line: line_number,
                            path: library_path,
                            source: Box::new(source),
                        })?;

                    for material in library {
                        materials
                            .entry(material.name.clone())
                            .or_insert_with(|| Arc::new(material));
                    }
                }
            }
            "usemtl" => {
                let Some(&material_name) = parts.get(1) else {
                    return Err(missing_values());
                };

                finish_current_mesh(&mut current_mesh, &mut obj_meshes);

                current_mesh.material = materials.get(material_name).cloned();
                if current_mesh.material.is_none() {
                    eprintln!("Warning: Material '{}' not found", material_name);
                }
            }
            _ => {
                // Ignore other lines for now
                eprintln!("Warning: Ignoring unsupported line in OBJ file: {}", line);
            }
        }
    }

    finish_current_mesh(&mut current_mesh, &mut obj_meshes);

    let meshes = obj_meshes
        .into_iter()
        .map(|obj_mesh| Mesh::new(obj_mesh.vertices, obj_mesh.indices, obj_mesh.material))
        .collect();

    let transform = ModelTransform::new(Vec3::ZERO, EulerAngles::ZERO, Vec3::ONE);
    Ok(Model::new(meshes, transform))
}

/// Looks up an OBJ index, which counts from 1.
fn one_based<T>(values: &[T], index: u32) -> Option<&T> {
    values.get(index.checked_sub(1)? as usize)
}

fn finish_current_mesh(current_mesh: &mut ObjMesh, obj_meshes: &mut Vec<ObjMesh>) {
    if !current_mesh.vertices.is_empty() || !current_mesh.indices.is_empty() {
        let next_mesh = ObjMesh {
            material: current_mesh.material.clone(),
            ..ObjMesh::empty()
        };
        obj_meshes.push(std::mem::replace(current_mesh, next_mesh));
    }
}

struct ObjMesh {
    vertices: Vec<ObjVertex>,
    indices: Vec<u32>,
    material: Option<Arc<Material>>,

    vertex_map: HashMap<(u32, u32, u32), u32>, // (position_index, texcoord_index, normal_index) -> vertex_index
}
impl ObjMesh {
    fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            material: None,
            vertex_map: HashMap::new(),
        }
    }
}

/// The vertex attribute an OBJ face index refers to.
///
/// Its [`Display`](std::fmt::Display) form is the attribute's name in lower case: `position`,
/// `texture coordinate`, or `normal`.
///
/// # Examples
///
/// ```
/// use engine::prelude::*;
///
/// assert_eq!(ObjAttribute::TextureCoordinate.to_string(), "texture coordinate");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ObjAttribute {
    /// A vertex position, defined by `v`.
    Position,
    /// A texture coordinate, defined by `vt`.
    TextureCoordinate,
    /// A vertex normal, defined by `vn`.
    Normal,
}
impl std::fmt::Display for ObjAttribute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ObjAttribute::Position => "position",
            ObjAttribute::TextureCoordinate => "texture coordinate",
            ObjAttribute::Normal => "normal",
        })
    }
}

/// An error loading an OBJ file with [`load_obj`].
///
/// Line numbers count from 1. [`load_obj`] lists when each variant occurs.
///
/// Its [`Display`](std::fmt::Display) form is a one-line message that starts with the line
/// number, where there is one, and doesn't include the cause, such as
/// `line 12: position index 9 is out of bounds`. The cause is the
/// [`source`](std::error::Error::source): the [`std::io::Error`] for [`ObjError::Io`], the
/// [`std::num::ParseFloatError`] for [`ObjError::InvalidNumber`], and the [`MtlError`] for
/// [`ObjError::MaterialLibrary`]. The other variants have no source.
///
/// # Examples
///
/// Report the whole chain of causes:
///
/// ```
/// use std::error::Error;
///
/// use engine::prelude::*;
///
/// # let dir = tempfile::tempdir().unwrap();
/// # let path = dir.path().join("model.obj");
/// # std::fs::write(&path, "mtllib missing.mtl\n").unwrap();
/// // `model.obj` holds `mtllib missing.mtl`, and there is no `missing.mtl`.
/// let error = load_obj(&path).unwrap_err();
///
/// let mut message = error.to_string();
/// let mut source = error.source();
/// while let Some(cause) = source {
///     message += &format!(": {cause}");
///     source = cause.source();
/// }
/// assert!(message.starts_with("line 1: failed to load the material library `"));
/// assert!(message.contains("missing.mtl`: failed to read"));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ObjError {
    /// The file couldn't be read.
    #[error("failed to read `{}`", path.display())]
    Io {
        /// The path that was read.
        path: PathBuf,
        /// Why it couldn't be read.
        #[source]
        source: std::io::Error,
    },
    /// A statement has fewer values than its keyword requires.
    #[error("line {line}: `{keyword}` statement has too few values")]
    MissingValues {
        /// The statement's line.
        line: usize,
        /// The statement's keyword.
        keyword: String,
    },
    /// A value that should be a number isn't one.
    #[error("line {line}: invalid number `{value}`")]
    InvalidNumber {
        /// The statement's line.
        line: usize,
        /// The value as written.
        value: String,
        /// Why it isn't a number.
        #[source]
        source: std::num::ParseFloatError,
    },
    /// A face vertex isn't of the form `position/texture coordinate/normal`, with each index a
    /// non-negative integer.
    #[error("line {line}: invalid face vertex `{value}`")]
    InvalidFaceVertex {
        /// The face statement's line.
        line: usize,
        /// The face vertex as written.
        value: String,
    },
    /// A face index refers to an attribute the file hasn't defined.
    #[error("line {line}: {attribute} index {index} is out of bounds")]
    IndexOutOfBounds {
        /// The face statement's line.
        line: usize,
        /// The attribute the index refers to.
        attribute: ObjAttribute,
        /// The index as written, counting from 1.
        index: u32,
    },
    /// A material library named by an `mtllib` statement couldn't be loaded.
    #[error("line {line}: failed to load the material library `{}`", path.display())]
    MaterialLibrary {
        /// The `mtllib` statement's line.
        line: usize,
        /// The library's path: the name the statement gives, joined to the OBJ file's directory.
        path: PathBuf,
        /// Why the library couldn't be loaded.
        #[source]
        source: Box<MtlError>,
    },
}
impl ObjError {
    fn from_values(error: ValuesError, line: usize, keyword: &str) -> Self {
        match error {
            ValuesError::Missing => ObjError::MissingValues {
                line,
                keyword: keyword.to_owned(),
            },
            ValuesError::InvalidNumber { value, source } => ObjError::InvalidNumber {
                line,
                value,
                source,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    /// Positions, a texture coordinate, and a normal for [`TRIANGLE`].
    const ATTRIBUTES: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n";
    const TRIANGLE: &str = "f 1/1/1 2/1/1 3/1/1\n";

    /// Loads `obj`, with [`ATTRIBUTES`] defined first, beside the given material libraries.
    fn load_with_libraries(obj: &str, libraries: &[(&str, &str)]) -> Model<ObjVertex> {
        let dir = tempfile::tempdir().unwrap();
        for (name, contents) in libraries {
            std::fs::write(dir.path().join(name), contents).unwrap();
        }
        let path = dir.path().join("model.obj");
        std::fs::write(&path, format!("{ATTRIBUTES}{obj}")).unwrap();
        load_obj(&path).unwrap()
    }

    fn material_names(model: &Model<ObjVertex>) -> Vec<Option<&str>> {
        model
            .meshes
            .iter()
            .map(|mesh| {
                mesh.material
                    .as_ref()
                    .map(|material| material.name.as_str())
            })
            .collect()
    }

    fn load_error(contents: &str) -> ObjError {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.obj");
        std::fs::write(&path, contents).unwrap();
        load_obj(&path).unwrap_err()
    }

    #[test]
    fn faces_split_into_triangles_sharing_vertices_with_the_same_indices() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.obj");
        std::fs::write(
            &path,
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 1\nvn 0 0 1\n\
             f 1/1/1 2/1/1 3/2/1 4/2/1\nf 1/1/1 3/1/1 4/2/1\n",
        )
        .unwrap();

        let model = load_obj(&path).unwrap();

        let [mesh] = model.meshes.as_slice() else {
            panic!("expected one mesh, got {}", model.meshes.len());
        };
        assert_eq!(mesh.indices, [0, 1, 2, 0, 2, 3, 0, 4, 3]);
        assert!(mesh.material.is_none());
        let attributes: Vec<_> = mesh
            .vertices
            .iter()
            .map(|vertex| (vertex.position, vertex.uv, vertex.normal))
            .collect();
        let normal = Vec3::new(0.0, 0.0, 1.0);
        assert_eq!(
            attributes,
            [
                (Vec3::new(0.0, 0.0, 0.0), Vec2::new(0.0, 0.0), normal),
                (Vec3::new(1.0, 0.0, 0.0), Vec2::new(0.0, 0.0), normal),
                (Vec3::new(1.0, 1.0, 0.0), Vec2::new(1.0, 1.0), normal),
                (Vec3::new(0.0, 1.0, 0.0), Vec2::new(1.0, 1.0), normal),
                (Vec3::new(1.0, 1.0, 0.0), Vec2::new(0.0, 0.0), normal),
            ]
        );
    }

    #[test]
    fn usemtl_starts_a_mesh_using_the_named_material_from_the_library() {
        let model = load_with_libraries(
            &format!("mtllib materials.mtl\nusemtl blue\n{TRIANGLE}usemtl red\n{TRIANGLE}"),
            &[(
                "materials.mtl",
                "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n",
            )],
        );

        assert_eq!(material_names(&model), [Some("blue"), Some("red")]);
        assert!(model.meshes.iter().all(|mesh| mesh.indices == [0, 1, 2]));
    }

    #[test]
    fn usemtl_finds_materials_in_every_named_library_preferring_the_first_named() {
        let model = load_with_libraries(
            &format!(
                "mtllib a.mtl b.mtl\nusemtl red\n{TRIANGLE}mtllib c.mtl\n\
                 usemtl green\n{TRIANGLE}usemtl blue\n{TRIANGLE}"
            ),
            &[
                ("a.mtl", "newmtl red\nKd 1 0 0\n"),
                ("b.mtl", "newmtl red\nKd 0 0 0\nnewmtl green\nKd 0 1 0\n"),
                ("c.mtl", "newmtl green\nKd 0 0 0\nnewmtl blue\nKd 0 0 1\n"),
            ],
        );

        let diffuse: Vec<_> = model
            .meshes
            .iter()
            .map(|mesh| mesh.material.as_ref().map(|material| material.diffuse))
            .collect();
        assert_eq!(
            diffuse,
            [Some(Colour::RED), Some(Colour::GREEN), Some(Colour::BLUE)]
        );
    }

    #[test]
    fn material_stays_in_force_across_object_and_group_statements() {
        let model = load_with_libraries(
            &format!(
                "mtllib materials.mtl\nusemtl red\n{TRIANGLE}g second\n{TRIANGLE}\
                 o third\n{TRIANGLE}"
            ),
            &[("materials.mtl", "newmtl red\n")],
        );

        assert_eq!(material_names(&model), [Some("red"); 3]);
    }

    #[test]
    fn meshes_given_the_same_material_share_it() {
        let model = load_with_libraries(
            &format!(
                "mtllib materials.mtl\nusemtl red\n{TRIANGLE}g second\n{TRIANGLE}\
                 usemtl red\n{TRIANGLE}"
            ),
            &[("materials.mtl", "newmtl red\n")],
        );

        let [first, second, third] =
            [0, 1, 2].map(|mesh| model.meshes[mesh].material.as_ref().unwrap());
        assert!(Arc::ptr_eq(first, second) && Arc::ptr_eq(first, third));
    }

    #[test]
    fn usemtl_naming_an_unknown_material_leaves_the_following_faces_without_one() {
        let model = load_with_libraries(
            &format!(
                "mtllib materials.mtl\nusemtl red\n{TRIANGLE}usemtl missing\n{TRIANGLE}\
                 g next\n{TRIANGLE}"
            ),
            &[("materials.mtl", "newmtl red\n")],
        );

        assert_eq!(material_names(&model), [Some("red"), None, None]);
    }

    #[test]
    fn invalid_number_reports_its_line_and_chains_the_parse_error() {
        let error = load_error("v 1 2 3\nv 1 x 3\n");

        assert!(
            matches!(&error, ObjError::InvalidNumber { line: 2, value, .. } if value == "x"),
            "{error:?}"
        );
        assert!(
            error
                .source()
                .is_some_and(|source| source.is::<std::num::ParseFloatError>())
        );
    }

    #[test]
    fn statement_with_too_few_values_reports_its_keyword() {
        let error = load_error("v 1 2 3\nvn 0 1\n");

        assert!(
            matches!(&error, ObjError::MissingValues { line: 2, keyword } if keyword == "vn"),
            "{error:?}"
        );
    }

    #[test]
    fn face_vertex_needs_all_three_indices() {
        let error = load_error("v 0 0 0\nvn 0 0 1\nf 1//1 1//1 1//1\n");

        assert!(
            matches!(&error, ObjError::InvalidFaceVertex { line: 3, value } if value == "1//1"),
            "{error:?}"
        );
    }

    #[test]
    fn face_indices_count_from_one() {
        let error = load_error("v 0 0 0\nvt 0 0\nvn 0 0 1\nf 0/1/1 1/1/1 1/1/1\n");

        assert!(
            matches!(
                error,
                ObjError::IndexOutOfBounds {
                    line: 4,
                    attribute: ObjAttribute::Position,
                    index: 0,
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn failed_material_library_is_named_among_several() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.obj");
        std::fs::write(&path, "mtllib good.mtl bad.mtl\n").unwrap();
        std::fs::write(dir.path().join("good.mtl"), "newmtl a\n").unwrap();
        std::fs::write(dir.path().join("bad.mtl"), "newmtl b\nKd 1 1\n").unwrap();

        let error = load_obj(&path).unwrap_err();

        let ObjError::MaterialLibrary { line, path, source } = &error else {
            panic!("expected a material library error, got {error:?}");
        };
        assert_eq!(*line, 1);
        assert!(path.ends_with("bad.mtl"), "{path:?}");
        assert!(matches!(&**source, MtlError::MissingValues { line: 2, .. }));
    }

    #[test]
    fn failed_material_library_reports_its_line_and_chains_the_cause() {
        let error = load_error("# model\nmtllib missing.mtl\n");

        let ObjError::MaterialLibrary { line, path, source } = &error else {
            panic!("expected a material library error, got {error:?}");
        };
        assert_eq!(*line, 2);
        assert!(path.ends_with("missing.mtl"), "{path:?}");
        assert!(matches!(**source, MtlError::Io { .. }));

        let io_error = error
            .source()
            .and_then(Error::source)
            .and_then(|source| source.downcast_ref::<std::io::Error>())
            .expect("the chain ends in the I/O error");
        assert_eq!(io_error.kind(), std::io::ErrorKind::NotFound);
    }
}

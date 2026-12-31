use super::super::{
    traits::InferenceEngine,
    types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse},
};
use crate::types::{MeshGenerationParameters, MeshGenerationResponse, Usage};
use anyhow::{Context, Result, ensure};
use ndarray::{Array2, Array3, Axis};
use ndarray_npy::NpzReader;
use sha2::{Digest, Sha256};
use std::{
    fmt::Write as _,
    fs::File,
    io::{Cursor, Read, Write as _},
    path::Path,
};

pub(crate) const MODEL_ID: &str = "gnm-head-v3";
pub(crate) const CAPABILITY: &str = "Mesh Generation";
pub(crate) const TASK: &str = "parameters-to-mesh";
const IDENTITY_COUNT: usize = 253;
const EXPRESSION_COUNT: usize = 383;
const VERTEX_COUNT: usize = 17_821;
const TRIANGLE_COUNT: usize = 35_324;
const AXES: usize = 3;

pub(crate) fn validate(parameters: &MeshGenerationParameters) -> Result<()> {
    for (label, coefficients, count) in [
        ("identity", &parameters.identity, IDENTITY_COUNT),
        ("expression", &parameters.expression, EXPRESSION_COUNT),
    ] {
        ensure!(
            coefficients.as_ref().is_none_or(
                |values| values.len() == count && values.iter().all(|value| value.is_finite())
            ),
            "Expected {count} finite {label} coefficients"
        );
    }
    Ok(())
}

pub(crate) struct GnmEngine {
    id: String,
    vertices: Array2<f32>,
    triangles: Array2<i32>,
    identity: Array3<f32>,
    expression: Array3<f32>,
}

impl GnmEngine {
    pub(crate) fn new(id: String, model: &Path, ram_budget: u64) -> Result<Self> {
        let entry = crate::model_registry::bundled_listing()?
            .into_iter()
            .find(|entry| entry.id == MODEL_ID)
            .context("Missing bundled GNM model")?;
        let reviewed = entry
            .versions
            .get(&entry.latest)
            .and_then(|version| version.files.first())
            .context("Missing bundled GNM artifact")?;
        let decoded_bytes = ((1 + IDENTITY_COUNT + EXPRESSION_COUNT)
            * VERTEX_COUNT
            * AXES
            * std::mem::size_of::<f32>()
            + TRIANGLE_COUNT * AXES * std::mem::size_of::<i32>())
            as u64;
        ensure!(
            reviewed.size_bytes + decoded_bytes <= ram_budget,
            "GNM weights exceed the configured RAM budget"
        );
        let mut weights = Vec::new();
        File::open(model)
            .with_context(|| format!("Could not open {}", model.display()))?
            .take(reviewed.size_bytes + 1)
            .read_to_end(&mut weights)?;
        ensure!(
            weights.len() as u64 == reviewed.size_bytes
                && hex::encode(Sha256::digest(&weights)) == reviewed.sha256,
            "Expected Google's reviewed GNM Head v3.0 weights"
        );
        let mut archive = NpzReader::new(Cursor::new(weights))?;
        let engine = Self {
            id,
            vertices: archive.by_name("template_vertex_positions")?,
            triangles: archive.by_name("triangles")?,
            identity: archive.by_name("vertex_identity_basis")?,
            expression: archive.by_name("expression_basis")?,
        };
        ensure!(
            engine.vertices.dim() == (VERTEX_COUNT, AXES)
                && engine.triangles.dim() == (TRIANGLE_COUNT, AXES)
                && engine.identity.dim() == (IDENTITY_COUNT, VERTEX_COUNT, AXES)
                && engine.expression.dim() == (EXPRESSION_COUNT, VERTEX_COUNT, AXES),
            "Unexpected tensor dimensions in GNM artifact"
        );
        Ok(engine)
    }

    fn generate(&self, parameters: &MeshGenerationParameters) -> Result<String> {
        validate(parameters)?;
        let mut vertices = self.vertices.clone();
        if let Some(coefficients) = &parameters.identity {
            apply_basis(&mut vertices, &self.identity, coefficients, "identity")?;
        }
        if let Some(coefficients) = &parameters.expression {
            apply_basis(&mut vertices, &self.expression, coefficients, "expression")?;
        }
        wavefront_obj(&vertices, &self.triangles)
    }
}

impl InferenceEngine for GnmEngine {
    fn id(&self) -> &str {
        &self.id
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> std::result::Result<InferenceOutput, Box<dyn std::error::Error>> {
        let InferenceTaskRequest::MeshGeneration { parameters } = task else {
            return Err("GNM only supports mesh generation".into());
        };
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Mesh(MeshGenerationResponse {
                model: self.id.clone(),
                obj: self.generate(parameters)?,
            }),
            usage: Usage::default(),
        })
    }
}

pub fn export(model: &Path, parameters: Option<&Path>, output: &Path) -> Result<()> {
    let parameters = match parameters {
        Some(path) => serde_json::from_reader(File::open(path)?)
            .with_context(|| format!("Invalid parameters in {}", path.display()))?,
        None => MeshGenerationParameters::default(),
    };
    let ram_budget =
        super::super::budget::calculate_ram_budget(&crate::config::ServerConfig::default());
    let obj = GnmEngine::new(MODEL_ID.to_owned(), model, ram_budget)?.generate(&parameters)?;
    File::create_new(output)
        .with_context(|| format!("Could not create {}", output.display()))?
        .write_all(obj.as_bytes())?;
    Ok(())
}

fn apply_basis(
    vertices: &mut Array2<f32>,
    basis: &Array3<f32>,
    coefficients: &[f32],
    label: &str,
) -> Result<()> {
    let (count, rows, columns) = basis.dim();
    ensure!((rows, columns) == vertices.dim(), "Invalid {label} basis");
    ensure!(
        coefficients.len() == count && coefficients.iter().all(|value| value.is_finite()),
        "Expected {count} finite {label} coefficients"
    );
    for (mode, &coefficient) in basis.axis_iter(Axis(0)).zip(coefficients) {
        if coefficient != 0.0 {
            vertices.scaled_add(coefficient, &mode);
        }
    }
    Ok(())
}

fn wavefront_obj(vertices: &Array2<f32>, triangles: &Array2<i32>) -> Result<String> {
    ensure!(
        vertices.ncols() == 3 && triangles.ncols() == 3,
        "Expected a triangle mesh"
    );
    let mut obj = String::new();
    for point in vertices.rows() {
        ensure!(
            point.iter().all(|value| value.is_finite()),
            "Non-finite mesh vertex"
        );
        writeln!(obj, "v {} {} {}", point[0], point[1], point[2])?;
    }
    for triangle in triangles.rows() {
        ensure!(
            triangle
                .iter()
                .all(|&index| index >= 0 && (index as usize) < vertices.nrows()),
            "Triangle index is outside the vertex array"
        );
        // NPZ indices are zero-based. Wavefront OBJ uses one-based indices.
        writeln!(
            obj,
            "f {} {} {}",
            i64::from(triangle[0]) + 1,
            i64::from(triangle[1]) + 1,
            i64::from(triangle[2]) + 1
        )?;
    }
    Ok(obj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn applies_a_basis_and_exports_one_based_faces() {
        let mut vertices = array![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let mode = array![[[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]]];
        assert!(apply_basis(&mut vertices, &mode, &[1., 0.], "identity").is_err());
        apply_basis(&mut vertices, &mode, &[2.], "identity").unwrap();
        assert_eq!(
            wavefront_obj(&vertices, &array![[0, 1, 2]]).unwrap(),
            "v 0 0 2\nv 1 0 2\nv 0 1 2\nf 1 2 3\n"
        );
        assert!(wavefront_obj(&vertices, &array![[0, 1, 3]]).is_err());
    }
}

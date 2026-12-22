//! One program for all surface graphs. Its descriptor points at a word stream,
//! followed by a directory of offsets relative to the same material base.
use std::fmt::Write;
use vork_scene::v2::{OPENPBR, OpenPbrKind};

pub const BINDINGS: &str = r#"
static uint vork_surface_descriptors;
uint graph_word(uint index) { return vork_input_word(vork_surface_descriptors+index); }
uint graph_resource(uint index) { return graph_word(graph_word(0)+index); }
Image graph_texture(uint index) { return vork_image_input(vork_surface_descriptors,graph_resource(index)); }
Attribute<float4> graph_attribute(uint index) {
    return vork_attribute_handle<float4>(vork_surface_descriptors+graph_resource(index));
}
"#;

pub fn source() -> String {
    let mut setters = String::new();
    for (i, p) in OPENPBR.iter().enumerate() {
        if !p.closure {
            continue;
        }
        let value = match p.kind {
            OpenPbrKind::Bool => "v.x!=0.",
            OpenPbrKind::Float => "v.x",
            OpenPbrKind::Vector3 | OpenPbrKind::Color3 => "v.xyz",
        };
        writeln!(setters, "case {i}: c.{}={value}; break;", p.name).unwrap();
    }
    let cutoff = OPENPBR
        .iter()
        .position(|p| p.name == "alpha_cutoff")
        .unwrap();
    include_str!("material_graph.slang")
        .replace("/*FIELDS*/", &setters)
        .replace("CUTOFF_FIELD", &format!("{cutoff}u"))
}

#[test]
fn evaluator_preserves_two_closures_and_transport_effects() {
    let compiler = crate::Compiler::discover().with_surface_bindings(BINDINGS);
    let abi = crate::Abi::openpbr(0);
    let source = source();
    let path = std::path::Path::new("graph.slang");
    let program = compiler
        .compile_surface(&abi, &source, path, "graph")
        .unwrap();
    let caps = program.capabilities;
    assert!(
        caps.dependencies.surface_differentials
            && caps.dependencies.attributes
            && caps.dependencies.images
    );
    assert_eq!(caps.blend_lobes, Some(2));
    assert!(caps.opacity && caps.transmission && caps.emission && caps.spatial_subsurface);
}

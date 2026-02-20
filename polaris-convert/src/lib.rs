pub mod polraw;
pub mod render;
pub mod export;

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    "polaris-convert 0.1.0".into()
}

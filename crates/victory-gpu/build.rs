//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything, and compiles the amplification stage
//! of mesh pipelines (`src/amplify.hlsl`) into `$OUT_DIR/amplify.dxil`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// `VICTORY_PC_DXC`, else the newest Windows SDK's x64 `dxc.exe` (which signs
/// what it compiles with the `dxil.dll` beside it)
/// (provenance: Biskwit/VIctory-reloaded 8dc9413a8, Biskwit, GPL-3.0-or-later).
fn dxc() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("VICTORY_PC_DXC") {
        return Some(PathBuf::from(path));
    }
    let kits = PathBuf::from(std::env::var_os("ProgramFiles(x86)")?).join(r"Windows Kits\10\bin");
    let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join(r"x64\dxc.exe")))
        .filter(|dxc| dxc.exists())
        .collect();
    found.sort();
    found.pop()
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    let source = crates.join("victory-shader/src");
    println!("cargo:rerun-if-changed={}", source.display());
    let mut translator = Vec::new();
    files(&source, &mut translator);
    // Files of tests only (`emit/*_tests.rs` or `*_tests/`, declared under `#[cfg(test)]`)
    // cannot change a translation: an edit to one of them must not send every
    // run back to translate the title's shaders anew.
    translator.retain(|path| {
        !path
            .file_stem()
            .is_some_and(|stem| stem == "tests" || stem.to_string_lossy().ends_with("_tests"))
            && !path
                .components()
                .any(|c| c.as_os_str().to_string_lossy().ends_with("_tests"))
    });
    all.extend(translator);
    all.sort();
    let mut hash = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let bytes: Vec<u8> = std::fs::read(path).unwrap_or_default().into_iter().filter(|&b| b != 13).collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-env=VICTORY_TRANSLATOR={}", hash.finalize().to_hex());

    // Compile `src/amplify.hlsl` into `$OUT_DIR/amplify.dxil` so nothing
    // compiled is stored in git (docs/asset-policy.md;
    // provenance: Biskwit/VIctory-reloaded 8dc9413a8, Biskwit, GPL-3.0-or-later).
    let amplify = here.join("src/amplify.hlsl");
    println!("cargo:rerun-if-changed={}", amplify.display());
    println!("cargo:rerun-if-env-changed=VICTORY_PC_DXC");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR")).join("amplify.dxil");
    let built = dxc().is_some_and(|dxc| {
        Command::new(dxc)
            .args(["-nologo", "-T", "as_6_5", "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&amplify)
            .status()
            .is_ok_and(|s| s.success())
    });
    if !built {
        println!(
            "cargo:warning=no Windows SDK dxc.exe (or VICTORY_PC_DXC): mesh pipelines are built without the amplification stage"
        );
        std::fs::write(&out, []).expect("the build's output is writable");
    }
}

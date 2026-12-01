use std::path::Path;

fn main() {
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_rdna(false);
    let dir = Path::new(r"E:\victory-perf\tmp\hot_shaders");
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("bin") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let prog = victory_shader::emit::translate(&bytes).unwrap();
        let out = path.with_extension("dxil");
        std::fs::write(&out, &prog.dxil).unwrap();
        println!(
            "{}: {:?} dxil={}B root_cbvs={:?} root_srvs={:?} root_uavs={:?} samplers={}",
            path.file_name().unwrap().to_string_lossy(),
            prog.stage,
            prog.dxil.len(),
            prog.root_cbvs,
            prog.root_srvs,
            prog.root_uavs,
            prog.samplers.len(),
        );
    }
}

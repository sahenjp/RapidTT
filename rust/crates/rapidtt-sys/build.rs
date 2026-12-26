use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn emit_system_libs() {
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rerun-if-env-changed=CC");
    let cc = env::var_os("CC").unwrap_or_else(|| "cc".into());
    let has_mvec = ["libmvec.so", "libmvec.a"].iter().any(|lib| {
        Command::new(&cc)
            .arg(format!("-print-file-name={lib}"))
            .output()
            .is_ok_and(|out| {
                let path = String::from_utf8_lossy(&out.stdout);
                out.status.success() && path.trim() != *lib && Path::new(path.trim()).is_file()
            })
    });
    if has_mvec {
        println!("cargo:rustc-link-lib=mvec");
    }
    println!("cargo:rustc-link-lib=pthread");
}

fn main() {
    println!("cargo:rerun-if-env-changed=RAPIDTT_C_LIB_DIR");

    if let Some(lib_dir) = env::var_os("RAPIDTT_C_LIB_DIR") {
        let dir = Path::new(&lib_dir);
        let kind = if !lib_dir.is_empty() && dir.join("librapidtt_c_static.a").is_file() {
            "static=rapidtt_c_static"
        } else if !lib_dir.is_empty() && dir.join("librapidtt_c.so").is_file() {
            "dylib=rapidtt_c"
        } else {
            panic!("RAPIDTT_C_LIB_DIR={lib_dir:?} must contain librapidtt_c_static.a or librapidtt_c.so");
        };
        println!("cargo:rerun-if-changed={}", dir.display());
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib={kind}");
        emit_system_libs();
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .join("../../..")
        .canonicalize()
        .unwrap_or_else(|_| manifest_dir.join("../../.."));
    let csrc_dir = repo_root.join("csrc");
    let asm_dir = repo_root.join("asm");
    println!("cargo:rerun-if-changed={}", csrc_dir.display());
    println!("cargo:rerun-if-changed={}", asm_dir.display());

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let build_dir = out_dir.join("csrc-build");
    fs::create_dir_all(&build_dir).expect("create csrc-build directory");

    let cfg = Command::new("cmake")
        .arg("-S")
        .arg(&csrc_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!(
            "-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE={}",
            build_dir.display()
        ))
        .status()
        .expect("invoke cmake configure");
    if !cfg.success() {
        panic!("cmake configure failed with status {cfg}");
    }

    let mut build_cmd = Command::new("cmake");
    build_cmd.arg("--build").arg(&build_dir).args([
        "--config",
        "Release",
        "--target",
        "rapidtt_c_static",
    ]);
    if let Ok(jobs) = env::var("NUM_JOBS") {
        build_cmd.arg("-j").arg(jobs);
    } else {
        build_cmd.arg("-j");
    }
    let build = build_cmd.status().expect("invoke cmake --build");
    if !build.success() {
        panic!("cmake --build failed with status {build}");
    }

    let archive = build_dir.join("librapidtt_c_static.a");
    assert!(
        archive.is_file(),
        "missing CMake archive {}",
        archive.display()
    );
    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=rapidtt_c_static");
    emit_system_libs();
}

//! D058: compiles vm/cuda/kernels.cu to PTX on Linux when nvcc is available, and embeds it. The PTX
//! targets compute capability 6.1 (Pascal), which the driver also compiles for every later GPU.
//! Without nvcc, or on other platforms, the embedded PTX is empty and the CUDA backend reports
//! itself unavailable. `LANA_NVCC` names the compiler; `LANA_NVCC=` (empty) disables CUDA.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let source = PathBuf::from("../../cuda/kernels.cu");
    println!("cargo:rerun-if-changed={}", source.display());
    println!("cargo:rerun-if-env-changed=LANA_NVCC");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("lana_kernels.ptx");
    let linux = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux");
    let nvcc = std::env::var("LANA_NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let built = linux
        && !nvcc.is_empty()
        && Command::new(&nvcc)
            .args([
                "--ptx",
                "-arch=compute_61",
                "-ftz=true",
                "-prec-div=true",
                "-prec-sqrt=true",
                "-fmad=false",
                "-O3",
                "-o",
            ])
            .arg(&out)
            .arg(&source)
            .status()
            .is_ok_and(|status| status.success());
    if !built {
        if linux && !nvcc.is_empty() {
            println!("cargo:warning=CUDA disabled: {nvcc} did not compile vm/cuda/kernels.cu");
        }
        std::fs::write(&out, b"").expect("write empty PTX");
    }
}

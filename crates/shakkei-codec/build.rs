//! Builds the H.264 shim over the system's libavcodec and, for whoever encodes, libx264.

fn main() {
    let encoder = std::env::var_os("CARGO_FEATURE_H264_ENCODER").is_some();
    println!("cargo:rerun-if-changed=src/h264_shim.c");
    let mut build = cc::Build::new();
    build.file("src/h264_shim.c").opt_level(2);
    if encoder {
        build.define("SHAKKEI_H264_ENCODER", None);
    }
    build.compile("shakkei_h264_shim");
    println!("cargo:rustc-link-lib=avcodec");
    println!("cargo:rustc-link-lib=avutil");
    if encoder {
        println!("cargo:rustc-link-lib=x264");
    }
}

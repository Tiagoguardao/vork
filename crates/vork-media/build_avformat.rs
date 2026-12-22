use std::{fs, path::Path};

// Local builds may use installed headers. Distribution builds supply their pinned tree.
fn mac_ffmpeg(decoder: &mut cc::Build) -> Option<(Vec<std::path::PathBuf>, String)> {
    if let Ok(av) = pkg_config::Config::new().range_version("60".."64")
        .cargo_metadata(false).probe("libavformat")
    {
        let major = av.version.split('.').next().unwrap();
        // Local-only. Distribution builds bypass pkg-config and never embed this prefix.
        if let Ok(dir) = pkg_config::get_variable("libavformat", "libdir") {
            decoder.define("VORK_LOCAL_AV_LIBDIR", Some(format!("{dir:?}").as_str()));
            return Some((av.include_paths, format!("{major}:local-first")));
        }
        return Some((av.include_paths, major.to_owned()));
    }
    for prefix in ["/opt/homebrew/opt/ffmpeg", "/usr/local/opt/ffmpeg"] {
        let prefix = Path::new(prefix);
        let include = prefix.join("include");
        let header = include.join("libavformat/version_major.h");
        // Cargo marks a missing watched file dirty on every build. Watch the
        // nearest existing ancestor so installing the header still triggers
        // detection. Avoid a recursive watch of the whole filesystem.
        let watched = header.ancestors().take_while(|path| path.parent().is_some())
            .find(|path| path.exists()).unwrap_or(&header);
        println!("cargo:rerun-if-changed={}", watched.display());
        let Ok(version) = fs::read_to_string(header) else { continue };
        let major = version.lines().find_map(|line| {
            let mut words = line.split_whitespace();
            (words.next()? == "#define" && words.next()? == "LIBAVFORMAT_VERSION_MAJOR")
                .then(|| words.next()?.parse::<u32>().ok()).flatten()
        });
        if let Some(major) = major.filter(|v| (60..64).contains(v)) {
            return Some((vec![include], major.to_string()));
        }
    }
    None
}
// Both readers must agree on the libav ABI, especially when sharing codec parameters.
pub fn configure(decoder: &mut cc::Build) -> Option<String> {
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => {
            println!("cargo:rerun-if-env-changed=VORK_MAC_DIST_AV_HEADERS");
            if let Some(include) = std::env::var_os("VORK_MAC_DIST_AV_HEADERS") {
                decoder.include(include).define("VORK_DIST_AVFORMAT_MAJOR", "63");
                return Some("63".into());
            }
            let (includes, major) = mac_ffmpeg(decoder)?;
            decoder.includes(includes);
            Some(major)
        }
        Ok("linux") => {
            println!("cargo:rerun-if-env-changed=VORK_LINUX_DIST_AV_HEADERS");
            if let Some(include) = std::env::var_os("VORK_LINUX_DIST_AV_HEADERS") {
                decoder.include(include).define("VORK_DIST_AVFORMAT_MAJOR", "63");
                return Some("63".into());
            }
            let av = pkg_config::Config::new().range_version("60".."61")
                .cargo_metadata(false).probe("libavformat").ok()?;
            decoder.includes(av.include_paths);
            Some("60".into())
        }
        _ => None,
    }
}

//! Helpers shared by the unit tests.

use std::path::{Path, PathBuf};

/// A fresh, empty directory under the workspace's `target/` for a test's files.
pub fn scratch_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-scratch").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The first video file in the folder `VODSTUDIO_TEST_MEDIA` names, or `None` (the test then skips) when it's
/// unset. Test media never lives in the repo.
pub fn test_media() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("VODSTUDIO_TEST_MEDIA") else {
        eprintln!("skipped: set VODSTUDIO_TEST_MEDIA to a folder with a VOD to run this test");
        return None;
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("VODSTUDIO_TEST_MEDIA={}: {e}", Path::new(&dir).display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
            matches!(ext.as_deref(), Some("mp4" | "mkv" | "mov" | "flv" | "webm" | "ts"))
        })
        .collect();
    files.sort();
    let first = files.into_iter().next();
    assert!(first.is_some(), "no video files in VODSTUDIO_TEST_MEDIA={}", Path::new(&dir).display());
    first
}

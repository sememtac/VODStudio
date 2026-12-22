//! Speech models: the official whisper.cpp files with their SHA-256, downloaded on first use into a folder the
//! user picks (`VODSTUDIO_MODELS`, else the OS's local data folder) and verified before they're used.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::cancel::CancelToken;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelFile {
    /// What users type: `small`, `large-v3-turbo-q5_0`, ...
    pub id: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

macro_rules! whisper {
    ($id:literal, $size:literal, $sha:literal) => {
        ModelFile {
            id: $id,
            file: concat!("ggml-", $id, ".bin"),
            url: concat!("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-", $id, ".bin"),
            size: $size,
            sha256: $sha,
        }
    };
}

/// Recognizer models (ggerganov/whisper.cpp on Hugging Face). Smaller is faster; `large-v3-turbo` is the most
/// accurate that stays fast on a GPU.
pub const WHISPER_MODELS: &[ModelFile] = &[
    whisper!("tiny", 77691713, "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21"),
    whisper!("base", 147951465, "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"),
    whisper!("small", 487601967, "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b"),
    whisper!("small-q5_1", 190085487, "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb"),
    whisper!("medium-q5_0", 539212467, "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f"),
    whisper!("large-v3-turbo", 1624555275, "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"),
    whisper!("large-v3-turbo-q5_0", 574041195, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
    whisper!("large-v3-turbo-q8_0", 874188075, "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1"),
];

/// Voice activity detection for whisper.cpp (ggml-org/whisper-vad on Hugging Face): skips silence, which is
/// where recognizers hallucinate. For the VAD step that isn't wired in yet (see `whisper`).
pub const VAD_MODEL: ModelFile = ModelFile {
    id: "silero-v5.1.2",
    file: "ggml-silero-v5.1.2.bin",
    url: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin",
    size: 885098,
    sha256: "29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf",
};

pub fn whisper_model(id: &str) -> Result<&'static ModelFile> {
    WHISPER_MODELS.iter().find(|m| m.id == id).ok_or_else(|| {
        let ids: Vec<&str> = WHISPER_MODELS.iter().map(|m| m.id).collect();
        Error::Tool { tool: "models".into(), message: format!("no speech model {id:?}: use one of {}", ids.join(", ")) }
    })
}

/// `VODSTUDIO_MODELS`, else `<local data folder>/VODStudio/models`.
pub fn models_dir() -> PathBuf {
    match std::env::var_os("VODSTUDIO_MODELS") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("VODStudio").join("models"),
    }
}

/// The model's path in `dir` if it's there and the right size (its hash was checked when it was downloaded).
pub fn installed(dir: &Path, model: &ModelFile) -> Option<PathBuf> {
    let path = dir.join(model.file);
    (std::fs::metadata(&path).ok()?.len() == model.size).then_some(path)
}

/// Deletes the model's file from `dir`; `false` when it wasn't there.
pub fn delete(dir: &Path, model: &ModelFile) -> Result<bool> {
    let path = dir.join(model.file);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(Error::Io { path, source }),
    }
}

/// The model's path in `dir`, downloading it first if needed: streamed to a temporary file, hashed on the way,
/// and moved into place only if size and SHA-256 match. `progress` gets 0-1; `cancel` stops the download.
pub async fn ensure(
    dir: &Path,
    model: &ModelFile,
    progress: &(dyn Fn(f32) + Send + Sync),
    cancel: &CancelToken,
) -> Result<PathBuf> {
    if let Some(path) = installed(dir, model) {
        return Ok(path);
    }
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| Error::Io { path, source }
    };
    std::fs::create_dir_all(dir).map_err(io(dir))?;
    let fail = |message: String| Error::Tool { tool: format!("download {}", model.id), message };
    let partial = dir.join(format!("{}.part", model.file));
    let http = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| fail(e.to_string()))?;
    let mut resp = http.get(model.url).send().await.map_err(|e| fail(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(fail(format!("{} from {}", resp.status(), model.url)));
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(&partial).map_err(io(&partial))?);
    let (mut hasher, mut done) = (Sha256::new(), 0u64);
    while let Some(chunk) = resp.chunk().await.map_err(|e| fail(e.to_string()))? {
        if cancel.is_cancelled() {
            drop(file);
            let _ = std::fs::remove_file(&partial);
            return Err(Error::Cancelled);
        }
        hasher.update(&chunk);
        file.write_all(&chunk).map_err(io(&partial))?;
        done += chunk.len() as u64;
        progress((done as f64 / model.size as f64).min(1.0) as f32);
    }
    file.flush().map_err(io(&partial))?;
    drop(file);
    let digest = format!("{:x}", hasher.finalize());
    if done != model.size || digest != model.sha256 {
        let _ = std::fs::remove_file(&partial);
        return Err(fail(format!(
            "got {done} bytes with SHA-256 {digest}, expected {} bytes with {}",
            model.size, model.sha256
        )));
    }
    let path = dir.join(model.file);
    std::fs::rename(&partial, &path).map_err(io(&path))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;

    use super::*;
    use crate::testutil;

    #[test]
    fn deletes_a_model_file() {
        let dir = testutil::scratch_dir("models_delete");
        let tiny = whisper_model("tiny").unwrap();
        std::fs::write(dir.join(tiny.file), b"x").unwrap();
        assert!(delete(&dir, tiny).unwrap());
        assert!(!delete(&dir, tiny).unwrap() && !dir.join(tiny.file).exists());
    }

    #[test]
    fn catalog_is_consistent() {
        for m in WHISPER_MODELS.iter().chain([&VAD_MODEL]) {
            assert!(m.url.ends_with(m.file) && m.sha256.len() == 64 && m.size > 0, "{m:?}");
            if m.id != VAD_MODEL.id {
                assert!(m.url.starts_with("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"));
            }
        }
        assert_eq!(whisper_model("small").unwrap().file, "ggml-small.bin");
        assert!(whisper_model("huge").unwrap_err().to_string().contains("large-v3-turbo"));
    }

    async fn serve_bytes(body: &'static [u8]) -> String {
        let app = axum::Router::new().fallback(move || async move { (StatusCode::OK, body) });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}/m.bin")
    }

    fn leak(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    #[tokio::test]
    async fn downloads_verify_the_hash() {
        let body: &'static [u8] = b"pretend this is a model";
        let url = leak(serve_bytes(body).await);
        let dir = testutil::scratch_dir("models");
        let sha = leak(format!("{:x}", Sha256::digest(body)));
        let good = ModelFile { id: "t", file: "t.bin", url, size: body.len() as u64, sha256: sha };
        let path = ensure(&dir, &good, &|_| (), &CancelToken::new()).await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert_eq!(installed(&dir, &good), Some(path));

        let bad = ModelFile { file: "bad.bin", sha256: "00", ..good };
        let err = ensure(&dir, &bad, &|_| (), &CancelToken::new()).await.unwrap_err();
        assert!(err.to_string().contains("SHA-256"), "{err}");
        assert!(!dir.join("bad.bin").exists() && !dir.join("bad.bin.part").exists());
    }
}

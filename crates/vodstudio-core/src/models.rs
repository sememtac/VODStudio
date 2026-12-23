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

/// Recognizer models: every official whisper.cpp file (ggerganov/whisper.cpp on Hugging Face), family by family, each
/// plain, quantized, and (up to medium) English only. Smaller is faster; `large-v3-turbo` is the most accurate that
/// stays fast on a GPU.
pub const WHISPER_MODELS: &[ModelFile] = &[
    whisper!("tiny", 77691713, "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21"),
    whisper!("tiny-q8_0", 43537433, "c2085835d3f50733e2ff6e4b41ae8a2b8d8110461e18821b09a15c40c42d1cca"),
    whisper!("tiny-q5_1", 32152673, "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7"),
    whisper!("tiny.en", 77704715, "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f"),
    whisper!("tiny.en-q8_0", 43550795, "5bc2b3860aa151a4c6e7bb095e1fcce7cf12c7b020ca08dcec0c6d018bb7dd94"),
    whisper!("tiny.en-q5_1", 32166155, "c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b"),
    whisper!("base", 147951465, "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"),
    whisper!("base-q8_0", 81768585, "c577b9a86e7e048a0b7eada054f4dd79a56bbfa911fbdacf900ac5b567cbb7d9"),
    whisper!("base-q5_1", 59707625, "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"),
    whisper!("base.en", 147964211, "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002"),
    whisper!("base.en-q8_0", 81781811, "a4d4a0768075e13cfd7e19df3ae2dbc4a68d37d36a7dad45e8410c9a34f8c87e"),
    whisper!("base.en-q5_1", 59721011, "4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f"),
    whisper!("small", 487601967, "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b"),
    whisper!("small-q8_0", 264464607, "49c8fb02b65e6049d5fa6c04f81f53b867b5ec9540406812c643f177317f779f"),
    whisper!("small-q5_1", 190085487, "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb"),
    whisper!("small.en", 487614201, "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d"),
    whisper!("small.en-q8_0", 264477561, "67a179f608ea6114bd3fdb9060e762b588a3fb3bd00c4387971be4d177958067"),
    whisper!("small.en-q5_1", 190098681, "bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30"),
    whisper!("medium", 1533763059, "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208"),
    whisper!("medium-q8_0", 823369779, "42a1ffcbe4167d224232443396968db4d02d4e8e87e213d3ee2e03095dea6502"),
    whisper!("medium-q5_0", 539212467, "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f"),
    whisper!("medium.en", 1533774781, "cc37e93478338ec7700281a7ac30a10128929eb8f427dda2e865faa8f6da4356"),
    whisper!("medium.en-q8_0", 823382461, "43fa2cd084de5a04399a896a9a7a786064e221365c01700cea4666005218f11c"),
    whisper!("medium.en-q5_0", 539225533, "76733e26ad8fe1c7a5bf7531a9d41917b2adc0f20f2e4f5531688a8c6cd88eb0"),
    whisper!("large-v1", 3094623691, "7d99f41a10525d0206bddadd86760181fa920438b6b33237e3118ff6c83bb53d"),
    whisper!("large-v2", 3094623691, "9a423fe4d40c82774b6af34115b8b935f34152246eb19e80e376071d3f999487"),
    whisper!("large-v2-q8_0", 1656129691, "fef54e6d898246a65c8285bfa83bd1807e27fadf54d5d4e81754c47634737e8c"),
    whisper!("large-v2-q5_0", 1080732091, "3a214837221e4530dbc1fe8d734f302af393eb30bd0ed046042ebf4baf70f6f2"),
    whisper!("large-v3", 3095033483, "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2"),
    whisper!("large-v3-q5_0", 1081140203, "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1"),
    whisper!("large-v3-turbo", 1624555275, "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"),
    whisper!("large-v3-turbo-q8_0", 874188075, "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1"),
    whisper!("large-v3-turbo-q5_0", 574041195, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
];

/// The speech models suggested to start with, and the ones tried with VODStudio.
const RECOMMENDED: &[&str] = &[
    "tiny",
    "base",
    "small",
    "small-q5_1",
    "medium-q5_0",
    "large-v3-turbo",
    "large-v3-turbo-q5_0",
    "large-v3-turbo-q8_0",
];
const TRIED: &[&str] = &["small-q5_1", "large-v3-turbo"];

impl ModelFile {
    /// The model it's a form of: `large-v3-turbo` for `large-v3-turbo-q5_0`, `base` for `base.en`.
    pub fn family(&self) -> &'static str {
        let id = self.id;
        id.split(".en").next().unwrap_or(id).split("-q").next().unwrap_or(id)
    }

    /// Hears English only, whatever language a run asks for.
    pub fn english_only(&self) -> bool {
        self.id.contains(".en")
    }

    /// What it suits, in a few words.
    pub fn note(&self) -> String {
        let family = match self.family() {
            "tiny" => "fastest, rough",
            "base" => "fast, rough",
            "small" => "good on a CPU",
            "medium" => "better, slower on a CPU",
            "large-v3-turbo" => "best; use with a GPU",
            "large-v3" => "most accurate, slow; use with a GPU",
            _ => "older large model",
        };
        let mut note = family.to_string();
        if self.english_only() {
            note.push_str("; English only");
        }
        if self.id.contains("-q5") {
            note.push_str("; smaller download");
        } else if self.id.contains("-q8") {
            note.push_str("; medium download");
        }
        note
    }

    /// Suggested to start with.
    pub fn recommended(&self) -> bool {
        RECOMMENDED.contains(&self.id)
    }

    /// Tried with VODStudio.
    pub fn tried(&self) -> bool {
        TRIED.contains(&self.id)
    }
}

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
    fn every_official_file_with_its_family_and_note() {
        assert_eq!(WHISPER_MODELS.len(), 33);
        let mut ids: Vec<&str> = WHISPER_MODELS.iter().map(|m| m.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 33);
        assert!(WHISPER_MODELS.iter().all(|m| m.sha256.len() == 64 && m.file == format!("ggml-{}.bin", m.id)));
        let turbo = whisper_model("large-v3-turbo-q5_0").unwrap();
        assert_eq!(
            (turbo.family(), turbo.note().as_str()),
            ("large-v3-turbo", "best; use with a GPU; smaller download")
        );
        let english = whisper_model("base.en-q8_0").unwrap();
        assert!(english.english_only() && english.family() == "base" && english.note().contains("English only"));
        assert!(RECOMMENDED.iter().chain(TRIED).all(|id| whisper_model(id).is_ok()));
    }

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

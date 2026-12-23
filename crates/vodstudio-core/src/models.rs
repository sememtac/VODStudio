//! Speech models: the official whisper.cpp files with their SHA-256, downloaded on first use into a folder the
//! user picks (`VODSTUDIO_MODELS`, else the OS's local data folder) and verified before they're used; and fine-tunes
//! from Hugging Face ([`FineTune`]), downloaded when picked and verified against the repository's SHA-256.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::cancel::CancelToken;
use crate::speech::WordTiming;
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

/// The speech models suggested to start with, and the ones tested with VODStudio.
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
const TESTED: &[&str] = &["small-q5_1", "large-v3-turbo"];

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

    /// Tested with VODStudio.
    pub fn tested(&self) -> bool {
        TESTED.contains(&self.id)
    }
}

/// What a whisper.cpp model file's header says of the model: its vocabulary, layers, width and mel bins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Tokens it knows: 51864 hears English only; 51865 and 51866 (large-v3's) are multilingual.
    pub vocab: u32,
    pub encoder_layers: u32,
    pub decoder_layers: u32,
    /// Attention heads in each decoder layer.
    pub decoder_heads: u32,
    /// Each layer's width.
    pub width: u32,
    pub mels: u32,
}

impl Shape {
    /// How much of a file's start [`Shape::parse`] reads.
    pub const HEADER_BYTES: usize = 48;

    /// A whisper.cpp file's header: "ggml" (little-endian), then the vocabulary, the encoder's context, width, heads
    /// and layers, the decoder's, the mel bins and the file type. `None` for anything else (Silero's voice activity
    /// file is ggml too).
    pub fn parse(header: &[u8]) -> Option<Shape> {
        let word = |i: usize| Some(u32::from_le_bytes(header.get(i * 4..i * 4 + 4)?.try_into().ok()?));
        if word(0)? != 0x6767_6d6c {
            return None;
        }
        let shape = Shape {
            vocab: word(1)?,
            encoder_layers: word(5)?,
            decoder_layers: word(9)?,
            decoder_heads: word(8)?,
            width: word(7)?,
            mels: word(10)?,
        };
        ((51864..=51866).contains(&shape.vocab) && matches!(shape.mels, 80 | 128)).then_some(shape)
    }

    /// The header of the file at `path`.
    pub fn read(path: &Path) -> Result<Shape> {
        let io = |source| Error::Io { path: path.into(), source };
        let mut header = [0u8; Shape::HEADER_BYTES];
        std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut header)).map_err(io)?;
        Shape::parse(&header)
            .ok_or_else(|| Error::Parse { path: path.into(), message: "not a whisper.cpp model".into() })
    }

    pub fn english_only(&self) -> bool {
        self.vocab == 51864
    }

    /// What it is, in a few words: a fine-tune of an official family's shape, or distilled; English only.
    pub fn note(&self) -> String {
        let shape = match self.family() {
            Some(family) => format!("{} fine-tune", family.trim_end_matches(".en")),
            None if self.decoder_layers < self.encoder_layers => {
                format!("distilled, {} decoder layers", self.decoder_layers)
            }
            None => format!("{} encoder and {} decoder layers", self.encoder_layers, self.decoder_layers),
        };
        if self.english_only() { format!("{shape}; English only") } else { shape }
    }

    /// The official family with this shape, whose alignment heads whisper.cpp knows; `None` for another (a distilled
    /// model). large-v1 and large-v2 have one shape: large-v2.
    pub fn family(&self) -> Option<&'static str> {
        let en = self.english_only();
        Some(match (self.encoder_layers, self.decoder_layers, self.width, self.mels) {
            (4, 4, 384, 80) if en => "tiny.en",
            (4, 4, 384, 80) => "tiny",
            (6, 6, 512, 80) if en => "base.en",
            (6, 6, 512, 80) => "base",
            (12, 12, 768, 80) if en => "small.en",
            (12, 12, 768, 80) => "small",
            (24, 24, 1024, 80) if en => "medium.en",
            (24, 24, 1024, 80) => "medium",
            (32, 32, 1280, 80) => "large-v2",
            (32, 32, 1280, 128) => "large-v3",
            (32, 4, 1280, 128) => "large-v3-turbo",
            _ => return None,
        })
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
    remove(&dir.join(model.file))
}

fn remove(path: &Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(Error::Io { path: path.into(), source }),
    }
}

/// A whisper.cpp file from a Hugging Face repository other than the official one: `hf.co/<owner>/<name>:<file>`,
/// kept as `hf.co/<owner>/<name>/<file>` in the speech models folder (the path is all that records it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FineTune {
    /// `<owner>/<name>`.
    pub repo: String,
    pub file: String,
}

impl FineTune {
    /// A fine-tune's id, checked: each part a plain name, so none climbs out of the speech models folder.
    pub fn parse(id: &str) -> Option<FineTune> {
        let (repo, file) = id.strip_prefix("hf.co/")?.rsplit_once(':')?;
        let (owner, name) = repo.split_once('/')?;
        let plain = |s: &str| {
            s.starts_with(|c: char| c.is_ascii_alphanumeric())
                && !s.contains("..")
                && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        };
        (plain(owner) && plain(name) && plain(file) && file.ends_with(".bin"))
            .then(|| FineTune { repo: repo.into(), file: file.into() })
    }

    pub fn id(&self) -> String {
        format!("hf.co/{}:{}", self.repo, self.file)
    }

    /// Where it's kept in `dir`.
    pub fn path(&self, dir: &Path) -> PathBuf {
        self.repo.split('/').fold(dir.join("hf.co"), |path, part| path.join(part)).join(&self.file)
    }

    pub fn url(&self) -> String {
        format!("https://huggingface.co/{}/resolve/main/{}", self.repo, self.file)
    }
}

/// The fine-tunes in `dir`, by repository and file.
pub fn fine_tunes(dir: &Path) -> Vec<FineTune> {
    let entries = |dir: &Path| -> Vec<(String, PathBuf)> {
        let mut list: Vec<_> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())))
            .collect();
        list.sort();
        list
    };
    let mut found = vec![];
    for (owner, owner_dir) in entries(&dir.join("hf.co")) {
        for (name, repo_dir) in entries(&owner_dir) {
            found.extend(
                entries(&repo_dir)
                    .iter()
                    .filter_map(|(file, _)| FineTune::parse(&format!("hf.co/{owner}/{name}:{file}"))),
            );
        }
    }
    found
}

/// A speech model in a folder: its id, size and what it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnDisk {
    pub id: String,
    pub size: u64,
    pub note: String,
}

/// The speech models in `dir`: the official files there, then the fine-tunes.
pub fn on_disk(dir: &Path) -> Vec<OnDisk> {
    let official = WHISPER_MODELS.iter().filter(|m| installed(dir, m).is_some()).map(|m| OnDisk {
        id: m.id.into(),
        size: m.size,
        note: m.note(),
    });
    let fine_tunes = fine_tunes(dir).into_iter().map(|f| {
        let path = f.path(dir);
        let note = Shape::read(&path).map_or_else(|_| "not a whisper.cpp model".into(), |s| s.note());
        OnDisk { id: f.id(), size: std::fs::metadata(&path).map_or(0, |m| m.len()), note }
    });
    official.chain(fine_tunes).collect()
}

/// A speech model a run can use: an official file, or a fine-tune.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechFile {
    Official(&'static ModelFile),
    FineTune(FineTune),
}

impl SpeechFile {
    /// The model `id` names: an official file (`small`), or a fine-tune (`hf.co/<owner>/<name>:<file>`).
    pub fn parse(id: &str) -> Result<SpeechFile> {
        match FineTune::parse(id) {
            Some(fine_tune) => Ok(SpeechFile::FineTune(fine_tune)),
            None if id.starts_with("hf.co/") => Err(Error::Invalid(format!(
                "not a speech model on Hugging Face: {id:?} (hf.co/<owner>/<name>:<file>.bin)"
            ))),
            None => whisper_model(id).map(SpeechFile::Official),
        }
    }

    pub fn id(&self) -> String {
        match self {
            SpeechFile::Official(m) => m.id.into(),
            SpeechFile::FineTune(f) => f.id(),
        }
    }

    /// Its path in `dir` if it's there (an official file the right size).
    pub fn installed(&self, dir: &Path) -> Option<PathBuf> {
        match self {
            SpeechFile::Official(m) => installed(dir, m),
            SpeechFile::FineTune(f) => Some(f.path(dir)).filter(|p| p.is_file()),
        }
    }

    /// Deletes its file from `dir` (a fine-tune's folders too, once empty); `false` when it wasn't there.
    pub fn delete(&self, dir: &Path) -> Result<bool> {
        match self {
            SpeechFile::Official(m) => delete(dir, m),
            SpeechFile::FineTune(f) => {
                let path = f.path(dir);
                let was_there = remove(&path)?;
                for folder in path.ancestors().skip(1).take(3) {
                    if std::fs::remove_dir(folder).is_err() {
                        break;
                    }
                }
                Ok(was_there)
            }
        }
    }

    /// How its words are timed: an official file by its family's alignment heads; a fine-tune, whose heads may have
    /// moved, by every head of its top two decoder layers (measured: see `word_timing_methods`).
    pub fn timing(&self, path: &Path) -> WordTiming {
        match self {
            SpeechFile::Official(m) => WordTiming::Family(m.id),
            SpeechFile::FineTune(_) => WordTiming::TopLayers(Shape::read(path).map_or(2, |s| s.decoder_layers.min(2))),
        }
    }

    /// Hears English only: an official `.en` file, or a fine-tune whose header says so (`None`: not in `dir`).
    pub fn english_only(&self, dir: &Path) -> Option<bool> {
        match self {
            SpeechFile::Official(m) => Some(m.english_only()),
            SpeechFile::FineTune(f) => Shape::read(&f.path(dir)).ok().map(|s| s.english_only()),
        }
    }
}

/// The model's path in `dir`, downloading it first if needed ([`download`]).
pub async fn ensure(
    dir: &Path,
    model: &ModelFile,
    progress: &(dyn Fn(f32) + Send + Sync),
    cancel: &CancelToken,
) -> Result<PathBuf> {
    if let Some(path) = installed(dir, model) {
        return Ok(path);
    }
    let path = dir.join(model.file);
    download(model.url, &path, model.size, model.sha256, progress, cancel).await?;
    Ok(path)
}

/// Downloads `url` to `path`: streamed to a temporary file next to it, hashed on the way, and moved into place only
/// if it's `size` bytes with SHA-256 `sha256`. `progress` gets 0-1; `cancel` stops the download.
pub async fn download(
    url: &str,
    path: &Path,
    size: u64,
    sha256: &str,
    progress: &(dyn Fn(f32) + Send + Sync),
    cancel: &CancelToken,
) -> Result<()> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| Error::Io { path, source }
    };
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(io(dir))?;
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let fail = |message: String| Error::Tool { tool: format!("download {name}"), message };
    let partial = dir.join(format!("{name}.part"));
    let http = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| fail(e.to_string()))?;
    let mut resp = http.get(url).send().await.map_err(|e| fail(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(fail(format!("{} from {url}", resp.status())));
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
        progress((done as f64 / size as f64).min(1.0) as f32);
    }
    file.flush().map_err(io(&partial))?;
    drop(file);
    let digest = format!("{:x}", hasher.finalize());
    if done != size || digest != sha256 {
        let _ = std::fs::remove_file(&partial);
        return Err(fail(format!("got {done} bytes with SHA-256 {digest}, expected {size} bytes with {sha256}")));
    }
    std::fs::rename(&partial, path).map_err(io(path))
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;

    use super::*;

    use crate::testutil;

    /// A whisper.cpp header with these numbers after the magic.
    fn header(numbers: [u32; 11]) -> Vec<u8> {
        std::iter::once(0x6767_6d6c).chain(numbers).flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn a_files_shape_names_its_family() {
        let turbo = Shape::parse(&header([51866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128, 1])).unwrap();
        assert_eq!((turbo.family(), turbo.english_only()), (Some("large-v3-turbo"), false));
        let small_en = Shape::parse(&header([51864, 1500, 768, 12, 12, 448, 768, 12, 12, 80, 9])).unwrap();
        assert_eq!((small_en.family(), small_en.english_only()), (Some("small.en"), true));
        // Distilled: large-v3's encoder, two decoder layers.
        let distilled = Shape::parse(&header([51866, 1500, 1280, 20, 32, 448, 1280, 20, 2, 128, 1])).unwrap();
        assert_eq!((distilled.family(), distilled.decoder_layers), (None, 2));
        // Silero's voice activity file starts with the magic too; a short read isn't a header.
        assert_eq!(Shape::parse(&header([10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])), None);
        assert_eq!(Shape::parse(&header([51865, 1500, 768, 12, 12, 448, 768, 12, 12, 80, 1])[..40]), None);
    }

    #[test]
    fn fine_tunes_by_repository_and_file() {
        let id = "hf.co/distil-whisper/distil-small.en:ggml-distil-small.en.bin";
        let SpeechFile::FineTune(f) = SpeechFile::parse(id).unwrap() else { panic!("{id}") };
        assert_eq!(
            (f.repo.as_str(), f.file.as_str(), f.id()),
            ("distil-whisper/distil-small.en", "ggml-distil-small.en.bin", id.to_string())
        );
        assert_eq!(
            f.url(),
            "https://huggingface.co/distil-whisper/distil-small.en/resolve/main/ggml-distil-small.en.bin"
        );
        for bad in [
            "hf.co/../x:ggml.bin",
            "hf.co/a/b:../ggml.bin",
            "hf.co/a/b:model.gguf",
            "hf.co/a:ggml.bin",
            "hf.co/a/b/c:x.bin",
        ] {
            assert!(FineTune::parse(bad).is_none() && SpeechFile::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(SpeechFile::parse("small").unwrap(), SpeechFile::Official(whisper_model("small").unwrap()));

        let dir = testutil::scratch_dir("models_fine_tunes");
        let model = SpeechFile::FineTune(f.clone());
        assert_eq!((model.installed(&dir), model.english_only(&dir)), (None, None));
        let path = f.path(&dir);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, header([51864, 1500, 768, 12, 12, 448, 768, 12, 4, 80, 1])).unwrap();
        std::fs::write(path.with_extension("bin.part"), b"half").unwrap();
        assert_eq!((fine_tunes(&dir), model.english_only(&dir)), (vec![f], Some(true)));
        std::fs::remove_file(path.with_extension("bin.part")).unwrap();
        assert!(model.delete(&dir).unwrap() && !dir.join("hf.co").exists());
        assert!(!model.delete(&dir).unwrap());
    }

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
        assert!(RECOMMENDED.iter().chain(TESTED).all(|id| whisper_model(id).is_ok()));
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

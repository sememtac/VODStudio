//! Files a user keeps several of, by id: job profiles ([`crate::profile`]) and settings profiles
//! ([`crate::settings`]). Each kind has a folder in VODStudio's data folder ([`data_dir`]) with a TOML file per id
//! (letters, digits, `_` and `-`), and the ones VODStudio ships; a user file with a shipped id holds the user's
//! changes to it, and deleting it brings the shipped one back. Every file starts with its `format` and `version`
//! ([`read_versioned`], [`write_versioned`]).

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::criteria::slug;
use crate::{Error, Result};

/// A kind of file the store keeps.
pub trait Stored: Sized {
    /// Its folder in the data folder.
    const FOLDER: &'static str;
    /// What one is called in messages.
    const NOUN: &'static str;
    /// The ones VODStudio ships, by id, in the order they're listed.
    fn shipped() -> Vec<(&'static str, Self)>;
    /// Shown in lists; a new one's id comes from it.
    fn name(&self) -> &str;
    fn read(text: &str) -> Result<Self>;
    fn write(&self) -> Result<String>;
}

/// VODStudio's data folder: `VODSTUDIO_DATA_DIR`, else `<local data folder>/VODStudio`.
pub fn data_dir() -> PathBuf {
    match std::env::var_os("VODSTUDIO_DATA_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("VODStudio"),
    }
}

/// The folder of `T`'s files in the data folder.
pub fn dir<T: Stored>() -> PathBuf {
    data_dir().join(T::FOLDER)
}

/// One of them and where it's from.
#[derive(Debug, Clone, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct ProfileEntry<T> {
    /// Its file's name without `.toml`.
    pub id: String,
    /// VODStudio ships one with this id.
    pub shipped: bool,
    /// The user's file: their own, or (for a shipped id) their changes to it.
    pub saved: bool,
    pub profile: T,
}

/// Every one of a kind, and the files that couldn't be read.
#[derive(Debug, Clone, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct ProfileList<T> {
    /// The shipped ones (or the user's changes to them) first, in shipped order, then the user's own by name.
    pub profiles: Vec<ProfileEntry<T>>,
    /// `file: why`, a line each.
    pub problems: Vec<String>,
}

fn shipped<T: Stored>(id: &str) -> Option<T> {
    T::shipped().into_iter().find(|(s, _)| *s == id).map(|(_, t)| t)
}

/// An id names a file: letters, digits, `_` and `-` only.
fn checked_id<T: Stored>(id: &str) -> Result<&str> {
    if !id.is_empty() && id.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
        Ok(id)
    } else {
        Err(Error::Stored(format!("{} id {id:?} must be letters, digits, _ or -", T::NOUN)))
    }
}

fn read<T: Stored>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
    T::read(&text).map_err(|e| Error::Parse { path: path.into(), message: e.to_string() })
}

/// Every one in `dir` and every shipped one.
pub fn list<T: Stored>(dir: &Path) -> ProfileList<T> {
    let mut list = ProfileList { profiles: vec![], problems: vec![] };
    let mut own = vec![];
    let files = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| e.ok().map(|e| e.path()));
    for path in files.filter(|p| p.extension().is_some_and(|e| e == "toml")) {
        let Some(id) = path.file_stem().and_then(|s| s.to_str()).map(str::to_string) else { continue };
        match read(&path) {
            Ok(profile) => own.push(ProfileEntry { shipped: shipped::<T>(&id).is_some(), saved: true, id, profile }),
            Err(e) => list.problems.push(e.to_string()),
        }
    }
    for (id, profile) in T::shipped() {
        match own.iter().position(|e| e.id == id) {
            Some(i) => list.profiles.push(own.remove(i)),
            None => list.profiles.push(ProfileEntry { id: id.into(), shipped: true, saved: false, profile }),
        }
    }
    own.sort_by_cached_key(|e| (e.profile.name().to_lowercase(), e.id.clone()));
    list.profiles.extend(own);
    list
}

/// The user's `id`, else a shipped one; none when neither is there (or `id` can't name a file).
fn find<T: Stored>(id: &str, dir: &Path) -> Option<Result<T>> {
    checked_id::<T>(id).ok()?;
    let path = dir.join(format!("{id}.toml"));
    if path.is_file() {
        return Some(read(&path));
    }
    shipped(id).map(Ok)
}

fn missing<T: Stored>(id: &str, dir: &Path, or: &str) -> Error {
    let ids: Vec<String> = list::<T>(dir).profiles.into_iter().map(|e| e.id).collect();
    Error::Stored(format!("no {} {id:?}: use one of {}{or}", T::NOUN, ids.join(", ")))
}

/// One by id: the user's, else a shipped one.
pub fn get<T: Stored>(id: &str, dir: &Path) -> Result<T> {
    checked_id::<T>(id)?;
    find(id, dir).unwrap_or_else(|| Err(missing::<T>(id, dir, "")))
}

/// One by id ([`get`]), or a TOML file by path.
pub fn resolve<T: Stored>(id_or_path: &str, dir: &Path) -> Result<T> {
    let path = Path::new(id_or_path);
    match find(id_or_path, dir) {
        Some(found) => found,
        None if path.is_file() => read(path),
        None => Err(missing::<T>(id_or_path, dir, " or a TOML file")),
    }
}

/// Writes `item` to `dir` as `<id>.toml`, whole, through a temporary file. Without an id, it gets one from its name
/// that no other (shipped or saved) has. Returns the id.
pub fn save<T: Stored>(dir: &Path, id: Option<&str>, item: &T) -> Result<String> {
    let id = match id {
        Some(id) => checked_id::<T>(id)?.to_string(),
        None => {
            let base = Some(slug(item.name())).filter(|s| !s.is_empty()).unwrap_or_else(|| slug(T::NOUN));
            let taken = |id: &str| shipped::<T>(id).is_some() || dir.join(format!("{id}.toml")).exists();
            let mut id = base.clone();
            for n in 2.. {
                if !taken(&id) {
                    break;
                }
                id = format!("{base}_{n}");
            }
            id
        }
    };
    write_file(&dir.join(format!("{id}.toml")), &item.write()?)?;
    Ok(id)
}

/// Deletes the user's `id`; for a shipped id, their changes to it (the shipped one is back).
pub fn delete<T: Stored>(dir: &Path, id: &str) -> Result<()> {
    let path = dir.join(format!("{}.toml", checked_id::<T>(id)?));
    std::fs::remove_file(&path).map_err(|source| Error::Io { path, source })
}

/// Writes `text` to `path` whole, through a temporary file next to it, creating its folder.
pub(crate) fn write_file(path: &Path, text: &str) -> Result<()> {
    let io = |source| Error::Io { path: path.into(), source };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    std::fs::write(&part, text).map_err(io)?;
    std::fs::rename(&part, path).map_err(io)
}

/// The fields of a `noun` file after its header: `format` must be `format`, and `version` at most `version`.
pub(crate) fn read_versioned<T: DeserializeOwned>(
    mut table: toml::Table,
    format: &str,
    version: i64,
    noun: &str,
) -> Result<T> {
    let bad = |message: String| Error::Stored(message);
    if table.remove("format").as_ref().and_then(|f| f.as_str()) != Some(format) {
        return Err(bad(format!("not a VODStudio {noun} (`format = \"{format}\"` missing)")));
    }
    match table.remove("version").and_then(|v| v.as_integer()) {
        None => return Err(bad("no `version`".into())),
        Some(v) if v > version => return Err(bad(format!("{noun} version {v} needs a newer VODStudio"))),
        Some(_) => {}
    }
    toml::Value::Table(table).try_into().map_err(|e| bad(e.to_string()))
}

/// `item` as a file's text, `format` and `version` first.
pub(crate) fn write_versioned<T: Serialize>(item: &T, format: &str, version: i64) -> Result<String> {
    let body = toml::to_string_pretty(item).map_err(|e| Error::Stored(e.to_string()))?;
    Ok(format!("format = \"{format}\"\nversion = {version}\n{body}"))
}

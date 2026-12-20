//! API keys, kept in the OS keychain (Windows Credential Manager, macOS Keychain, the Secret Service on Linux) and
//! never in files: profiles, requests, job files and logs name the provider only. For scripts and agents, a
//! provider's environment variable works too (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`).

use serde::Serialize;

use crate::{Error, Result};

/// The keychain's service name; each key is stored under its provider's id.
const SERVICE: &str = "VODStudio";

/// Where a provider's key comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum KeySource {
    Keychain,
    Environment,
}

/// The environment variable that can hold `provider`'s key.
pub fn env_var(provider: &str) -> Option<&'static str> {
    match provider {
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "openai" => Some("OPENAI_API_KEY"),
        "gemini" => Some("GEMINI_API_KEY"),
        _ => None,
    }
}

fn entry(provider: &str) -> Result<keyring::Entry> {
    keyring::Entry::new(SERVICE, provider).map_err(|e| failed(provider, e))
}

fn failed(provider: &str, e: keyring::Error) -> Error {
    Error::Provider { provider: provider.into(), message: format!("OS keychain: {e}") }
}

/// `provider`'s key and where it came from: the keychain's, else its environment variable's; none when neither
/// has one. A keychain that can't be read leaves the environment variable, if there is one.
pub fn api_key(provider: &str) -> Result<Option<(String, KeySource)>> {
    let from_env = || {
        let var = env_var(provider)?;
        std::env::var(var).ok().filter(|k| !k.trim().is_empty()).map(|k| (k.trim().to_string(), KeySource::Environment))
    };
    match keyring::Entry::new(SERVICE, provider).and_then(|e| e.get_password()) {
        Ok(key) if !key.trim().is_empty() => Ok(Some((key, KeySource::Keychain))),
        Ok(_) | Err(keyring::Error::NoEntry) => Ok(from_env()),
        Err(e) => from_env().map(Some).ok_or_else(|| failed(provider, e)),
    }
}

/// Stores `key` for `provider` in the keychain, replacing the one there.
pub fn set_api_key(provider: &str, key: &str) -> Result<()> {
    let key = key.trim();
    if key.is_empty() {
        return Err(Error::Provider { provider: provider.into(), message: "the key is empty".into() });
    }
    entry(provider)?.set_password(key).map_err(|e| failed(provider, e))
}

/// Deletes `provider`'s key from the keychain (its environment variable, if set, still counts).
pub fn delete_api_key(provider: &str) -> Result<()> {
    match entry(provider)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(failed(provider, e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_comes_from_the_keychain_or_the_environment() {
        // The mock keychain keeps nothing between entries: every lookup finds no key there.
        keyring::set_default_credential_builder(keyring::mock::default_credential_builder());
        assert_eq!(api_key("mine").unwrap(), None, "no keychain entry, no variable");
        assert_eq!(env_var("anthropic"), Some("ANTHROPIC_API_KEY"));
        assert!(set_api_key("anthropic", "  ").is_err(), "an empty key isn't stored");
        delete_api_key("anthropic").unwrap();
    }
}

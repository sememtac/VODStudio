//! Local HTTP API for scripts and agents. Same engine as the app and the CLI; JSON in, JSON out.
//! Loopback only until it has authentication: it will be able to read the user's VODs and spend API credits.

use std::net::SocketAddr;

use anyhow::bail;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};
use vodstudio_core::profile::Profile;
use vodstudio_core::store::{self, ProfileList};

pub fn router() -> Router {
    Router::new().route("/v1/health", get(health)).route("/v1/profiles", get(profiles))
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "version": vodstudio_core::VERSION }))
}

/// VODStudio's profiles and the user's (a small folder: read on the spot).
async fn profiles() -> Json<ProfileList<Profile>> {
    Json(store::list(&store::dir::<Profile>()))
}

pub async fn serve(addr: SocketAddr) -> anyhow::Result<()> {
    if !addr.ip().is_loopback() {
        bail!("refusing to listen on {addr}: the API has no authentication yet, use a loopback address");
    }
    serve_on(tokio::net::TcpListener::bind(addr).await?).await
}

pub async fn serve_on(listener: tokio::net::TcpListener) -> anyhow::Result<()> {
    eprintln!("VODStudio API on http://{}", listener.local_addr()?);
    axum::serve(listener, router())
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    async fn get(path: &str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve_on(listener));
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).await.unwrap();
        resp
    }

    #[tokio::test]
    async fn health_reports_version() {
        let resp = get("/v1/health").await;
        assert!(resp.starts_with("HTTP/1.1 200"));
        assert!(resp.contains(&format!("\"version\":\"{}\"", vodstudio_core::VERSION)));
    }

    #[tokio::test]
    async fn profiles_include_default() {
        assert!(get("/v1/profiles").await.contains("\"id\":\"default\""));
    }

    #[tokio::test]
    async fn refuses_non_loopback() {
        assert!(serve("0.0.0.0:0".parse().unwrap()).await.is_err());
    }
}

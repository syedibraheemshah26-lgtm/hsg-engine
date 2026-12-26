//! Milestone 4 acceptance tests: axum REST + WebSocket server and the
//! embedded dark-mode dashboard.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use hsg_engine::server::{router, AppState};
use hsg_engine::Engine;
use http_body_util::BodyExt;
use std::sync::Arc;
use tower::ServiceExt;

fn state() -> Arc<AppState<32>> {
    Arc::new(AppState::new(Engine::<32>::new(0x4D34_0001), 256 * 1024 * 1024, "m4-test"))
}

async fn body_json(resp: axum::response::Response) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null)
}

fn post(uri: &str, json: serde_json::Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(json.to_string()))
        .unwrap()
}

#[tokio::test]
async fn m4_t1_dashboard_is_served_and_embedded() {
    let app = router(state());
    let resp = app
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/html"), "content-type was {ct:?}");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let html = String::from_utf8_lossy(&bytes);
    assert!(html.contains("HSG-Engine"), "dashboard should be embedded");
    assert!(html.contains("/api/think"), "dashboard should talk to the API");
    assert!(html.contains("--bg: #0b0f17"), "dashboard should be dark-mode");
}

#[tokio::test]
async fn m4_t2_status_reports_graph_shape() {
    let app = router(state());
    let resp = app
        .oneshot(Request::builder().uri("/api/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["status"], "ok");
    assert_eq!(v["bits"], 2048);
    assert_eq!(v["words"], 32);
    assert_eq!(v["nodes"], 0);
    assert_eq!(v["ram_ceiling_bytes"], 256 * 1024 * 1024u64);
    assert_eq!(v["label"], "m4-test");
}

#[tokio::test]
async fn m4_t3_train_then_think_via_rest() {
    let st = state();
    let app = router(st.clone());
    let resp = app
        .oneshot(post(
            "/api/train",
            serde_json::json!({
                "text": "Alice owns a red car. Bob owns a blue bike. Alice drives the red car fast.",
                "threads": 2,
                "chunk": 256,
                "consolidate": true,
                "dream": true
            }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["tokens"].as_u64().unwrap() > 0);
    assert!(v["nodes"].as_u64().unwrap() > 0);
    assert!(v["edges"].as_u64().unwrap() > 0);

    // The graph is shared through AppState, so /api/think sees the training.
    let app2 = router(st);
    let resp = app2
        .oneshot(post(
            "/api/think",
            serde_json::json!({ "prompt": "Alice owns a red", "thinking_steps": 0 }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["answer"].as_str().unwrap_or("").contains("car"), "got {v:?}");
    assert_eq!(v["trace"]["creativity_permille"], 0);
}

#[tokio::test]
async fn m4_t4_rest_surface_covers_dream_analogy_consolidate_prune() {
    let st = state();
    let app = router(st.clone());
    let resp = app
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat." }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Consolidate
    let resp = router(st.clone())
        .oneshot(post("/api/consolidate", serde_json::json!({})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["levels"].is_array());

    // Dream
    let resp = router(st.clone())
        .oneshot(post("/api/dream", serde_json::json!({ "max_bridges": 16 })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["synthetic_edges_total"].as_u64().unwrap() > 0, "got {v:?}");

    // Analogy identity
    let resp = router(st.clone())
        .oneshot(post(
            "/api/analogy",
            serde_json::json!({ "a": "Alice", "b": "Alice", "c": "Alice" }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["answer"], "Alice");
    assert_eq!(v["confidence_permille"], 1000);

    // Prune
    let resp = router(st.clone())
        .oneshot(post("/api/prune", serde_json::json!({ "percent_of_ceiling": 50 })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["bytes_after"].as_u64().unwrap() <= v["target_bytes"].as_u64().unwrap() + 4096);

    // Graph endpoint
    let resp = router(st.clone())
        .oneshot(
            Request::builder()
                .uri("/api/graph?limit=5")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["nodes"].as_array().unwrap().len() <= 5);
}

#[tokio::test]
async fn m4_t5_save_and_load_roundtrip_via_rest() {
    let st = state();
    let resp = router(st.clone())
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike." }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut path = std::env::temp_dir();
    path.push(format!("hsg_m4_{}.hsg", std::process::id()));
    let path_str = path.to_string_lossy().to_string();

    let resp = router(st.clone())
        .oneshot(post("/api/save", serde_json::json!({ "path": path_str, "label": "m4-saved" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(path.exists(), "save should write the file");

    // Load into a *fresh* server state and verify the graph came back.
    let fresh = Arc::new(AppState::new(Engine::<32>::new(1), 256 * 1024 * 1024, "fresh"));
    let resp = router(fresh.clone())
        .oneshot(post("/api/load", serde_json::json!({ "path": path_str })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["nodes"].as_u64().unwrap() > 0);
    assert_eq!(v["label"], "m4-saved");

    let resp = router(fresh)
        .oneshot(Request::builder().uri("/api/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert_eq!(v["label"], "m4-saved");
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn m4_t6_bad_requests_return_4xx_not_5xx() {
    // Empty training text
    let resp = router(state())
        .oneshot(post("/api/train", serde_json::json!({ "text": "   " })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Load a missing snapshot
    let resp = router(state())
        .oneshot(post("/api/load", serde_json::json!({ "path": "definitely_missing.hsg" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Unknown node id
    let resp = router(state())
        .oneshot(
            Request::builder()
                .uri("/api/node?token=999999")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    // Missing route
    let resp = router(state())
        .oneshot(Request::builder().uri("/nope").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn m4_t7_websocket_streams_stats_and_answers_ping() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    let st = state();
    // Train a little so the stats are non-trivial.
    let resp = router(st.clone())
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike." }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Bind an ephemeral port and serve.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router(st);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .expect("ws connect");

    // Expect at least one stats frame.
    let mut saw_stats = false;
    for _ in 0..5 {
        if let Some(Ok(Message::Text(text))) = ws.next().await {
            let v: serde_json::Value = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
            if v["type"] == "stats" {
                assert!(v["nodes"].as_u64().unwrap() > 0);
                assert!(v["edges"].as_u64().unwrap() > 0);
                assert!(v["depth_counts"].is_array());
                saw_stats = true;
                break;
            }
        }
    }
    assert!(saw_stats, "websocket should stream stats frames");

    // Client command protocol: ping -> pong.
    ws.send(Message::Text("ping".to_string())).await.unwrap();
    let mut saw_pong = false;
    for _ in 0..8 {
        if let Some(Ok(Message::Text(text))) = ws.next().await {
            let v: serde_json::Value = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
            if v["type"] == "pong" {
                saw_pong = true;
                break;
            }
        }
    }
    assert!(saw_pong, "websocket should answer ping with pong");
}

//! Milestone 6 acceptance tests: chat-style dashboard with a model library
//! (new / open / rename / delete) and background train/crawl jobs with
//! pause / resume / stop.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use hsg_engine::server::{router, AppState};
use hsg_engine::Engine;
use http_body_util::BodyExt;
use std::sync::Arc;
use tower::ServiceExt;

fn state_with_dir(dir: &std::path::Path) -> Arc<AppState<32>> {
    Arc::new(
        AppState::new(Engine::<32>::new(0x4D36_0001), 256 * 1024 * 1024, "default")
            .with_models_dir(dir)
            .with_model("default"),
    )
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "hsg-m6-{}-{}-{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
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
async fn m6_t1_new_model_creates_a_named_file_and_lists_it() {
    let dir = tmp_dir("new");
    let st = state_with_dir(&dir);
    let app = router(st.clone());

    let resp = app
        .oneshot(post("/api/models/new", serde_json::json!({ "name": "my notes" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["model"], "my notes");

    let resp = router(st.clone())
        .oneshot(Request::builder().uri("/api/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert_eq!(v["current"], "my notes");
    let names: Vec<&str> = v["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert!(names.contains(&"my notes"), "got {names:?}");
    assert!(dir.join("my notes.hsg").exists(), "model file should be on disk");
}

#[tokio::test]
async fn m6_t2_open_switches_graph_and_delete_removes_the_file() {
    let dir = tmp_dir("open");
    let st = state_with_dir(&dir);
    // Train + save two models.
    for name in ["alpha", "beta"] {
        let app = router(st.clone());
        let resp = app
            .oneshot(post("/api/models/new", serde_json::json!({ "name": name })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let app = router(st.clone());
        let resp = app
            .oneshot(post(
                "/api/train",
                serde_json::json!({ "text": format!("{name} owns a red car and a blue bike.") }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let app = router(st.clone());
        let resp = app
            .oneshot(post(
                "/api/save",
                serde_json::json!({ "path": dir.join(format!("{name}.hsg")) }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // Open "alpha" — the current model and graph swap over.
    let app = router(st.clone());
    let resp = app
        .oneshot(post("/api/models/open", serde_json::json!({ "name": "alpha" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["model"], "alpha");
    assert!(v["nodes"].as_u64().unwrap() > 0, "alpha should carry its trained graph");

    // Delete "beta".
    let app = router(st.clone());
    let resp = app
        .oneshot(post("/api/models/delete", serde_json::json!({ "name": "beta" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(!dir.join("beta.hsg").exists(), "beta file should be gone");
    assert!(dir.join("alpha.hsg").exists(), "alpha file should remain");
}

#[tokio::test]
async fn m6_t3_rename_moves_file_and_keeps_current_model_pointing_at_it() {
    let dir = tmp_dir("rename");
    let st = state_with_dir(&dir);
    let app = router(st.clone());
    let resp = app
        .oneshot(post("/api/models/new", serde_json::json!({ "name": "draft" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let app = router(st.clone());
    let resp = app
        .oneshot(post(
            "/api/models/rename",
            serde_json::json!({ "name": "draft", "new_name": "final" }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["model"], "final");
    assert!(dir.join("final.hsg").exists());
    assert!(!dir.join("draft.hsg").exists());

    let resp = router(st.clone())
        .oneshot(Request::builder().uri("/api/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert_eq!(v["current"], "final");
}

#[tokio::test]
async fn m6_t4_job_status_is_idle_before_any_job() {
    let dir = tmp_dir("idle");
    let st = state_with_dir(&dir);
    let resp = router(st)
        .oneshot(Request::builder().uri("/api/job").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["phase"], "idle");
}

#[tokio::test]
async fn m6_t5_train_job_runs_in_background_and_reports_progress() {
    let dir = tmp_dir("train");
    let st = state_with_dir(&dir);
    // Big enough corpus that training takes multiple chunks.
    let text: String = (0..120)
        .map(|i| format!("word{i} owns a red car and a blue bike {i}."))
        .collect::<Vec<_>>()
        .join(" ");
    let app = router(st.clone());
    let resp = app
        .oneshot(post(
            "/api/train/start",
            serde_json::json!({ "text": text, "chunk": 256, "threads": 1 }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["kind"], "train");

    // Wait for completion (generous: tests share CPU with each other).
    let mut done = false;
    for _ in 0..1200 {
        let resp = router(st.clone())
            .oneshot(Request::builder().uri("/api/job").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let v = body_json(resp).await;
        if v["phase"] == "done" {
            assert!(v["result"]["nodes"].as_u64().unwrap() > 0, "got {v:?}");
            done = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(done, "train job should finish");
    // Autosave wrote the model file.
    assert!(dir.join("default.hsg").exists(), "autosave should persist the model");
}

#[tokio::test]
async fn m6_t6_a_second_job_is_refused_while_one_is_running() {
    let dir = tmp_dir("busy");
    let st = state_with_dir(&dir);
    let text: String = (0..3000)
        .map(|i| format!("t{i} x{i} y{i} z{i}."))
        .collect::<Vec<_>>()
        .join(" ");
    let app = router(st.clone());
    let resp = app
        .oneshot(post(
            "/api/train/start",
            serde_json::json!({ "text": text, "chunk": 256, "threads": 1 }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Immediately try to start another train job — must be refused with 409.
    let app = router(st.clone());
    let resp = app
        .oneshot(post(
            "/api/train/start",
            serde_json::json!({ "text": "more words here", "chunk": 256 }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CONFLICT, "second job should be refused");

    // Stop the running job and wait for the blocking task to wind down so the
    // test runtime is not left with a live background task.
    let _ = router(st.clone())
        .oneshot(post("/api/job/stop", serde_json::json!({})))
        .await
        .unwrap();
    for _ in 0..200 {
        let resp = router(st.clone())
            .oneshot(Request::builder().uri("/api/job").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let v = body_json(resp).await;
        if v["phase"] == "done" || v["phase"] == "error" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
}

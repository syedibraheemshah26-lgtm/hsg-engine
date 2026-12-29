//! Milestone 5 acceptance tests: safe, polite, resumable web crawler.
//!
//! All tests are offline: they exercise the safety defaults, robots parsing,
//! HTML extraction, link filtering and frontier persistence without network.
use hsg_engine::graph::SparseGraph;
use hsg_engine::web::{
    crawl, extract_links, extract_text, CrawlConfig, RobotsRules, DEFAULT_HOSTS, DEFAULT_SEEDS,
};
use url::Url;
fn wikipedia() -> Vec<String> {
    vec!["en.wikipedia.org".to_string()]
}
#[test]
fn m5_t1_crawler_refuses_off_allowlist_and_ip_hosts_without_network() {
    let graph = SparseGraph::<32>::new(7);
    let cfg = CrawlConfig {
        seeds: vec![
            "https://evil.example.com/wiki/Science".to_string(),
            "http://127.0.0.1/wiki/Science".to_string(),
            "file:///etc/passwd".to_string(),
        ],
        allowed_hosts: wikipedia(),
        max_pages: 5,
        delay_ms: 1,
        respect_robots: false,
        ..Default::default()
    };
    let report = crawl(&graph, &cfg);
    // Everything is rejected before any request is made.
    assert_eq!(report.pages_fetched, 0, "must not fetch off-allowlist hosts");
    assert_eq!(report.bytes_downloaded, 0);
    assert_eq!(report.tokens_ingested, 0);
    assert!(report.pages_skipped >= 3, "report: {report:?}");
    assert_eq!(graph.node_count(), 0, "no tokens should be trained");
}
#[test]
fn m5_t2_defaults_are_conservative() {
    let cfg = CrawlConfig::default();
    assert_eq!(cfg.allowed_hosts, DEFAULT_HOSTS);
    assert_eq!(cfg.seeds, DEFAULT_SEEDS);
    assert!(cfg.respect_robots, "robots.txt must be respected by default");
    assert!(cfg.delay_ms >= 1000, "default politeness delay must be >= 1s");
    assert!(cfg.max_pages > 0 && cfg.max_pages <= 100);
    assert!(cfg.max_depth <= 3);
    assert!(cfg.max_page_bytes <= 4 * 1024 * 1024);
    assert!(cfg.max_consecutive_failures > 0);
    assert!(cfg.user_agent.to_ascii_lowercase().contains("hsg-engine"));
    assert!(cfg.seeds.iter().all(|s| s.starts_with("https://en.wikipedia.org/wiki/")));
}
#[test]
fn m5_t3_robots_rules_block_and_allow() {
    let txt = "\
User-agent: *\n\
Disallow: /wiki/Special:\n\
Allow: /wiki/Special:Redirect/\n\
Disallow: /trap/\n\
Crawl-delay: 3\n";
    let r = RobotsRules::parse(txt);
    assert!(!r.is_allowed("/wiki/Special:Random", "hsg-engine"));
    assert!(r.is_allowed("/wiki/Special:Redirect/page/", "hsg-engine"));
    assert!(!r.is_allowed("/trap/anything", "hsg-engine"));
    assert!(r.is_allowed("/wiki/Science", "hsg-engine"));
    assert_eq!(r.crawl_delay_ms("hsg-engine"), Some(3000));
}
#[test]
fn m5_t4_extraction_returns_readable_text_not_markup() {
    let html = r#"<html><head><style>body{}</style><script>alert(1)</script></head>
        <body><div id="mw-content-text"><p>Photosynthesis&nbsp;is the process used by plants.</p>
        <table><tr><td>skip me</td></tr></table>
        <p>It converts light &amp; water into energy &mdash; efficiently.</p>
        <a href="/wiki/Carbon_dioxide">Carbon dioxide</a> is consumed.</div></body></html>"#;
    let text = extract_text(html);
    assert!(text.contains("Photosynthesis is the process used by plants"), "{text}");
    assert!(text.contains("light & water into energy - efficiently"), "{text}");
    assert!(text.contains("Carbon dioxide is consumed"), "{text}");
    for leaked in ["alert(1)", "body{}", "skip me", "<p>", "mw-content-text"] {
        assert!(!text.contains(leaked), "markup leaked: {leaked:?} in {text:?}");
    }
}
#[test]
fn m5_t5_links_are_allowlisted_article_links_only() {
    let html = r##"
        <a href="/wiki/Photosynthesis">x</a>
        <a href="https://en.wikipedia.org/wiki/Chloroplast">y</a>
        <a href="https://en.wikipedia.org/wiki/Wikipedia:Contents">nav</a>
        <a href="https://en.wikipedia.org/wiki/Special:Random">random</a>
        <a href="https://en.wikipedia.org/wiki/Talk:Photosynthesis">talk</a>
        <a href="https://en.wikipedia.org/wiki/Help:Contents">help</a>
        <a href="https://en.wikipedia.org/wiki/File:Leaf.svg">file</a>
        <a href="https://en.wikipedia.org/wiki/Category:Biology">cat</a>
        <a href="https://en.wikipedia.org/wiki/Leaf/Anatomy">subpage</a>
        <a href="https://en.wikipedia.org/wiki/Leaf#Etymology">fragment</a>
        <a href="https://example.com/wiki/Evil">offsite</a>
        <a href="mailto:x@example.com">mail</a>
        <a href="#top">anchor</a>
    "##;
    let base = Url::parse("https://en.wikipedia.org/wiki/Photosynthesis").unwrap();
    let links = extract_links(html, &base, &wikipedia());
    assert_eq!(
        links,
        vec![
            "https://en.wikipedia.org/wiki/Photosynthesis".to_string(),
            "https://en.wikipedia.org/wiki/Chloroplast".to_string(),
            "https://en.wikipedia.org/wiki/Leaf".to_string(),
        ],
        "links: {links:?}"
    );
}
#[test]
fn m5_t6_frontier_resumes_and_grows_the_dataset() {
    let dir = std::env::temp_dir().join(format!("hsg_m5_frontier_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = dir.join("frontier.json");
    // Seed the frontier as if a previous run had already visited a page and
    // queued two more. All hosts are off-allowlist so no network is touched.
    let frontier = serde_json::json!({
        "visited": ["https://en.wikipedia.org/wiki/Photosynthesis"],
        "queue": [
            {"url": "https://offlist.example.com/wiki/A", "depth": 1},
            {"url": "https://offlist.example.com/wiki/B", "depth": 1}
        ]
    });
    std::fs::write(&state, frontier.to_string()).unwrap();
    let graph = SparseGraph::<32>::new(11);
    let cfg = CrawlConfig {
        seeds: vec!["https://en.wikipedia.org/wiki/Photosynthesis".to_string()],
        allowed_hosts: wikipedia(),
        max_pages: 10,
        delay_ms: 1,
        respect_robots: false,
        frontier_path: Some(state.clone()),
        ..Default::default()
    };
    let report = crawl(&graph, &cfg);
    assert_eq!(report.pages_fetched, 0);
    assert_eq!(report.pages_skipped, 2, "queued off-list items skipped: {report:?}");
    assert!(report.visited_total >= 1, "previous visits preserved: {report:?}");
    // Frontier file is updated (still valid JSON with the visited entry).
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&state).unwrap()).unwrap();
    let visited = saved["visited"].as_array().unwrap();
    assert!(visited
        .iter()
        .any(|v| v == "https://en.wikipedia.org/wiki/Photosynthesis"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m5_t7_extraction_strips_navigation_boilerplate() {
    // Article prose survives; navbox / sidebar / references / category chrome
    // and the back-matter sections after "See also" do not leak into text.
    let html = r#"<html><body>
        <div class="sidebar nomobile" role="navigation"><p>NAV SIDEBAR JUNK</p></div>
        <div id="mw-content-text"><div class="mw-parser-output">
        <p>Photosynthesis is the process used by plants to convert light into energy.</p>
        <div class="navbox"><table><tr><td>NAVBOX JUNK</td></tr></table></div>
        <div class="mw-references-wrap"><ol><li>REFERENCE JUNK</li></ol></div>
        <p>Chlorophyll absorbs light in the blue and red bands.</p>
        </div></div>
        <div id="catlinks"><p>Categories: Biology</p></div>
        </body></html>"#;
    let text = extract_text(html);
    assert!(text.contains("Photosynthesis is the process used by plants"), "{text}");
    assert!(text.contains("Chlorophyll absorbs light"), "{text}");
    for leaked in ["NAV SIDEBAR JUNK", "NAVBOX JUNK", "REFERENCE JUNK", "Categories: Biology"] {
        assert!(!text.contains(leaked), "boilerplate leaked: {leaked:?} in {text:?}");
    }
}
#[test]
fn m5_t8_extraction_truncates_at_back_matter_sections() {
    let html = r#"<html><body><div id="mw-content-text">
        <p>Science is a systematic discipline that builds knowledge.</p>
        <h2>See also</h2><ul><li>List of sciences</li></ul>
        <h2>References</h2><p>Citation one.</p>
        </div></body></html>"#;
    let text = extract_text(html);
    assert!(text.contains("Science is a systematic discipline"), "{text}");
    for leaked in ["List of sciences", "Citation one", "References"] {
        assert!(!text.contains(leaked), "back matter leaked: {leaked:?} in {text:?}");
    }
}

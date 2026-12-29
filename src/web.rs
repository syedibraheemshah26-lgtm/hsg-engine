//! Safe, polite, resumable web crawler that grows the training corpus.
//!
//! Safety properties (all enforced by default):
//!   * allowlist-only hosts (never follows links off the allowlist),
//!   * robots.txt compliance (Disallow/Allow/Crawl-delay, cached per host),
//!   * manual redirect handling with per-hop validation (no off-list redirects),
//!   * per-host politeness delay (>= robots Crawl-delay),
//!   * hard caps on pages, depth, links per page, page bytes, consecutive failures,
//!   * http/https only, no IP-literal/private hosts (SSRF guard), no credentials,
//!   * resumable frontier (visited set + queue) so runs accumulate a growing dataset.
//!
//! Nothing here executes page scripts, stores cookies, or sends POST bodies.
use crate::graph::SparseGraph;
use crate::ingest::{ingest_text, IngestConfig};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use url::Url;
pub const DEFAULT_USER_AGENT: &str =
    "HSG-Engine/0.1 (+local research crawler; respects robots.txt)";
pub const DEFAULT_HOSTS: &[&str] = &["en.wikipedia.org"];
pub const DEFAULT_SEEDS: &[&str] = &[
    "https://en.wikipedia.org/wiki/Wikipedia:Contents",
    "https://en.wikipedia.org/wiki/Portal:Contents/Overviews",
];
#[derive(Clone, Debug)]
pub struct CrawlConfig {
    pub seeds: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub max_pages: usize,
    pub max_depth: u32,
    pub delay_ms: u64,
    pub respect_robots: bool,
    pub max_page_bytes: usize,
    pub max_links_per_page: usize,
    pub timeout_ms: u64,
    pub user_agent: String,
    pub frontier_path: Option<PathBuf>,
    pub corpus_dir: Option<PathBuf>,
    pub max_consecutive_failures: usize,
    /// Persist the graph (via the callback supplied to `crawl_with`) every N
    /// fetched pages so a long crawl is continuously checkpointed on disk.
    pub checkpoint_every_pages: usize,
    /// Memory ceiling (bytes) used for autonomous pruning between pages; `0`
    /// disables it. When the graph's memory estimate reaches
    /// `PRUNE_HIGH_WATER_PERMILLE` of this, the crawl prunes down to
    /// `prune_target_permille` of the ceiling before the next page.
    pub memory_ceiling_bytes: u64,
    pub prune_target_permille: u32,
}
impl Default for CrawlConfig {
    fn default() -> Self {
        Self {
            seeds: DEFAULT_SEEDS.iter().map(|s| s.to_string()).collect(),
            allowed_hosts: DEFAULT_HOSTS.iter().map(|s| s.to_string()).collect(),
            max_pages: 25,
            max_depth: 2,
            delay_ms: 1000,
            respect_robots: true,
            max_page_bytes: 2 * 1024 * 1024,
            max_links_per_page: 40,
            timeout_ms: 15_000,
            user_agent: DEFAULT_USER_AGENT.to_string(),
            frontier_path: None,
            corpus_dir: None,
            max_consecutive_failures: 5,
            checkpoint_every_pages: 25,
            memory_ceiling_bytes: 0,
            prune_target_permille: 800,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct CrawlReport {
    pub pages_fetched: usize,
    pub pages_skipped: usize,
    pub pages_failed: usize,
    pub robots_blocked: usize,
    pub links_queued: usize,
    pub bytes_downloaded: u64,
    pub tokens_ingested: usize,
    pub elapsed_ms: u128,
    pub visited_total: usize,
    pub frontier_remaining: usize,
    pub stopped_reason: String,
    /// Number of on-disk graph checkpoints written during the run.
    pub checkpoints_written: usize,
    /// Number of autonomous prunes performed between pages.
    pub auto_prunes: usize,
    /// Edges / nodes dropped by those autonomous prunes.
    pub auto_pruned_edges: usize,
    pub auto_pruned_nodes: usize,
}
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
struct Frontier {
    visited: Vec<String>,
    queue: Vec<QueueItem>,
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct QueueItem {
    url: String,
    depth: u32,
}
// ---------------------------------------------------------------------------
// robots.txt
// ---------------------------------------------------------------------------
#[derive(Clone, Debug, Default)]
struct RobotsGroup {
    agents: Vec<String>,
    rules: Vec<(bool, String)>,
    crawl_delay_ms: Option<u64>,
}
#[derive(Clone, Debug, Default)]
pub struct RobotsRules {
    groups: Vec<RobotsGroup>,
}
impl RobotsRules {
    pub fn parse(text: &str) -> Self {
        let mut groups: Vec<RobotsGroup> = Vec::new();
        let mut current: Option<RobotsGroup> = None;
        let mut last_was_agent = false;
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "user-agent" => {
                    if !last_was_agent {
                        if let Some(g) = current.take() {
                            groups.push(g);
                        }
                        current = Some(RobotsGroup::default());
                    }
                    if let Some(g) = current.as_mut() {
                        g.agents.push(val.to_ascii_lowercase());
                    }
                    last_was_agent = true;
                }
                "disallow" | "allow" | "crawl-delay" => {
                    last_was_agent = false;
                    if let Some(g) = current.as_mut() {
                        match key.as_str() {
                            "disallow" => {
                                if !val.is_empty() {
                                    g.rules.push((false, val.to_string()));
                                }
                            }
                            "allow" => {
                                if !val.is_empty() {
                                    g.rules.push((true, val.to_string()));
                                }
                            }
                            _ => {
                                if let Ok(secs) = val.parse::<f64>() {
                                    g.crawl_delay_ms = Some((secs * 1000.0).round() as u64);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(g) = current.take() {
            groups.push(g);
        }
        Self { groups }
    }
    fn select(&self, ua_token: &str) -> Vec<&RobotsGroup> {
        let token = ua_token.to_ascii_lowercase();
        let exact: Vec<&RobotsGroup> = self
            .groups
            .iter()
            .filter(|g| g.agents.iter().any(|a| a == &token || a.contains(&token)))
            .collect();
        if !exact.is_empty() {
            return exact;
        }
        self.groups
            .iter()
            .filter(|g| g.agents.iter().any(|a| a == "*"))
            .collect()
    }
    /// Longest-match robots rule evaluation (allow wins ties). Default allow.
    pub fn is_allowed(&self, path_and_query: &str, ua_token: &str) -> bool {
        let mut best: Option<(usize, bool)> = None;
        for g in self.select(ua_token) {
            for (allow, pat) in &g.rules {
                if rule_matches(pat, path_and_query) {
                    let len = pat.len();
                    let replace = match best {
                        None => true,
                        Some((bl, ba)) => len > bl || (len == bl && *allow && !ba),
                    };
                    if replace {
                        best = Some((len, *allow));
                    }
                }
            }
        }
        best.map(|(_, allow)| allow).unwrap_or(true)
    }
    pub fn crawl_delay_ms(&self, ua_token: &str) -> Option<u64> {
        self.select(ua_token).iter().filter_map(|g| g.crawl_delay_ms).max()
    }
}
fn rule_matches(pattern: &str, path: &str) -> bool {
    let (pat, anchored) = match pattern.strip_suffix('$') {
        Some(p) => (p, true),
        None => (pattern, false),
    };
    let parts: Vec<&str> = pat.split('*').collect();
    let mut pos = 0usize;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        let rest = match path.get(pos..) {
            Some(r) => r,
            None => return false,
        };
        if i == 0 {
            if !rest.starts_with(part) {
                return false;
            }
            pos += part.len();
        } else if i == parts.len() - 1 && anchored {
            if path.len() < pos + part.len() || !path.ends_with(part) {
                return false;
            }
            pos = path.len();
        } else {
            match rest.find(part) {
                Some(idx) => pos += idx + part.len(),
                None => return false,
            }
        }
    }
    if anchored && pos != path.len() {
        return false;
    }
    true
}
// ---------------------------------------------------------------------------
// URL safety + HTML extraction
// ---------------------------------------------------------------------------
fn host_allowed(url: &Url, allowed_hosts: &[String]) -> bool {
    if !matches!(url.scheme(), "http" | "https") {
        return false;
    }
    // Reject IP literals and obviously-local hostnames (SSRF guard).
    if matches!(url.host(), Some(url::Host::Ipv4(_)) | Some(url::Host::Ipv6(_))) {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".local") || host.ends_with(".internal") {
        return false;
    }
    allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(&host))
}
fn is_article_link(url: &Url) -> bool {
    let path = url.path();
    if !path.starts_with("/wiki/") {
        return false;
    }
    let rest = &path["/wiki/".len()..];
    if rest.is_empty() || rest.contains('/') {
        return false;
    }
    // Skip non-article namespaces (Wikipedia:, Portal:, Special:, ...).
    if let Some((prefix, _)) = rest.split_once(':') {
        let p = prefix.to_ascii_lowercase().replace('_', " ");
        const SKIP: &[&str] = &[
            "wikipedia", "portal", "special", "help", "file", "image", "talk", "user",
            "user talk", "category", "template", "template talk", "draft", "module",
            "mediawiki", "mediawiki talk", "wikipedia talk", "portal talk", "category talk",
        ];
        if SKIP.iter().any(|s| s == &p) {
            return false;
        }
    }
    true
}
/// Find the closing `>` of a tag starting at `start`, ignoring `>` inside
/// quoted attribute values (Parsoid emits JSON in `data-mw='...'` with `>`).
fn find_tag_end(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}
/// Extract readable text from an HTML document.
pub fn extract_text(html: &str) -> String {
    // Prefer the Wikipedia article body when present.
    let mut body: &str = html;
    for marker in ["id=\"mw-content-text\"", "<article", "<main"] {
        if let Some(idx) = find_ci(body, marker) {
            // Start after the enclosing tag so its attributes never leak as text.
            match find_tag_end(body, idx.saturating_sub(1)) {
                Some(gt) => body = &body[gt + 1..],
                None => body = &body[idx..],
            }
            break;
        }
    }
    let mut out = String::with_capacity(body.len() / 2);
    let mut i = 0usize;
    let bytes = body.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Comment?
            if body[i..].starts_with("<!--") {
                if let Some(end) = body[i + 4..].find("-->") {
                    i = i + 4 + end + 3;
                    continue;
                }
                break;
            }
            // Skip Wikipedia/MediaWiki boilerplate blocks (navigation boxes,
            // sidebars, reference lists, category links) so they never leak
            // into the ingested prose.
            if let Some(end) = skip_boilerplate_block(body, i) {
                i = end;
                continue;
            }
            // Skip script/style/noscript/svg/table blocks entirely.
            if let Some(tag) = skip_block_tag(body, i) {
                if let Some(close) = find_ci(&body[i..], &format!("</{}", tag)) {
                    if let Some(gt) = find_tag_end(body, i + close) {
                        i = gt + 1;
                        continue;
                    }
                }
                break;
            }
            // Closing/opening tag: scan to its real '>' (attribute-aware).
            if let Some(gt) = find_tag_end(body, i) {
                let tag_slice = &body[i + 1..gt];
                let name = tag_name(tag_slice);
                if is_block_tag(name) {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i = gt + 1;
                continue;
            }
            break;
        }
        // Plain text run up to next '<'.
        let next = body[i..].find('<').map(|p| i + p).unwrap_or(body.len());
        out.push_str(&decode_entities(&body[i..next]));
        i = next;
    }
    let collapsed = collapse_whitespace(&out);
    truncate_trailing_sections(&collapsed)
}

/// Section headings that mark the end of an article's prose (back-matter:
/// link lists, footnotes, citation lists). Once one of these appears as a
/// standalone line, everything after it is navigation/reference chrome.
const TRAILING_SECTION_HEADINGS: &[&str] = &[
    "See also",
    "Notes",
    "References",
    "External links",
    "Further reading",
    "Bibliography",
    "Citations",
    "Sources",
];

/// Cut the extracted text at the first standalone trailing-section heading.
/// A heading is matched only when the whole trimmed line equals the heading
/// (case-insensitive), so a prose sentence that merely starts with "Notes" is
/// not mistaken for a section break.
fn truncate_trailing_sections(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let t = line.trim();
        if TRAILING_SECTION_HEADINGS
            .iter()
            .any(|h| t.eq_ignore_ascii_case(h))
        {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Boilerplate element classes/ids that carry navigation chrome rather than
/// article prose. Matched against the opening tag's `class="..."` or `id="..."`
/// attribute text (lowercased).
const BOILERPLATE_MARKERS: &[&str] = &[
    "navbox",
    "sidebar",
    "mw-references",
    "references",
    "reflist",
    "catlinks",
    "printfooter",
    "mw-editsection",
    "mw-jump-link",
    "mw-navigation",
    "mw-panel",
    "mw-head",
    "toc",
    "thumb",
    "gallery",
];

/// If the `<div>` (or `<table>`/`<ol>`/`<ul>`) opening at `i` carries a
/// boilerplate class/id, return the byte offset just past its matching close
/// tag; otherwise `None`. Nesting is handled by counting same-name open/close
/// tags so a navbox containing divs is skipped whole.
fn skip_boilerplate_block(body: &str, i: usize) -> Option<usize> {
    let rest = body.get(i..)?;
    if !rest.starts_with('<') || rest.starts_with("</") || rest.starts_with("<!") {
        return None;
    }
    let gt = find_tag_end(body, i)?;
    let tag_slice = &body[i + 1..gt];
    let name = tag_name(tag_slice).to_ascii_lowercase();
    if !matches!(name.as_str(), "div" | "table" | "ol" | "ul" | "section" | "aside") {
        return None;
    }
    // Match against the opening tag's class / id attribute values only.
    let open_l = body[i..=gt].to_ascii_lowercase();
    let marked = BOILERPLATE_MARKERS.iter().any(|m| {
        let needle = *m;
        for attr in ["class=\"", "id=\""] {
            let mut from = 0usize;
            while let Some(p) = open_l[from..].find(attr) {
                let start = from + p + attr.len();
                let end = open_l[start..].find('"').map(|e| start + e).unwrap_or(open_l.len());
                // A class token matches when it equals the marker or (for
                // longer markers) carries it as a prefix, so `mw-references-wrap`
                // matches `mw-references` and `navbox-inner` matches `navbox`.
                // Short markers (`toc`, `thumb`) match exactly to avoid
                // over-matching unrelated class names.
                if open_l[start..end].split_whitespace().any(|tok| {
                    tok == needle || (needle.len() >= 6 && tok.starts_with(needle))
                }) {
                    return true;
                }
                from = end;
            }
        }
        false
    });
    if !marked {
        return None;
    }
    // Count nested same-name tags to find the matching close.
    let open_needle = format!("<{}", name);
    let close_needle = format!("</{}", name);
    let mut depth = 1usize;
    let mut pos = gt + 1;
    while pos < body.len() {
        let next_open = find_ci(&body[pos..], &open_needle).map(|p| pos + p);
        let next_close = find_ci(&body[pos..], &close_needle).map(|p| pos + p);
        let (which, at) = match (next_open, next_close) {
            (Some(o), Some(c)) => {
                if o < c { (true, o) } else { (false, c) }
            }
            (Some(o), None) => (true, o),
            (None, Some(c)) => (false, c),
            (None, None) => break,
        };
        if which {
            // Ignore self-closing or attribute-embedded matches by requiring the
            // next char to be '>' or whitespace.
            let after = body.as_bytes().get(at + open_needle.len()).copied();
            if matches!(after, Some(b'>') | Some(b' ') | Some(b'\n') | Some(b'\t') | Some(b'/')) {
                depth += 1;
            }
            pos = at + open_needle.len();
        } else {
            depth -= 1;
            if let Some(cgt) = find_tag_end(body, at) {
                pos = cgt + 1;
            } else {
                return Some(body.len());
            }
            if depth == 0 {
                return Some(pos);
            }
        }
    }
    Some(body.len())
}
fn skip_block_tag(body: &str, i: usize) -> Option<&'static str> {
    for tag in ["script", "style", "noscript", "svg", "table", "nav", "footer", "header"] {
        let needle = format!("<{}", tag);
        if let Some(slice) = body.get(i..i + needle.len()) {
            if slice.eq_ignore_ascii_case(&needle) {
                // Ensure it is really the tag (next char is '>' or whitespace or '/').
                let after = body.as_bytes().get(i + needle.len()).copied();
                if matches!(after, Some(b'>') | Some(b' ') | Some(b'\n') | Some(b'\t') | Some(b'/')) {
                    return Some(tag);
                }
            }
        }
    }
    None
}
fn tag_name(tag_slice: &str) -> &str {
    let s = tag_slice.trim_start_matches('/').trim();
    let end = s
        .find(|c: char| c.is_whitespace() || c == '/' || c == '>')
        .unwrap_or(s.len());
    &s[..end]
}
fn is_block_tag(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "p" | "div" | "section" | "li" | "ul" | "ol" | "h1" | "h2" | "h3" | "h4" | "h5"
            | "h6" | "br" | "tr" | "td" | "th" | "blockquote" | "pre" | "article" | "main"
            | "aside" | "figcaption" | "dl" | "dt" | "dd"
    )
}
fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    let mut line = String::new();
    let flush = |line: &mut String, out: &mut String| {
        let t = line.trim();
        if t.chars().count() >= 3 {
            out.push_str(t);
            out.push('\n');
        }
        line.clear();
    };
    for ch in s.chars() {
        match ch {
            '\n' => {
                flush(&mut line, &mut out);
                prev_space = false;
            }
            c if c.is_whitespace() => {
                if !prev_space {
                    line.push(' ');
                    prev_space = true;
                }
            }
            c => {
                line.push(c);
                prev_space = false;
            }
        }
    }
    flush(&mut line, &mut out);
    out
}
/// Decode common HTML entities (numeric + named subset).
pub fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = s[i..].find(';') {
                if semi > 1 && semi <= 10 {
                    let ent = &s[i + 1..i + semi];
                    let decoded: Option<String> = if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).map(|c| c.to_string())
                    } else if let Some(dec) = ent.strip_prefix('#') {
                        dec.parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string())
                    } else {
                        match ent {
                            "amp" => Some("&".into()),
                            "lt" => Some("<".into()),
                            "gt" => Some(">".into()),
                            "quot" => Some("\"".into()),
                            "apos" => Some("'".into()),
                            "nbsp" => Some(" ".into()),
                            "ndash" => Some("-".into()),
                            "mdash" => Some("-".into()),
                            "hellip" => Some("...".into()),
                            "lsquo" | "rsquo" => Some("'".into()),
                            "ldquo" | "rdquo" => Some("\"".into()),
                            _ => None,
                        }
                    };
                    if let Some(d) = decoded {
                        out.push_str(&d);
                        i += semi + 1;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}
/// Read the `href` attribute value from the inside of an `<a ...>` tag.
fn href_of_tag(tag_inner: &str) -> Option<String> {
    let bytes = tag_inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Skip whitespace and a leading "a" tag name.
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'>' {
            i += 1;
        }
        let name = &tag_inner[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let quote = bytes[i];
        let value: &str;
        if quote == b'"' || quote == b'\'' {
            let start = i + 1;
            let end = tag_inner[start..].find(quote as char).map(|e| start + e)?;
            value = &tag_inner[start..end];
            i = end + 1;
        } else {
            let start = i;
            let end = tag_inner[start..]
                .find(|c: char| c.is_whitespace() || c == '>')
                .map(|e| start + e)
                .unwrap_or(bytes.len());
            value = &tag_inner[start..end];
            i = end;
        }
        if name.eq_ignore_ascii_case("href") {
            return Some(value.trim().to_string());
        }
    }
    None
}

/// Extract allowlisted article links from `html`, resolved against `base`.
/// Scans real `<a>` tags only (never `href=` inside JSON attributes).
pub fn extract_links(html: &str, base: &Url, allowed_hosts: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while let Some(rel) = html[i..].find('<') {
        let start = i + rel;
        let rest = &html[start..];
        let is_anchor = rest.len() > 2
            && rest.as_bytes()[1].eq_ignore_ascii_case(&b'a')
            && matches!(rest.as_bytes()[2], b' ' | b'\t' | b'\n' | b'\r' | b'>');
        if !is_anchor {
            i = start + 1;
            continue;
        }
        let Some(gt) = find_tag_end(html, start) else { break };
        let tag_inner = &html[start + 1..gt];
        i = gt + 1;
        let Some(href) = href_of_tag(tag_inner) else { continue };
        if href.is_empty()
            || href.starts_with('#')
            || href.starts_with("mailto:")
            || !(href.starts_with('/') || href.starts_with("http") || href.starts_with("//"))
        {
            continue;
        }
        let Ok(url) = base.join(&href) else { continue };
        if !host_allowed(&url, allowed_hosts) || !is_article_link(&url) {
            continue;
        }
        let mut clean = url.clone();
        clean.set_fragment(None);
        let s = clean.to_string();
        if seen.insert(s.clone()) {
            out.push(s);
        }
    }
    out
}
fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return None;
    }
    let first = n[0].to_ascii_lowercase();
    let mut i = 0usize;
    while i + n.len() <= h.len() {
        if h[i].to_ascii_lowercase() == first
            && h[i..i + n.len()]
                .iter()
                .zip(n)
                .all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
        {
            return Some(i);
        }
        i += 1;
    }
    None
}
fn fnv1a64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
// ---------------------------------------------------------------------------
// Crawler
// ---------------------------------------------------------------------------
fn load_frontier(path: &Path) -> Option<Frontier> {
    let data = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&data).ok()
}
fn save_frontier(path: &Path, frontier: &Frontier) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_string(frontier).unwrap_or_else(|_| "{}".into());
    std::fs::write(path, json)
}
fn write_corpus_page(dir: &Path, url: &str, text: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let name = format!("{:016x}.txt", fnv1a64(url));
    std::fs::write(dir.join(&name), text)?;
    let index = dir.join("index.tsv");
    let line = format!("{}\t{}\t{}\n", name, text.len(), url.replace('\t', " "));
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(index)?;
    f.write_all(line.as_bytes())
}
/// Run a bounded, polite crawl and train the graph on every fetched page.
pub fn crawl<const WORDS: usize>(graph: &SparseGraph<WORDS>, cfg: &CrawlConfig) -> CrawlReport {
    crawl_controlled(graph, cfg, None)
}

/// Like [`crawl`] but polls an optional [`Control`] before each page so a
/// long crawl can be paused or stopped; the frontier is still saved on exit.
pub fn crawl_controlled<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    cfg: &CrawlConfig,
    ctl: Option<&crate::job::Control>,
) -> CrawlReport {
    crawl_with(graph, cfg, ctl, None)
}

/// Between-pages memory guard. When the process footprint (graph estimate plus
/// the shared subword cache, which pruning cannot reclaim) reaches 90% of
/// `cfg.memory_ceiling_bytes`, prune the graph down to
/// `cfg.prune_target_permille` of the ceiling. Returns `Some((edges, nodes))`
/// when a prune ran, `None` otherwise.
/// True when the process footprint has reached the configured prune
/// high-water mark. Shared by the compaction step and pruning so both trigger
/// on the same signal.
fn over_high_water<const WORDS: usize>(graph: &SparseGraph<WORDS>, cfg: &CrawlConfig) -> bool {
    if cfg.memory_ceiling_bytes == 0 {
        return false;
    }
    let used = graph.estimated_bytes() + crate::subword::cache_bytes();
    crate::memory::over_high_water(
        used,
        cfg.memory_ceiling_bytes,
        crate::memory::PRUNE_HIGH_WATER_PERMILLE,
    )
}
pub fn prune_if_over_high_water<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    cfg: &CrawlConfig,
) -> Option<(usize, usize)> {
    if cfg.memory_ceiling_bytes == 0 {
        return None;
    }
    let used = graph.estimated_bytes() + crate::subword::cache_bytes();
    if !crate::memory::over_high_water(
        used,
        cfg.memory_ceiling_bytes,
        crate::memory::PRUNE_HIGH_WATER_PERMILLE,
    ) {
        return None;
    }
    let target =
        cfg.memory_ceiling_bytes * cfg.prune_target_permille.min(1000) as u64 / 1000;
    Some(graph.prune(target))
}

/// Full-featured crawl entry point. In addition to pause/stop control it accepts
/// `on_checkpoint`, invoked every `cfg.checkpoint_every_pages` fetched pages so
/// the caller can persist the graph to disk incrementally. Between pages, if
/// the graph's memory estimate reaches 90% of `cfg.memory_ceiling_bytes`, the
/// crawl autonomously prunes low-weight edges / cold nodes down to the target
/// before fetching the next page.
pub fn crawl_with<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    cfg: &CrawlConfig,
    ctl: Option<&crate::job::Control>,
    on_checkpoint: Option<&dyn Fn()>,
) -> CrawlReport {
    let started = Instant::now();
    let mut report = CrawlReport::default();
    let ua_token = cfg
        .user_agent
        .split(['/', ' ', '(', ';'])
        .next()
        .unwrap_or("hsg-engine")
        .to_ascii_lowercase();
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_millis(cfg.timeout_ms.min(10_000)))
        .timeout_read(Duration::from_millis(cfg.timeout_ms))
        .redirects(0) // we validate each redirect hop ourselves
        .user_agent(&cfg.user_agent)
        .build();
    let mut frontier = cfg
        .frontier_path
        .as_ref()
        .and_then(|p| load_frontier(p))
        .unwrap_or_default();
    let mut visited: HashSet<String> = frontier.visited.iter().cloned().collect();
    let mut queue: VecDeque<QueueItem> = frontier.queue.drain(..).collect();
    if queue.is_empty() {
        for seed in &cfg.seeds {
            queue.push_back(QueueItem {
                url: seed.clone(),
                depth: 0,
            });
        }
    }
    let mut robots_cache: HashMap<String, Option<RobotsRules>> = HashMap::new();
    let mut last_hit: HashMap<String, Instant> = HashMap::new();
    let mut consecutive_failures = 0usize;
    let mut pages_done = 0usize;
    if let Some(c) = ctl {
        c.set_total(cfg.max_pages as u64);
    }
    while pages_done < cfg.max_pages {
        if let Some(c) = ctl {
            if c.wait_if_paused() {
                report.stopped_reason = "stopped".into();
                break;
            }
        }
        let Some(item) = queue.pop_front() else {
            report.stopped_reason = "frontier_empty".into();
            break;
        };
        if visited.contains(&item.url) {
            report.pages_skipped += 1;
            continue;
        }
        if item.depth > cfg.max_depth {
            report.pages_skipped += 1;
            continue;
        }
        let Ok(url) = Url::parse(&item.url) else {
            report.pages_skipped += 1;
            continue;
        };
        if !host_allowed(&url, &cfg.allowed_hosts) {
            report.pages_skipped += 1;
            continue;
        }
        let host = url.host_str().unwrap_or("").to_ascii_lowercase();
        let path_q = match url.query() {
            Some(q) => format!("{}?{}", url.path(), q),
            None => url.path().to_string(),
        };
        // robots.txt (fetched + cached once per host)
        if cfg.respect_robots && !robots_cache.contains_key(&host) {
            let origin = format!("{}://{}", url.scheme(), host);
            let rules = fetch_robots(&agent, &origin, &cfg.user_agent);
            robots_cache.insert(host.clone(), rules);
        }
        let (blocked, robots_delay) = match robots_cache.get(&host).and_then(|r| r.as_ref()) {
            Some(r) => (
                !r.is_allowed(&path_q, &ua_token),
                r.crawl_delay_ms(&ua_token).unwrap_or(0),
            ),
            None => (false, 0),
        };
        if blocked {
            report.robots_blocked += 1;
            continue;
        }
        let delay_ms = cfg.delay_ms.max(robots_delay);
        if let Some(prev) = last_hit.get(&host) {
            let elapsed = prev.elapsed();
            let need = Duration::from_millis(delay_ms);
            if elapsed < need {
                std::thread::sleep(need - elapsed);
            }
        }
        last_hit.insert(host.clone(), Instant::now());
        match fetch_page(&agent, &url, cfg) {
            Ok((final_url, body)) => {
                consecutive_failures = 0;
                visited.insert(item.url.clone());
                pages_done += 1;
                if let Some(c) = ctl {
                    c.add(1);
                }
                report.pages_fetched += 1;
                report.bytes_downloaded += body.len() as u64;
                let text = if final_url.path().ends_with(".txt") {
                    body.clone()
                } else {
                    extract_text(&body)
                };
                if !text.trim().is_empty() {
                    let icfg = IngestConfig {
                        threads: 1,
                        chunk_tokens: 2048,
                    };
                    let r = ingest_text(graph, &text, &icfg);
                    report.tokens_ingested += r.tokens;
                }
                if let Some(dir) = &cfg.corpus_dir {
                    let _ = write_corpus_page(dir, &item.url, &text);
                }
                let links = if final_url.path().ends_with(".txt") {
                    Vec::new()
                } else {
                    extract_links(&body, &final_url, &cfg.allowed_hosts)
                };
                for link in links.into_iter().take(cfg.max_links_per_page) {
                    if !visited.contains(&link) {
                        queue.push_back(QueueItem {
                            url: link,
                            depth: item.depth + 1,
                        });
                        report.links_queued += 1;
                    }
                }
                // Autonomous memory guard: once the footprint reaches the
                // high-water mark, first drop redundant cross-sentence context
                // nodes (duplicates of a sentence-local node that already
                // yields the same successor), then fall back to pruning
                // low-weight edges / cold nodes.
                if over_high_water(graph, cfg) {
                    let (_, ctx_nodes) = graph.compact_context_nodes();
                    if ctx_nodes > 0 {
                        report.auto_pruned_nodes += ctx_nodes;
                    }
                }
                if let Some((e, n)) = prune_if_over_high_water(graph, cfg) {
                    report.auto_prunes += 1;
                    report.auto_pruned_edges += e;
                    report.auto_pruned_nodes += n;
                }
                // Streaming checkpoint every N pages: the callback persists the
                // graph to disk without building a full snapshot in memory.
                if let Some(cb) = on_checkpoint {
                    if cfg.checkpoint_every_pages > 0
                        && pages_done % cfg.checkpoint_every_pages == 0
                    {
                        cb();
                        report.checkpoints_written += 1;
                    }
                }
            }
            Err(e) => {
                report.pages_failed += 1;
                consecutive_failures += 1;
                eprintln!("crawl: failed {} ({e})", item.url);
                if consecutive_failures >= cfg.max_consecutive_failures {
                    report.stopped_reason = format!("circuit_breaker after {consecutive_failures} failures");
                    break;
                }
            }
        }
    }
    if pages_done >= cfg.max_pages {
        report.stopped_reason = "max_pages".into();
    }
    if report.stopped_reason.is_empty() {
        report.stopped_reason = "done".into();
    }
    // Final context-node compaction: the graph is quiescent here, so a single
    // pass reclaims every redundant cross-sentence context duplicate.
    let (_, ctx_nodes) = graph.compact_context_nodes();
    report.auto_pruned_nodes += ctx_nodes;
    report.visited_total = visited.len();
    report.frontier_remaining = queue.len();
    report.elapsed_ms = started.elapsed().as_millis();
    if let Some(path) = &cfg.frontier_path {
        let saved = Frontier {
            visited: visited.into_iter().collect(),
            queue: queue.into_iter().collect(),
        };
        if let Err(e) = save_frontier(path, &saved) {
            eprintln!("crawl: could not save frontier {}: {e}", path.display());
        }
    }
    report
}
fn fetch_robots(agent: &ureq::Agent, origin: &str, ua: &str) -> Option<RobotsRules> {
    let url = format!("{origin}/robots.txt");
    match agent.get(&url).set("User-Agent", ua).call() {
        Ok(resp) => {
            let text = resp.into_string().ok()?;
            Some(RobotsRules::parse(&text))
        }
        // 4xx robots.txt => no restrictions; transport errors => treat as none.
        Err(_) => None,
    }
}
fn fetch_page(agent: &ureq::Agent, url: &Url, cfg: &CrawlConfig) -> Result<(Url, String), String> {
    let mut current = url.clone();
    for _hop in 0..5 {
        if !host_allowed(&current, &cfg.allowed_hosts) {
            return Err(format!("host not allowlisted: {}", current));
        }
        let resp = match agent.get(current.as_str()).call() {
            Ok(r) => r,
            Err(ureq::Error::Status(code, _)) => return Err(format!("http {code}")),
            Err(ureq::Error::Transport(t)) => return Err(format!("transport: {t}")),
        };
        // With `redirects(0)` ureq returns 3xx as Ok: follow it manually,
        // validating the hop against the allowlist before continuing.
        let status = resp.status();
        if (300..400).contains(&status) {
            let loc = resp
                .header("location")
                .ok_or_else(|| format!("redirect {status} without location"))?;
            let next = current.join(loc).map_err(|e| format!("bad redirect: {e}"))?;
            if !host_allowed(&next, &cfg.allowed_hosts) {
                return Err(format!("redirect to non-allowlisted host: {next}"));
            }
            current = next;
            continue;
        }
        let ct = resp.content_type().to_ascii_lowercase();
        if !(ct.starts_with("text/html") || ct.starts_with("text/plain")) {
            return Err(format!("unsupported content-type: {ct}"));
        }
        let mut buf = Vec::new();
        let mut reader = resp.into_reader().take(cfg.max_page_bytes as u64);
        reader
            .read_to_end(&mut buf)
            .map_err(|e| format!("read: {e}"))?;
        let body = String::from_utf8_lossy(&buf).into_owned();
        return Ok((current, body));
    }
    Err("too many redirects".into())
}
// ---------------------------------------------------------------------------
// Tests (no network)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn robots_parses_disallow_allow_and_delay() {
        let txt = "User-agent: *\nDisallow: /wiki/Special:\nAllow: /wiki/Special:Redirect/\nCrawl-delay: 2\n";
        let r = RobotsRules::parse(txt);
        assert!(!r.is_allowed("/wiki/Special:Random", "hsg-engine"));
        assert!(r.is_allowed("/wiki/Special:Redirect/page/", "hsg-engine"));
        assert!(r.is_allowed("/wiki/Science", "hsg-engine"));
        assert_eq!(r.crawl_delay_ms("hsg-engine"), Some(2000));
    }
    #[test]
    fn robots_most_specific_agent_group_wins() {
        let txt = "User-agent: *\nDisallow: /\n\nUser-agent: HSG-Engine\nAllow: /wiki/\n";
        let r = RobotsRules::parse(txt);
        assert!(r.is_allowed("/wiki/Science", "hsg-engine"));
        // A different bot still gets the wildcard disallow.
        assert!(!r.is_allowed("/wiki/Science", "otherbot"));
    }
    #[test]
    fn robots_wildcard_and_anchor() {
        assert!(rule_matches("/trap/", "/trap/foo"));
        assert!(!rule_matches("/trap/", "/wiki/trap"));
        assert!(rule_matches("/wiki/*/private", "/wiki/a/b/private"));
        assert!(rule_matches("/wiki/Special:$", "/wiki/Special:"));
        assert!(!rule_matches("/wiki/Special:$", "/wiki/Special:Random"));
    }
    #[test]
    fn url_safety_rejects_non_allowlisted_and_ip_hosts() {
        let allowed = vec!["en.wikipedia.org".to_string()];
        let ok = Url::parse("https://en.wikipedia.org/wiki/Science").unwrap();
        assert!(host_allowed(&ok, &allowed));
        let off = Url::parse("https://evil.example.com/wiki/Science").unwrap();
        assert!(!host_allowed(&off, &allowed));
        let ip = Url::parse("http://127.0.0.1/wiki/Science").unwrap();
        assert!(!host_allowed(&ip, &allowed));
        let file = Url::parse("file:///etc/passwd").unwrap();
        assert!(!host_allowed(&file, &allowed));
    }
    #[test]
    fn article_link_filter_skips_namespaces_and_subpages() {
        let allowed = vec!["en.wikipedia.org".to_string()];
        let html = r#"<a href="/wiki/Science">S</a>
            <a href="/wiki/Wikipedia:Contents">c</a>
            <a href="/wiki/Special:Random">r</a>
            <a href="/wiki/Talk:Science">t</a>
            <a href="/wiki/Physics">p</a>
            <a href="https://en.wikipedia.org/wiki/Chemistry#History">ch</a>
            <a href="https://example.com/wiki/Bad">bad</a>"#;
        let base = Url::parse("https://en.wikipedia.org/wiki/Science").unwrap();
        let links = extract_links(html, &base, &allowed);
        assert_eq!(
            links,
            vec![
                "https://en.wikipedia.org/wiki/Science".to_string(),
                "https://en.wikipedia.org/wiki/Physics".to_string(),
                "https://en.wikipedia.org/wiki/Chemistry".to_string(),
            ]
        );
    }
    #[test]
    fn html_extraction_strips_scripts_and_entities() {
        let html = r#"<html><body><div id="mw-content-text">
            <p>Science&nbsp;is a <b>systematic</b> enterprise.</p>
            <script>var x = "<p>NOT TEXT</p>";</script>
            <style>.a{color:red}</style>
            <p>It builds &amp; organizes knowledge &mdash; reliably.</p>
        </div></body></html>"#;
        let text = extract_text(html);
        assert!(text.contains("systematic enterprise"), "{text}");
        assert!(text.contains("builds & organizes knowledge"), "{text}");
        assert!(!text.contains("NOT TEXT"), "{text}");
        assert!(!text.contains("color:red"), "{text}");
    }
    #[test]
    fn frontier_round_trips_through_json() {
        let dir = std::env::temp_dir().join(format!("hsg_web_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("frontier.json");
        let f = Frontier {
            visited: vec!["https://en.wikipedia.org/wiki/Science".into()],
            queue: vec![QueueItem {
                url: "https://en.wikipedia.org/wiki/Physics".into(),
                depth: 1,
            }],
        };
        save_frontier(&path, &f).unwrap();
        let back = load_frontier(&path).unwrap();
        assert_eq!(back.visited, f.visited);
        assert_eq!(back.queue.len(), 1);
        assert_eq!(back.queue[0].depth, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn corpus_page_writes_unique_files_and_index() {
        let dir = std::env::temp_dir().join(format!("hsg_corpus_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_corpus_page(&dir, "https://en.wikipedia.org/wiki/Science", "hello world").unwrap();
        write_corpus_page(&dir, "https://en.wikipedia.org/wiki/Physics", "second page").unwrap();
        let index = std::fs::read_to_string(dir.join("index.tsv")).unwrap();
        assert_eq!(index.lines().count(), 2);
        let entries = std::fs::read_dir(&dir).unwrap().count();
        assert!(entries >= 3); // two pages + index
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn tag_scan_ignores_gt_inside_quoted_attributes() {
        // Parsoid emits JSON with ">" inside single-quoted data-mw attributes.
        let html = r#"<div id="mw-content-text"><a href="/wiki/Science" data-mw='{"parts":[{"template":{"target":{"wt":"x"},"params":{"a":{"wt":"<b>"}}}}]}'>Science</a> text after</div>"#;
        let text = extract_text(html);
        assert!(text.contains("Science text after"), "{text}");
        assert!(!text.contains("parts"), "leaked JSON into text: {text}");
        let base = Url::parse("https://en.wikipedia.org/wiki/Science").unwrap();
        let links = extract_links(html, &base, &["en.wikipedia.org".to_string()]);
        assert_eq!(links, vec!["https://en.wikipedia.org/wiki/Science".to_string()]);
    }
    #[test]
    fn link_extraction_only_uses_real_anchor_tags() {
        // href= inside an attribute value must not be treated as a link.
        let html = r#"<div data-x='<a href="auth.wikimedia.org">'><a href="/wiki/Physics">P</a></div>"#;
        let base = Url::parse("https://en.wikipedia.org/wiki/Science").unwrap();
        let links = extract_links(html, &base, &["en.wikipedia.org".to_string()]);
        assert_eq!(links, vec!["https://en.wikipedia.org/wiki/Physics".to_string()]);
    }

    #[test]
    fn high_water_guard_prunes_only_when_ceiling_is_approached() {
        use crate::graph::SparseGraph;
        use crate::ingest::{ingest_text, IngestConfig};
        let graph = SparseGraph::<32>::new(11);
        let text = (0..80)
            .map(|i| format!("Alice owns a red car number {i}. Bob owns a blue bike {i}."))
            .collect::<Vec<_>>()
            .join(" ");
        ingest_text(&graph, &text, &IngestConfig::default());
        let before = graph.estimated_bytes();
        assert!(before > 0);
        // Ceiling far above current footprint: guard stays idle.
        let idle = CrawlConfig {
            memory_ceiling_bytes: before * 10,
            ..Default::default()
        };
        assert!(prune_if_over_high_water(&graph, &idle).is_none());
        assert_eq!(graph.estimated_bytes(), before);
        // Ceiling at 50% of the footprint: guard prunes down to target.
        let tight = CrawlConfig {
            memory_ceiling_bytes: before / 2,
            prune_target_permille: 400,
            ..Default::default()
        };
        let (edges, nodes) = prune_if_over_high_water(&graph, &tight).expect("must prune");
        assert!(edges > 0 || nodes > 0);
        assert!(graph.estimated_bytes() <= before / 2);
        // Zero ceiling disables the guard entirely.
        let off = CrawlConfig {
            memory_ceiling_bytes: 0,
            ..Default::default()
        };
        assert!(prune_if_over_high_water(&graph, &off).is_none());
    }

    #[test]
    fn estimated_bytes_includes_lsh_and_strings() {
        use crate::graph::SparseGraph;
        use crate::ingest::{ingest_text, IngestConfig};
        let graph = SparseGraph::<32>::new(13);
        let empty = graph.estimated_bytes();
        ingest_text(
            &graph,
            "the quick brown fox jumps over the lazy dog. the quick brown fox sleeps.",
            &IngestConfig::default(),
        );
        let full = graph.estimated_bytes();
        // More than nodes+edges: LSH buckets, adjacency lists and strings are counted.
        let nodes_edges_only = graph.node_count() as u64 * (32 * 8 + 96)
            + graph.edge_count() as u64 * 72;
        assert!(
            full > nodes_edges_only,
            "estimate must include LSH/adjacency/strings: {full} vs {nodes_edges_only}"
        );
        assert!(full > empty);
    }
}
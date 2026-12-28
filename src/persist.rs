//! Binary `.hsg` model snapshots via serde + bincode, plus a simple
//! disk-backed cold-edge spill file.
//!
//! The `.hsg` format:
//!   magic  : b"HSG1"        (4 bytes)
//!   version: u32 LE         (1 / 2 / 3)
//!   header : bincode(SnapshotHeader)  (v1: words, seed, label;
//!                                      v2: + nodes, edges;
//!                                      v3: + epoch)
//!   payload: bincode(GraphSnapshot<WORDS>)   (v3: edges carry schema + epoch)
//!
//! Older versions migrate on load: v1/v2 payloads decode through
//! `GraphSnapshotLegacy` and are upgraded to v3 (edges get `SchemaMask::NONE`
//! and epoch 1, the graph epoch becomes 1). v1 and v2 remain readable.

use crate::graph::{
    EdgeSnapshot, GraphSnapshot, GraphSnapshotLegacy, NodeSnapshot, SparseGraph,
    TemporalStateSnapshot,
};
use crate::hypervector::HyperVector;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

pub const HSG_MAGIC: &[u8; 4] = b"HSG1";
/// Marks a trailing temporal-state section after the graph payload. Readers
/// that predate the trailer ignore trailing bytes (bincode stops at the end of
/// the graph snapshot), so files stay v3-compatible.
const STATE_MAGIC: &[u8; 4] = b"HSGS";
pub const HSG_VERSION: u32 = 3;
/// Version 2 header carried node/edge counts but no epoch and its payload had
/// untyped edges.
pub const HSG_VERSION_V2: u32 = 2;
/// Version 1 header had no node/edge counts; those files still load.
pub const HSG_VERSION_LEGACY: u32 = 1;

#[derive(Debug)]
pub enum PersistError {
    Io(std::io::Error),
    BadMagic,
    BadVersion(u32),
    BadWidth { found: usize, expected: usize },
    Encode(String),
    Decode(String),
}

impl std::fmt::Display for PersistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PersistError::Io(e) => write!(f, "io error: {e}"),
            PersistError::BadMagic => write!(f, "not an .hsg file (bad magic)"),
            PersistError::BadVersion(v) => write!(f, "unsupported .hsg version {v}"),
            PersistError::BadWidth { found, expected } => {
                write!(f, "snapshot bit width mismatch: file {found} bits, engine {expected} bits")
            }
            PersistError::Encode(e) => write!(f, "encode error: {e}"),
            PersistError::Decode(e) => write!(f, "decode error: {e}"),
        }
    }
}

impl std::error::Error for PersistError {}

impl From<std::io::Error> for PersistError {
    fn from(e: std::io::Error) -> Self {
        PersistError::Io(e)
    }
}

/// Engine-level metadata pinned into the snapshot header.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotHeader {
    pub words: u32,
    pub seed: u64,
    pub label: String,
    /// Node count at save time (`None` in legacy v1 headers).
    pub nodes: Option<u64>,
    /// Edge count at save time (`None` in legacy v1 headers).
    pub edges: Option<u64>,
    /// Temporal epoch at save time (v3; `None` in v1/v2 headers).
    #[serde(default)]
    pub epoch: Option<u32>,
}

/// Version-1 header (no counts). Deserialized only to upgrade old files.
#[derive(Deserialize)]
struct SnapshotHeaderV1 {
    words: u32,
    seed: u64,
    label: String,
}

/// Version-2 header (counts, no epoch).
#[derive(Deserialize)]
struct SnapshotHeaderV2 {
    words: u32,
    seed: u64,
    label: String,
    nodes: Option<u64>,
    edges: Option<u64>,
}

impl SnapshotHeader {
    fn from_v1(v1: SnapshotHeaderV1) -> Self {
        Self {
            words: v1.words,
            seed: v1.seed,
            label: v1.label,
            nodes: None,
            edges: None,
            epoch: None,
        }
    }

    fn from_v2(v2: SnapshotHeaderV2) -> Self {
        Self {
            words: v2.words,
            seed: v2.seed,
            label: v2.label,
            nodes: v2.nodes,
            edges: v2.edges,
            epoch: None,
        }
    }
}

/// True for a known header version (current or legacy).
fn supported_version(v: u32) -> bool {
    v == HSG_VERSION || v == HSG_VERSION_V2 || v == HSG_VERSION_LEGACY
}

/// Save a graph to `path` as a binary `.hsg` snapshot (atomic via tmp+rename).
///
/// The payload is streamed in the exact bincode layout of
/// `GraphSnapshot<WORDS>`: a small fixed prefix, each node encoded one at a
/// time, then each edge encoded one at a time. Peak encode memory is therefore
/// one node plus one edge, not the whole snapshot, and the output is
/// byte-identical to a single `bincode::serialize(&graph.to_snapshot())`.
pub fn save_hsg<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    path: &Path,
    label: &str,
) -> Result<(), PersistError> {
    let header = SnapshotHeader {
        words: WORDS as u32,
        seed: graph.seed,
        label: label.to_string(),
        nodes: Some(graph.node_count() as u64),
        edges: Some(graph.edge_count() as u64),
        epoch: Some(graph.epoch()),
    };
    let header_bytes = bincode::serialize(&header).map_err(|e| PersistError::Encode(e.to_string()))?;
    let state_trailer = encode_state_trailer(&graph.temporal_state_snapshot());

    let tmp = path.with_extension("hsg.tmp");
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut writer = std::io::BufWriter::new(File::create(&tmp)?);
    writer.write_all(HSG_MAGIC)?;
    writer.write_all(&HSG_VERSION.to_le_bytes())?;
    writer.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
    writer.write_all(&header_bytes)?;

    // GraphSnapshot layout: seed, clock, next_id, nodes.len(), nodes...,
    // edges.len(), edges..., epoch. `Vec::len` is u64 in bincode.
    writer.write_all(&graph.seed.to_le_bytes())?;
    writer.write_all(&graph.clock.load(std::sync::atomic::Ordering::Relaxed).to_le_bytes())?;
    writer.write_all(&graph.next_node_id().to_le_bytes())?;
    writer.write_all(&(graph.node_count() as u64).to_le_bytes())?;

    // Nodes in deterministic id order. Only the id list is held; each node's
    // vector is cloned, encoded and dropped one at a time.
    let mut node_ids: Vec<crate::graph::NodeId> = graph.nodes.iter().map(|n| n.id).collect();
    node_ids.sort_unstable();
    let mut scratch = Vec::new();
    for id in node_ids {
        let Some(n) = graph.nodes.get(&id) else {
            return Err(PersistError::Encode(format!("node {id} vanished during save")));
        };
        let node = NodeSnapshot {
            id: n.id,
            vector: n.vector.clone(),
            token: n.token.clone(),
            label: n.label.clone(),
            depth: n.depth,
            activation: n.activation.load(std::sync::atomic::Ordering::Relaxed),
            last_touch: n.last_touch.load(std::sync::atomic::Ordering::Relaxed),
        };
        drop(n);
        scratch.clear();
        bincode::serialize_into(&mut scratch, &node)
            .map_err(|e| PersistError::Encode(e.to_string()))?;
        writer.write_all(&scratch)?;
    }

    // Edges in deterministic (from, to, edge_type) order, one at a time.
    let edges = graph.edges_snapshot();
    writer.write_all(&(edges.len() as u64).to_le_bytes())?;
    for edge in edges {
        scratch.clear();
        bincode::serialize_into(&mut scratch, &edge)
            .map_err(|e| PersistError::Encode(e.to_string()))?;
        writer.write_all(&scratch)?;
    }
    writer.write_all(&graph.epoch().to_le_bytes())?;

    writer.write_all(&state_trailer)?;
    writer.flush()?;
    drop(writer);
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Load a graph from a binary `.hsg` snapshot.
///
/// v3 payloads decode directly. v1/v2 payloads decode through the legacy
/// struct and are upgraded (untyped edges, epoch 1); loading an old model is
/// therefore lossless for nodes/edges/weights.
pub fn load_hsg<const WORDS: usize>(path: &Path) -> Result<(SparseGraph<WORDS>, SnapshotHeader), PersistError> {
    let mut file = File::open(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    if buf.len() < 12 || &buf[0..4] != HSG_MAGIC {
        return Err(PersistError::BadMagic);
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if !supported_version(version) {
        return Err(PersistError::BadVersion(version));
    }
    let header_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    if buf.len() < 12 + header_len {
        return Err(PersistError::Decode("truncated header".into()));
    }
    let mut header = decode_header(&buf[12..12 + header_len], version)?;
    if header.words as usize != WORDS {
        return Err(PersistError::BadWidth {
            found: header.words as usize * 64,
            expected: WORDS * 64,
        });
    }
    let payload = &buf[12 + header_len..];
    let (graph_payload, state) = split_state_trailer(payload);
    let snapshot: GraphSnapshot<WORDS> = if version == HSG_VERSION {
        bincode::deserialize(graph_payload).map_err(|e| PersistError::Decode(e.to_string()))?
    } else {
        let legacy: GraphSnapshotLegacy<WORDS> =
            bincode::deserialize(graph_payload).map_err(|e| PersistError::Decode(e.to_string()))?;
        let upgraded = legacy.upgrade();
        if header.epoch.is_none() {
            header.epoch = Some(1);
        }
        upgraded
    };
    let graph = SparseGraph::from_snapshot(snapshot);
    graph.restore_temporal_state(state);
    Ok((graph, header))
}

/// Width-agnostic load: decodes the snapshot at the bit width recorded in its
/// header, regardless of the caller's const generic. Used by the CLI so
/// `--load`/`--serve` can open a legacy 2048-bit model even when the binary's
/// default width is 8192.
pub fn load_hsg_raw(path: &Path) -> Result<(GraphSnapshotRaw, SnapshotHeader), PersistError> {
    let mut file = File::open(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    if buf.len() < 12 || &buf[0..4] != HSG_MAGIC {
        return Err(PersistError::BadMagic);
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if !supported_version(version) {
        return Err(PersistError::BadVersion(version));
    }
    let header_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    if buf.len() < 12 + header_len {
        return Err(PersistError::Decode("truncated header".into()));
    }
    let mut header = decode_header(&buf[12..12 + header_len], version)?;
    let payload = &buf[12 + header_len..];
    let (graph_payload, state) = split_state_trailer(payload);
    let raw = match header.words {
        16 => load_raw_words::<16>(graph_payload, version, state)?,
        32 => load_raw_words::<32>(graph_payload, version, state)?,
        64 => load_raw_words::<64>(graph_payload, version, state)?,
        128 => load_raw_words::<128>(graph_payload, version, state)?,
        w => return Err(PersistError::BadWidth { found: w as usize * 64, expected: 0 }),
    };
    if version != HSG_VERSION && header.epoch.is_none() {
        header.epoch = Some(1);
    }
    Ok((raw, header))
}

/// Decode a payload at its native word count `W` into a width-agnostic snapshot.
fn load_raw_words<const W: usize>(
    payload: &[u8],
    version: u32,
    state: TemporalStateSnapshot,
) -> Result<GraphSnapshotRaw, PersistError> {
    let snapshot: GraphSnapshot<W> = if version == HSG_VERSION {
        bincode::deserialize(payload).map_err(|e| PersistError::Decode(e.to_string()))?
    } else {
        let legacy: GraphSnapshotLegacy<W> =
            bincode::deserialize(payload).map_err(|e| PersistError::Decode(e.to_string()))?;
        legacy.upgrade()
    };
    Ok(GraphSnapshotRaw {
        words: W,
        seed: snapshot.seed,
        clock: snapshot.clock,
        next_id: snapshot.next_id,
        epoch: snapshot.epoch,
        nodes: snapshot
            .nodes
            .into_iter()
            .map(|n| RawNode {
                id: n.id,
                words: n.vector.words.to_vec(),
                token: n.token,
                label: n.label,
                depth: n.depth,
                activation: n.activation,
                last_touch: n.last_touch,
            })
            .collect(),
        edges: snapshot
            .edges
            .into_iter()
            .map(|e| RawEdge {
                from: e.from,
                to: e.to,
                edge_type: e.edge_type,
                horizon: e.horizon,
                weight: e.weight,
                schema: e.schema,
                epoch: e.epoch,
            })
            .collect(),
        temporal_state: state,
    })
}

/// Encode the temporal-state trailer: `STATE_MAGIC` + u32 length + bincode.
fn encode_state_trailer(state: &TemporalStateSnapshot) -> Vec<u8> {
    let body = bincode::serialize(state).unwrap_or_default();
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(STATE_MAGIC);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Split a trailing temporal-state section off a payload, returning
/// `(payload_without_trailer, state)`. When there is no valid trailer (older
/// files), the payload is returned unchanged and the state is empty.
fn split_state_trailer(payload: &[u8]) -> (&[u8], TemporalStateSnapshot) {
    // The trailer is at the very end: scan backwards for STATE_MAGIC where the
    // recorded length exactly fills the remaining bytes.
    if payload.len() >= 8 {
        for pos in (0..=payload.len() - 8).rev() {
            if &payload[pos..pos + 4] != STATE_MAGIC {
                continue;
            }
            let len = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().unwrap()) as usize;
            if pos + 8 + len != payload.len() {
                continue;
            }
            if let Ok(state) =
                bincode::deserialize::<TemporalStateSnapshot>(&payload[pos + 8..])
            {
                return (&payload[..pos], state);
            }
        }
    }
    (payload, TemporalStateSnapshot::default())
}

/// A width-agnostic snapshot: every node vector is a raw `Vec<u64>` of length
/// `words`. Lets the caller expand/convert to its own const-generic width.
#[derive(Clone, Debug)]
pub struct GraphSnapshotRaw {
    pub words: usize,
    pub seed: u64,
    pub clock: u64,
    pub next_id: crate::graph::NodeId,
    pub epoch: u32,
    pub nodes: Vec<RawNode>,
    pub edges: Vec<RawEdge>,
    /// Persisted temporal state registry (empty for files without a trailer).
    pub temporal_state: TemporalStateSnapshot,
}

#[derive(Clone, Debug)]
pub struct RawNode {
    pub id: crate::graph::NodeId,
    pub words: Vec<u64>,
    pub token: Option<String>,
    pub label: Option<String>,
    pub depth: u8,
    pub activation: u32,
    pub last_touch: u64,
}

#[derive(Clone, Debug)]
pub struct RawEdge {
    pub from: crate::graph::NodeId,
    pub to: crate::graph::NodeId,
    pub edge_type: crate::graph::EdgeType,
    pub horizon: crate::graph::Horizon,
    pub weight: u32,
    pub schema: crate::graph::SchemaMask,
    pub epoch: u32,
}

impl GraphSnapshotRaw {
    /// Convert to a `GraphSnapshot<WORDS>`, deterministically widening every
    /// node vector when `words != WORDS` (a `WORDS / words` word repeat, which
    /// preserves every Hamming ratio). Equal widths copy the words verbatim.
    pub fn into_snapshot<const WORDS: usize>(self) -> GraphSnapshot<WORDS> {
        let nodes = self
            .nodes
            .into_iter()
            .map(|n| {
                let mut vector = HyperVector::<WORDS>::zero();
                if n.words.len() == WORDS {
                    vector.words.copy_from_slice(&n.words);
                } else if !n.words.is_empty() {
                    for i in 0..WORDS {
                        vector.words[i] = n.words[i % n.words.len()];
                    }
                }
                NodeSnapshot {
                    id: n.id,
                    vector,
                    token: n.token,
                    label: n.label,
                    depth: n.depth,
                    activation: n.activation,
                    last_touch: n.last_touch,
                }
            })
            .collect();
        let edges = self
            .edges
            .into_iter()
            .map(|e| EdgeSnapshot {
                from: e.from,
                to: e.to,
                edge_type: e.edge_type,
                horizon: e.horizon,
                weight: e.weight,
                schema: e.schema,
                epoch: e.epoch,
            })
            .collect();
        GraphSnapshot {
            seed: self.seed,
            clock: self.clock,
            next_id: self.next_id,
            nodes,
            edges,
            epoch: self.epoch.max(1),
        }
    }
}

/// Decode a header payload for a known version, upgrading legacy headers.
fn decode_header(bytes: &[u8], version: u32) -> Result<SnapshotHeader, PersistError> {
    match version {
        HSG_VERSION_LEGACY => bincode::deserialize::<SnapshotHeaderV1>(bytes)
            .map(SnapshotHeader::from_v1)
            .map_err(|e| PersistError::Decode(e.to_string())),
        HSG_VERSION_V2 => bincode::deserialize::<SnapshotHeaderV2>(bytes)
            .map(SnapshotHeader::from_v2)
            .map_err(|e| PersistError::Decode(e.to_string())),
        _ => bincode::deserialize::<SnapshotHeader>(bytes)
            .map_err(|e| PersistError::Decode(e.to_string())),
    }
}

/// Metadata-only probe for a `.hsg` file (no graph rebuild needed).
pub fn read_header(path: &Path) -> Result<SnapshotHeader, PersistError> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    if &magic != HSG_MAGIC {
        return Err(PersistError::BadMagic);
    }
    let mut version_buf = [0u8; 4];
    file.read_exact(&mut version_buf)?;
    let version = u32::from_le_bytes(version_buf);
    if !supported_version(version) {
        return Err(PersistError::BadVersion(version));
    }
    let mut len_buf = [0u8; 4];
    file.read_exact(&mut len_buf)?;
    let header_len = u32::from_le_bytes(len_buf) as usize;
    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf)?;
    decode_header(&header_buf, version)
}

/// Append-only cold-edge spill log: pruned edges are written here so they can
/// be replayed later instead of being lost when the RAM ceiling is hit.
pub struct ColdStore {
    path: std::path::PathBuf,
}

impl ColdStore {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append spilled edges (ids + weight + tags) as length-prefixed bincode.
    pub fn spill_edges(&self, edges: &[crate::graph::EdgeSnapshot]) -> Result<usize, PersistError> {
        if edges.is_empty() {
            return Ok(0);
        }
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = bincode::serialize(edges).map_err(|e| PersistError::Encode(e.to_string()))?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(&(bytes.len() as u32).to_le_bytes())?;
        file.write_all(&bytes)?;
        file.flush()?;
        Ok(edges.len())
    }

    /// Read back all spilled edge batches (empty if the file doesn't exist).
    pub fn read_all(&self) -> Result<Vec<Vec<crate::graph::EdgeSnapshot>>, PersistError> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let mut buf = Vec::new();
        File::open(&self.path)?.read_to_end(&mut buf)?;
        let mut batches = Vec::new();
        let mut i = 0usize;
        while i + 4 <= buf.len() {
            let len = u32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
            i += 4;
            if i + len > buf.len() {
                break;
            }
            let batch: Vec<crate::graph::EdgeSnapshot> =
                bincode::deserialize(&buf[i..i + len]).map_err(|e| PersistError::Decode(e.to_string()))?;
            batches.push(batch);
            i += len;
        }
        Ok(batches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{EdgeType, Horizon};
    use crate::tokenizer::{TokenKind, Tokenizer};

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("hsg_test_{}_{}.hsg", name, std::process::id()));
        p
    }

    fn train(g: &SparseGraph<32>, text: &str) {
        let toks: Vec<String> = Tokenizer::tokenize(text)
            .into_iter()
            .filter(|t| t.kind != TokenKind::Whitespace)
            .map(|t| t.text)
            .collect();
        g.train_tokens(&toks);
    }

    #[test]
    fn save_and_load_round_trip() {
        let g = SparseGraph::<32>::new(11);
        train(&g, "Alice owns a red car. Bob owns a blue bike.");
        g.consolidate_concepts(4);
        let path = temp_path("roundtrip");
        save_hsg(&g, &path, "test").unwrap();
        let (loaded, header) = load_hsg::<32>(&path).unwrap();
        assert_eq!(header.label, "test");
        assert_eq!(header.words, 32);
        assert_eq!(loaded.node_count(), g.node_count());
        assert_eq!(loaded.edge_count(), g.edge_count());
        assert_eq!(loaded.node_depth_counts(), g.node_depth_counts());
        // A token lookup works after reload.
        assert!(loaded.token_map.contains_key("Alice"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn streaming_save_is_byte_identical_to_snapshot_encoding() {
        // The streaming writer must emit exactly the bincode layout of
        // `GraphSnapshot`, so streaming is a pure memory optimisation.
        let g = SparseGraph::<32>::new(21);
        train(&g, "Alice owns a red car. Bob owns a blue bike.");
        g.consolidate_concepts(4);
        let path = temp_path("stream-identity");
        save_hsg(&g, &path, "stream").unwrap();
        let bytes = fs::read(&path).unwrap();
        let header_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let payload = &bytes[12 + header_len..];
        // Strip the temporal-state trailer (starts with STATE_MAGIC near the end).
        let graph_end = payload
            .windows(4)
            .rposition(|w| w == STATE_MAGIC)
            .expect("state trailer present");
        let encoded = &payload[..graph_end];
        let expected = bincode::serialize(&g.to_snapshot()).unwrap();
        assert_eq!(encoded, expected.as_slice(), "streamed payload must match snapshot bytes");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn header_probe_matches() {
        let g = SparseGraph::<32>::new(12);
        train(&g, "probe test");
        let path = temp_path("header");
        save_hsg(&g, &path, "probe-label").unwrap();
        let h = read_header(&path).unwrap();
        assert_eq!(h.label, "probe-label");
        assert_eq!(h.words, 32);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn width_mismatch_is_rejected() {
        let g = SparseGraph::<32>::new(13);
        train(&g, "width check");
        let path = temp_path("width");
        save_hsg(&g, &path, "w").unwrap();
        match load_hsg::<16>(&path) {
            Err(PersistError::BadWidth { found: 2048, expected: 1024 }) => {}
            Err(other) => panic!("expected width mismatch, got error {other}"),
            Ok(_) => panic!("expected width mismatch, got Ok"),
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn cold_store_round_trips_spilled_edges() {
        let dir = std::env::temp_dir().join(format!("hsg_cold_{}", std::process::id()));
        let store = ColdStore::new(dir.join("cold.hsglog"));
        let edges = vec![crate::graph::EdgeSnapshot {
            from: 1,
            to: 2,
            edge_type: EdgeType::Observed,
            horizon: Horizon::ShortRange,
            weight: 5,
            schema: crate::graph::SchemaMask::NONE,
            epoch: 1,
        }];
        assert_eq!(store.spill_edges(&edges).unwrap(), 1);
        let all = store.read_all().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0][0].weight, 5);
        let _ = fs::remove_dir_all(&dir);
    }
}
